# SepsisLens V2 architecture

Research Prototype — Not for Clinical Use.

## The shape

Hexagonal (ports and adapters). The clinical rules sit in the middle and know nothing about files,
databases, models or screens. Everything else plugs in around them.

```
                 configs/*.yaml  (dataset, model, thresholds, alert policy)
                          │
   ┌──────────────────────┼─────────────────────────────────────────────┐
   │  adapters/datasets   │   ml                    infrastructure      │
   │  PhysioNet 2019      │   BaseSepsisPredictor   SQLite repository   │
   │  Thai hospital       │   ├ FrozenXGB (V1)      SepsisEngine        │
   │  MIMIC-IV            │   └ EngineeredXGB (v2)  ReplaySimulator     │
   │        │             │   calibration           artifact hashes     │
   │        ▼             │   explanation                               │
   │  canonical hourly ───┼──────────►  domain  ◄──────────  cdss       │
   │  frame               │   variables · SIRS · qSOFA · SOFA           │
   │                      │   pillars · alert tiers      workup         │
   │                      │                              treatment      │
   │                      │                              summary        │
   └──────────────────────┴───────────────┬─────────────────────────────┘
                                          ▼
                              ui/viewmodel (pure) → ui/app (Streamlit)
```

Dependency rule: `domain` imports only the standard library. `adapters`, `ml` and `cdss` import
`domain`. `infrastructure` wires them. `ui` reads through `infrastructure`. Nothing imports `ui`.

## What happens in one simulated hour

`ReplaySimulator.step()` opens one SQLite transaction and, for every occupied bed, hands the next
hour of the canonical frame to `SepsisEngine.process_hour()`:

1. validate the hour (positive integer, later than the last stored hour) and refuse any frame that
   carries `SepsisLabel`
2. insert the observation (float64 → REAL, NaN → NULL) and an audit entry
3. `predictor.predict_latest(history)`: features from all stored hours, score for this hour, plus
   the calibrated probability when a calibrator is loaded; store score and audit entry
4. update the AI alert: expire an unacknowledged one whose trigger has been off for
   `alert_expire_hours`, or raise a new one on a crossing (first of the admission, or after a
   closed alert once the trigger has been off for `rearm_hours`, outside any snooze)
5. build the clinical picture (latest value of each variable still inside its validity window),
   compute SIRS, qSOFA, partial SOFA, the three pillars and the alert tier (with the CRITICAL
   hold and the MAP consistency check); store them
6. update the SIRS alert the same way

Any exception rolls back every bed and the clock. A bedside entry or an acknowledgement recomputes
the stored assessment of the affected hours; it never changes a model score.

## The canonical clinical data contract

Defined in `adapters/datasets/base_adapter.py` and `domain/variables.py`:

- one row per ICU hour; `ICULOS` is a positive integer, unique and increasing
- the 40 model features in the frozen order (PhysioNet 2019 names and units), missing = NaN
- optional extended variables: `GCS`, `PaO2`, `Bands`, `UrineOutput`, `Weight`, `Height`
- float64 everywhere, no infinities, no outcome label

The three pillars map onto it like this:

| Pillar | From the dataset | From the bedside (entered on screen) |
| --- | --- | --- |
| 1 Symptoms and neurological status | `GCS` when the dataset has it | drowsy/confused, dyspnoea, clinical worsening |
| 2 Examination and vital signs | HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2 | mottled skin / long capillary refill |
| 3 Labs and organ dysfunction | WBC, lactate, creatinine, BUN, bilirubin, AST, ALP, platelets, PTT, fibrinogen, pH, HCO3, base excess, PaCO2, FiO2, SaO2 | oliguria, abnormal chest X-ray |
| Context | age, sex, unit, hospital-to-ICU time, ICU hour | weight, height, suspected infection, respiratory support, vasopressor |

PhysioNet 2019 has no mental status, urine output, imaging or infection-source field, so those enter
only through the bedside panel (or through a richer dataset such as MIMIC-IV).

## Storage (SQLite, schema version 3)

`patients`, `admissions` (records which model scored the admission), `observations` (40 REAL
columns + `extended_json`), `bedside_assessments` (append-only snapshots with the recorder's name),
`scores` (raw score, calibrated probability, threshold, calibration status, model fingerprint;
unique per patient, admission, model and hour), `clinical_assessments` (derived, recomputable),
`alerts` (one row per alert episode of kind `AI` or `SIRS`. State is active, acknowledged
(with who, the reason, the ICU hour and an optional snooze) or expired), `care_events`
(time zero, cultures, antimicrobials, fluid volumes, vasopressor, lactate; append-only),
`audit_log` (append-only by trigger, SHA-256 hash chain), `settings`, `simulator_stays`.

A schema-2 file is migrated to 3 in place on first open: one transaction, every alert kept
(acknowledged ones get reason `legacy`), the migration written to the audit log. V1 databases
are not migrated; `database.connect` refuses any other version.

## Care given and the bundle clock (V3)

`domain/care.py` turns care events into a `CareState`.

- **The bundle clock** runs from time zero. Each item has an SSC 2026 source and is marked done,
  due, overdue, late, or individualised:
  - cultures before antimicrobials
  - antimicrobials within 1 h (shock or probable sepsis) or 3 h (possible)
  - lactate
  - ≥ 30 mL/kg within 3 h when hypoperfusion is present
  - vasopressor when hypotension persists
- **Time zero is set automatically** when the doctor ticks "suspected infection" or acknowledges
  an alert as "treating". It can also be set by a button. There is one time zero per admission.
- **The treatment recommender reads the care state:**
  - It never repeats 30 mL/kg once reached.
  - It shows what is left of a partial bolus.
  - It prints no volume when a fluid-overload risk or severe hypoxaemia is present.
  - It shows cultures and antimicrobials already given as done.

## Models

| | `xgb_frozen_v1` | `xgb_clinical_v2` (active) |
| --- | --- | --- |
| Inputs | 40 raw features, forward-fill then train-median | 101 causal engineered features, NaN kept for XGBoost |
| Feature ideas | — | SIRS count, partial qSOFA and SOFA organs, shock index, pulse pressure, SpO2/FiO2, 1/3/6-hour vital deltas, 6-hour rolling statistics, change between consecutive lab results |
| Left out on purpose | — | "hours since last lab" and lab-count features: they encode ordering habits that do not transfer between hospitals |
| Threshold | 0.629168272018 (frozen; reproduced exactly from validation) | 0.036721 (selected on validation, same rule and budget) |
| Calibrator | Platt, fitted on validation | Platt, fitted on validation |

A third model, `xgb_clinical_v2_noctx` (`scripts/train_noctx.py`), uses the v2 recipe without the
six admission-context inputs. The red-team audit found that ICU hour alone gives AUROC 0.62.

Both are loaded through `BaseSepsisPredictor`; `configs/model.yaml` picks one. Results are in
`docs/MODEL_CARD.md` and `artifacts/training_report.json`.

## Start-up and the live screen

`run_monitor.py` → `sepsislens.ui.app.warm()` (config, all configured models with hash checks, the
demo patients, Plotly, Streamlit's first-element stack inspection) → `streamlit run app.py` in the
same process. Resources live in module-level caches, so every browser session reuses them.

The screen is one Streamlit fragment. Its hourly timer (`run_every`) is armed only while the ward is
running; it is the only caller of `step()`. Clicks set a hold flag so the rerun they cause never
reveals an hour. `+1 ชม.` uses `ReplaySimulator.advance()`. "เริ่มใหม่" and the set-up menu open the
same database with `new_session=True`: a new session id, the curated roster from bed 01, hour 0.
Earlier sessions and their audit entries stay in the file.

The model choice is per ward. `configs/model.yaml` lists four:

- `xgb_clinical_v2` (default)
- `xgb_clinical_v2_strict` (same files, stricter threshold profile recorded in the manifest)
- `xgb_clinical_v2_noctx`
- `xgb_frozen_v1`

Silent mode is also per ward. The engine runs with `ai_in_tier = false`: scores and AI alerts are
stored for a later study, but nothing from the AI is shown or moves the tier.

**Bed switch.** On the render pass where the displayed patient or admission changes, the top bar
emits `theme.SWITCH_CSS`. It hides workspace elements that Streamlit still holds from the previous
patient (`data-stale`), so no frame shows two patients. `scripts/bed_switch_probe.py` checks this.

**Wall view.** A top-bar toggle shows one large card per bed, most severe first. Each card shows
the tier, the AI risk, the single next action and the bundle clock, at ≥ 36 px on a 1080p screen.

## Decisions worth knowing

- **`src/sepsislens/...` instead of `src/domain/...`.** A real package name avoids generic top-level
  modules (`domain`, `ml`, `ui`) colliding with other code.
- **No weights on the three pillars.** Findings are listed with their source criterion. A summed
  "pillar score" would be an unvalidated diagnostic instrument.
- **Alert tier is a rule, the AI score is the model.** Bedside ticks move the tier, never the score.
- **Calibrated probability is shown as an hourly probability** with its ratio to the base rate,
  because 3–4 % looks small until it is read against a 1.8 % average.
- **Validity windows.** A measurement older than its window (4 h monitored vitals, 8 h temperature
  and FiO2, 24 h routine labs, 48 h special labs) no longer feeds the bedside scores and is drawn
  dimmed. The windows are a project choice based on measurement gaps in PhysioNet 2019.
- **Advice needs live data.** After a record ends the last values stay visible, marked as old, and
  workup and treatment advice is withheld.
- **Gemini is optional and fenced.** It receives fact strings only and its text is discarded if it
  contains a number that is not in the cited facts.

## Users, roles and live data (V3, round 2)

- **Login and roles.** `infrastructure/auth.py` handles accounts: local accounts in a separate
  `users.db`, PBKDF2-SHA256, lockout, an append-only `auth_log`, and a role matrix in
  `configs/permissions.yaml`. Every audit entry names the signed-in user as
  `display name [role:username]`. Demo mode needs no login and shows a warning.
- **Live data.** `infrastructure/live.py` defines `LiveWard`. The hospital's interface engine writes
  FHIR R4 or HL7 v2 files into an inbox. `ThaiHospitalAdapter` (format `auto`, with the new
  `adapters/datasets/hl7v2.py`) maps LOINC/ATC codes and UCUM units. On each poll `LiveWard`:
  - admits new patients, taking the bed from PV1-3 or `Encounter.location`;
  - scores every ICU hour that ended at least `close_after_minutes` ago;
  - records antimicrobials, vasopressors, fluids and cultures from the feed as care events.

  The screen and `scripts/live_feed.py` (headless) use the same class.
- **External validation.** `scripts/external_validation.py` reads any labelled dataset.
  `ThaiHospitalAdapter.load_labels` takes the labels from a separate onset file and applies the
  PhysioNet −6 h rule. The script evaluates the shipped models and can recalibrate on half of the
  site's patients.
- **Regulatory drafts** are in `docs/regulatory/`:
  - intended use;
  - SOUP list, generated;
  - hazard-to-test traceability, generated and checked by a test.

## Extending

See `AGENTS.md` ("Common changes") for datasets, models, thresholds and features. A live HIS/LIS or
bedside-monitor feed replaces `ReplaySimulator` as the caller of `SepsisEngine.process_hour`; the
engine does not care where the hour came from.
