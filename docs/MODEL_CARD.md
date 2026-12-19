# Model card — SepsisLens sepsis risk models

Research Prototype — Not for Clinical Use. Numbers are from `artifacts/training_report.json`, produced
by `python scripts/train_models.py` on 2026-11-10. Rerunning reproduces them (seed 42).

## Data and split

- PhysioNet/CinC Challenge 2019 training sets A and B: 40,336 ICU stays, 1,552,210 patient-hours,
  2,932 stays with a positive label (7.3 %), 1.8 % of hours positive.
- Label: the challenge's Sepsis-3-based label, switched on 6 hours before its sepsis reference time.
- Patient-level stratified split, seed 42: train 24,201 / validation 8,067 / test 8,068 stays
  (930,647 / 312,005 / 309,558 hours; 1,759 / 586 / 587 positive stays).
- This reproduces the V1 split: the row counts match the V1 reports, and running the documented V1
  threshold selector on this validation set returns the frozen threshold bit for bit
  (0.6291682720184326, 1,375 false-alert stays, 306 early detections). The original ID files were
  not available to compare hashes.

## Alert policy evaluated

One alert per admission, at the first hour the score reaches the threshold. Threshold selected on
validation: most early detections subject to ≤ 0.5 first alerts per 100 patient-hours of
label-negative stays; ties → fewer false alerts → higher threshold.

## Test results (8,068 stays the models never saw)

| Metric | Frozen V1 | Clinical v2 | v2 − V1 (95 % CI, paired bootstrap) |
| --- | --- | --- | --- |
| AUROC, hourly | 0.804 | 0.833 | — |
| AUPRC, hourly (prevalence 0.018) | 0.086 | 0.102 | — |
| AUROC, per stay (highest score) | 0.817 | 0.846 | +0.030 (0.018 to 0.042) |
| Stays with sepsis label that alert at any time | 65.2 % | 71.2 % | +6.0 points (3.0 to 9.4) |
| … that alert at or before the first positive label | 50.9 % | 53.7 % | +2.7 points (0.0 to 5.6) |
| Label-negative stays that alert | 18.3 % | 18.6 % | +0.3 points (−0.4 to 1.2) |
| First alerts per 100 negative patient-hours | 0.496 | 0.505 | — |
| Median hours from first alert to the challenge reference time | 37 (IQR 10–81) | 30 (IQR 10–80) | — |
| Alerts falling within 12 h before the reference time | 70 | 80 | — |
| Brier score, raw → Platt-calibrated | 0.110 → 0.0170 | 0.0170 → 0.0169 | — |
| Expected calibration error, raw → Platt | 0.247 → 0.002 | 0.004 → 0.003 | — |

Bootstrap: 1,000 patient-level resamples, seed 42. Lead time is measured on the 497 positive stays
whose label is not already positive at admission, among those that alert (344 for V1, 373 for v2).

## Operating points selectable in the monitor (added 2026-11-12)

The v2 threshold chosen at the 0.5 budget gave 0.505 first alerts per 100 negative patient-hours on
the test split, just over the budget. A second, stricter operating point was therefore added. Its
rule was fixed before it was evaluated: select on validation at the budget minus a 10 % safety
margin (0.45), with the same objective and tie-breaks. Test numbers are recorded once and were not
used to choose anything. The presenter picks one of the three in the monitor's ward set-up menu
(`configs/model.yaml`); each runs under its own model id, so stored scores and alerts never mix.

| Choice in the monitor | Raw-score threshold | False alerts /100 neg. h, validation | … test | Septic stays detected (test) | Detected at or before label (test) | Non-septic stays alerted (test) |
| --- | --- | --- | --- | --- | --- | --- |
| V1 อ้างอิง (frozen) (`frozen`) | 0.629168 | 0.496 | 0.496 | 65.2 % | 50.9 % | 18.3 % |
| v2 ความไวสูง (`high_sensitivity`) | 0.036721 | 0.489 | 0.505 | 71.2 % | 53.7 % | 18.6 % |
| v2 คุมการเตือนผิดเข้ม (`strict_budget`) | 0.039102 | 0.448 | 0.459 | 69.2 % | 50.9 % | 16.9 % |

The strict point stays within the budget on the test split (0.459) at the cost of about 2 points of
sensitivity. Re-running `python scripts/train_models.py` on 2026-11-12 reproduced every number above
and the frozen V1 threshold bit for bit (76 trees, test AUROC 0.8328 for v2).

## How to read these numbers

- v2 finds about 6 more septic stays per 100 at the same false-alarm rate. The gain in *early*
  detection is smaller and its interval touches zero.
- v2 slightly exceeds the 0.5 budget on test (0.505). The budget was met on validation (0.489).
- About 18 of every 100 patients without the sepsis label still trigger one alert. This is the main
  cost of the tool and the reason the screen pairs every alert with a reason and a workup list.
- Many alerts are very early (median 30–37 hours before the reference time). "Early" here is
  measured against a label-derived time, not an adjudicated clinical onset, and an alert that early
  may reflect general illness severity rather than incipient sepsis.
- A calibrated probability of 3.4 % per hour is the alert threshold for v2. That is about twice the
  average hourly rate in the calibration data, not "a 3 % chance this patient has sepsis".
- The V1 test split had already been inspected in earlier project work. For v2 this was the first
  and only look. No setting was changed after seeing test results.

## v2 details

XGBoost 3.4.1, `hist`, depth 6, eta 0.05, subsample 0.8, colsample 0.8, min_child_weight 10,
early stopping on validation AUPRC (76 trees). 101 features built by `ml/features.py`. Highest-gain
features: ICU hour, SIRS count, shock index, lactate, temperature and its 6-hour change and maximum,
unit indicators, FiO2, partial SOFA, SpO2/FiO2, 6-hour minimum SBP. ICU hour and unit are admission
context: they are reported separately and never shown as a clinical reason.

## External test on other datasets (2026-11-12)

`python scripts/evaluate_public_datasets.py` → `artifacts/public_datasets.json`; full tables in
`docs/BENCHMARK_LANDSCAPE.md` (table 2). The shipped models and thresholds were not changed.
Sepsis-3 labels on these datasets were built with `ml/training/sepsis3.py` the PhysioNet 2019 way.

| Hourly AUROC (95 % CI) | PhysioNet test | MIMIC-IV demo (130 stays, 56 septic) | eICU-CRD demo (2,313 stays, 186 hospitals, 77 septic) |
| --- | --- | --- | --- |
| v2, all ICU hours | 0.833 (0.82–0.85) | 0.582 (0.48–0.68) | 0.509 (0.47–0.55) |
| v2 without admission context | 0.805 (0.79–0.82) | 0.646 (0.53–0.74) | 0.631 (0.59–0.68) |
| NEWS2 ≥ 5, all ICU hours | 0.684 (0.67–0.70) | 0.619 (0.55–0.69) | 0.637 (0.59–0.68) |
| v2, first 48 ICU hours (post-hoc) | 0.799 (0.78–0.82) | 0.807 (0.73–0.87) | 0.756 (0.71–0.80) |
| NEWS2 ≥ 5, first 48 ICU hours | 0.681 (0.66–0.70) | 0.615 (0.55–0.68) | 0.663 (0.62–0.71) |

- **The model does not transfer as shipped.** Over all ICU hours v2 is below NEWS2 on both
  external datasets.
- **Cause found: score drift with ICU length of stay.**
  - The v2 score correlates with ICU hour in label-negative hours: 0.58 PhysioNet, 0.82 MIMIC, 0.64 eICU.
  - ICU hour is v2's highest-gain feature.
  - In PhysioNet that pays, because sepsis comes later in the stay. Only 15 % of septic stays are positive from hour 1 there.
  - In MIMIC (82 %) and eICU (79 %) most sepsis is present near admission, so long non-septic stays collect high scores.
- **Within the first 48 ICU hours v2 stays above NEWS2 on all three datasets.** That stratum was
  chosen after seeing the all-hours result and must be confirmed on fresh data.
- **Limits:**
  - eICU records few cultures: 241 of 2,313 stays. Sepsis-3 is under-found there.
  - The MIMIC demo is small and 43 % septic.
  - Both demos have now been looked at. A model changed in response is no longer externally tested on them.

## v2 time-balanced (`xgb_clinical_v2_notime`, 2026-11-12)

`scripts/train_notime.py`: v2 recipe without the six context inputs, with TRAIN rows reweighted so
label prevalence is equal in every ICU-hour band.
- Score–ICU-hour correlation: validation 0.14 (v2 0.58 on test).
- Hourly AUROC, all ICU hours:
  - PhysioNet test 0.785 (0.77–0.80)
  - MIMIC-IV demo 0.730 (0.63–0.82)
  - eICU demo 0.699 (0.65–0.75)
  - NEWS2 on the same three: 0.684 / 0.619 / 0.637
- Built after the demos were seen, so its external numbers are development results, not a clean
  external test.
- A first attempt under the same id dropped features with |rho| ≥ 0.30 against ICU hour. None
  qualified, its test split was read once (AUROC 0.805), and it was replaced.

## PhysioNet 2012: in-hospital death (2026-11-15)

`scripts/evaluate_mortality_2012.py` on 11,987 stays (first 48 h; MIMIC-II, the same hospital as
PhysioNet 2019 system A; no antibiotics or cultures, so no sepsis label).
- AUROC for in-hospital death, highest score in hours 1–24:
  - V1 0.680
  - v2 time-balanced 0.672
  - SAPS-I as released 0.660
  - v2 0.649
  - NEWS2 0.624
- Alerts within 48 h among survivors:
  - v2 58 %
  - v2 time-balanced 41 %
  - V1 15 %
  - NEWS2 ≥ 5 87 %
- The scores track illness severity, but the alert rate in this population is high. A new site
  must set its own threshold.

## Not established

Performance on Thai patients or on any hospital with full-size data outside PhysioNet 2019 (the
demos above are small); performance outside ICU; effect on antibiotic timing, mortality or
workload; behaviour under real-time data delays; fairness across age and sex subgroups (not
analysed). Calibration must be redone on local data before the probability is shown to clinicians
at a new site. The time drift above must be removed before any external claim.
