# Intended use and device description (draft)

Research Prototype — Not for Clinical Use. This is the manufacturer-side statement a regulatory
file starts from. It is not a claim that the software meets any requirement yet.

## Intended use (proposed)

SepsisLens is software that runs on a hospital computer. It displays ICU patients' vital signs,
laboratory results and bedside findings together with:

- an hourly machine-learning estimate of sepsis risk;
- published screening scores (SIRS, qSOFA, partial SOFA);
- reminders of the Surviving Sepsis Campaign 2026 bundle.

Its purpose is to help ICU nurses and physicians notice adult patients who may be developing
sepsis and to track bundle tasks.

It does not diagnose sepsis, does not decide or deliver treatment, and does not replace clinical
assessment. Every output names its source. Volumes and drug choices come only from the guideline
or from the hospital's own documents.

## Users and environment

- **Users:** registered nurses and physicians working in an adult ICU, trained on the monitor.
  Accounts are personal and each role has its own permissions (`configs/permissions.yaml`).
- **Environment:** an ICU workstation, with an optional wall display.
- **Data:** received from the hospital's interface engine (FHIR R4 or HL7 v2), or entered at the
  bedside.

## Not intended for

- Children, obstetric patients, or patients outside the ICU. The model was developed on adult ICU
  data only.
- Use as a **primary alarm system**. SepsisLens raises visual secondary notifications only. The
  bedside monitors remain the alarm system for physiological limits (IEC 60601-1-8 applies to
  them). SepsisLens has no audible alarm, by design.
- Autonomous treatment. No order is placed by the software.
- Use while the data feed is down. The screen shows the gap, and advice is withheld when data are
  not current.

## Software safety classification (proposal, IEC 62304)

- **Proposed class: B** (non-serious injury possible).
  - A wrong or missed notification could delay recognition. In the intended use, clinicians assess
    the patient and the primary monitors alarm independently, so a software failure alone is not
    expected to cause serious injury.
  - The class must be confirmed by the manufacturer's risk analysis (`docs/HAZARD_LOG.md`). A
    regulator or notified body may assign class C because the context is time-critical.
- **Regulatory pathway:** to be confirmed with the authority. In Thailand that is the Thai FDA,
  Medical Device Control Division, under the Medical Device Act. Under the US FDA's 2022
  Clinical Decision Support guidance, time-critical alerts are generally device functions.

## Evidence available in this repository

| Item | Where |
| --- | --- |
| Hazards, controls and their tests | `docs/HAZARD_LOG.md`, `docs/regulatory/TRACEABILITY.md` |
| Third-party software | `docs/regulatory/SOUP.md` |
| Model development and performance | `docs/MODEL_CARD.md`, `artifacts/training_report.json`, `artifacts/benchmark_report.json` |
| Independent audit | `docs/RED_TEAM_AUDIT.md` |
| External-validation procedure | `scripts/external_validation.py`, `docs/CLINICAL_VALIDATION_EC_PROPOSAL.md` |
| Usability test kit | `docs/usability/USABILITY_TEST_KIT.md` |
| Integration | `docs/LIVE_INTEGRATION.md` |

## What only the manufacturer and the hospital can add

- A legal manufacturer with an ISO 13485 quality system.
- Clinical evaluation with Thai data.
- Summative usability results.
- Post-market surveillance.
- The authority's decision on class and pathway.
