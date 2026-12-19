# SepsisLens

An early-warning monitor prototype for sepsis in intensive care. It replays de-identified ICU records hour by
hour, scores each hour with an XGBoost model, and explains every alert with exact TreeSHAP values, next to the
SIRS, qSOFA and partial SOFA rule scores.

**Research prototype, not for clinical use.**

[Live demo](https://sepsislens-zfvypsxu5ndedth8zoxhdh.streamlit.app) (eleven public records; may take a minute to wake up) · [Model card](docs/MODEL_CARD.md) ·
[![CI](https://github.com/solicwe/SepsisLens/actions/workflows/ci.yml/badge.svg)](https://github.com/solicwe/SepsisLens/actions/workflows/ci.yml)

<p>
  <img src="assets/screenshots/01-bed-detail.jpg" width="49%" alt="Bed view: vital signs, AI risk curve, SIRS and qSOFA, and the handover summary" />
  <img src="assets/screenshots/02-ward-overview.jpg" width="49%" alt="Ward overview sorted by alert level" />
</p>

<sub>Public PhysioNet Challenge 2019 records (CC BY 4.0) with the default model, hour 36 of the replay. Screen text is in Thai.</sub>

## Highlights

- Hourly AUROC 0.804 on a held-out test split of 8,068 patients, with the drop on other ICU datasets reported
  beside it (0.61 and 0.52).
- A workup list, a Thai handover summary (rule based, with optional Gemini text if you supply your own API key)
  and an audit log stored in SQLite.
- A model loads only when its files match the SHA-256 checksums in its manifest.
- 323 tests, run in CI on Python 3.12 and 3.13.
- Developed by a team of two between 5 September and 20 November 2026, and published later as a single commit,
  so the commit history does not show the development period.

## Models

| Model ID | Inputs | Use |
| --- | --- | --- |
| `xgb_frozen_v1` | 40 raw PhysioNet 2019 features | Frozen reference model |
| `xgb_clinical_v2` | Engineered physiological features and admission context | Comparison |
| `xgb_clinical_v2_noctx` | Without admission context | Comparison |
| `xgb_clinical_v2_notime` | Time-balanced variant | Default in the monitor |

The default is set in `configs/model.yaml`. To use the frozen model, choose the entry ending in "(frozen)" in the
ward set-up menu.

## Results

Frozen model `xgb_frozen_v1`, held-out test split of 8,068 patients (587 with a sepsis label),
split by patient from 40,336 records (60/20/20, seed 42):

| Metric | Value |
| --- | --- |
| AUROC, hourly | 0.804 |
| AUPRC, hourly (prevalence 0.018) | 0.086 |
| Sepsis patients who receive an alert at any time | 65.2% |
| Non-sepsis patients who receive an alert | 18.3% |
| Precision per alerted patient | 21.9% |

**The model transfers poorly to other data sources.** Hourly AUROC over all ICU hours falls to
**0.61** on the MIMIC-IV demo (130 stays) and **0.52** on the eICU demo (2,313 stays).

The default model `xgb_clinical_v2_notime` has hourly AUROC 0.785 on the same test split, and 0.73
and 0.70 on the two demos. It was built after the demo results had been seen, so those two numbers
are development results and not a clean external test.

Limits:

- All results are retrospective. There is no prospective or clinical validation.
- The label is derived from Sepsis-3 criteria and is not an adjudicated time of clinical onset.
- The frozen model's test split had been inspected in earlier project work.

Details are in `docs/MODEL_CARD.md` and `docs/BENCHMARK_LANDSCAPE.md`.

## Data

No patient data or datasets are included in this repository. Download them from PhysioNet and
follow the license of each dataset, including its citation requirements.

| Dataset | Used for | License | Put it in |
| --- | --- | --- | --- |
| [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) (doi:10.13026/v64v-d857) | Training, testing, replay | CC BY 4.0 | `training_setA/`, `training_setB/` |
| [MIMIC-IV demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) | External test (optional) | ODbL 1.0 | `data/mimic-iv-clinical-database-demo-2.2/` |
| [eICU-CRD demo 2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/) | External test (optional) | ODbL 1.0 | `data/eicu-crd-demo-2.0.1/` |
| [PhysioNet/CinC Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) | Mortality comparison (optional) | ODC-By 1.0 | `data/challenge-2012-1.0.0/` |

The models in `artifacts/` were trained on the Challenge 2019 data: Reyna et al., "Early Prediction
of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019", Critical Care
Medicine, doi:10.1097/CCM.0000000000004145.

## Run

Requires Python 3.12 or newer (the pinned xgboost 3.4.1 does not install on 3.11). Download the Challenge 2019 data first and place the two folders
`training_setA` and `training_setB` in the project root.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_monitor.py
```

Open the address shown in the terminal (normally http://localhost:8501).

## Try it without the dataset

`demo_data/` holds eleven public Challenge 2019 records, so the monitor runs without downloading anything:

```bash
python -m pip install -r requirements.txt
streamlit run demo_app.py
```

The online demo above is this file deployed on Streamlit Community Cloud with Python 3.12.
It uses the same model and screens as `run_monitor.py`; only the patient list is limited to the eleven records.

## Test

```bash
python -m pytest
```

The suite has 323 tests. Without the datasets, 11 of them are skipped and the rest pass.

## Model integrity

Every model folder has a `manifest.json` with SHA-256 checksums. A model loads only when its files
match. The frozen model files are also checked by the tests:

```
xgb_model.json         40115be046db4f66fa4ba9027744576ee6e127ac825d43a553a5b633d07313f5
sepsis_imputer.joblib  21dbb00e38266e08c19192f9cd0259094396061af650817c6bdbf2869f4ef697
```

`scripts/train_models.py` retrains the comparison model and rewrites files in `artifacts/`.

## Credits

The first version of SepsisLens is published at
[BEMO-Panu/Ai-Sepsis](https://github.com/BEMO-Panu/Ai-Sepsis). This repository reuses the following
from it:

- the frozen XGBoost model and its imputer (`artifacts/xgb_frozen_v1/`);
- the logo (`assets/branding/sepsislens-logo-v1.png`);
- parts of the database schema (`src/sepsislens/infrastructure/database.py`).
