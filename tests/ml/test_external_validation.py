"""External validation pipeline on a Thai-format export with a separate onset file."""
import importlib.util
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from sepsislens.adapters.datasets.base_adapter import PatientRef
from sepsislens.adapters.datasets.thai_hospital_adapter import ThaiHospitalAdapter


def thai_export(tmp_path, n=40, hours=30, seed=7):
    """Wide CSV in Buddhist-era dates; even admissions develop sepsis at hour 20."""
    rng = np.random.default_rng(seed)
    rows, onsets = [], []
    for i in range(n):
        an = f"AN{i:03d}"
        admit = datetime(2026, 10, 1, 8, 0) + timedelta(days=i)
        septic = i % 2 == 0
        for h in range(hours):
            when = admit + timedelta(hours=h, minutes=15)
            drift = max(0, h - 12) if septic else 0
            rows.append(dict(an=an, chart=f"{when:%d/%m}/{when.year + 543} {when:%H:%M}", age=50 + i % 30,
                             sex="ชาย" if i % 3 else "หญิง", pulse=80 + 3 * drift + rng.normal(0, 4),
                             sbp=125 - 2.5 * drift + rng.normal(0, 5), map=85 - 1.8 * drift + rng.normal(0, 4),
                             rr=16 + 0.6 * drift + rng.normal(0, 1.5), temp=37.0 + 0.08 * drift + rng.normal(0, 0.2),
                             spo2=97 - 0.2 * drift + rng.normal(0, 0.8), icu_admit=f"{admit:%d/%m}/{admit.year + 543} {admit:%H:%M}"))
        if septic:
            onset = admit + timedelta(hours=19, minutes=30)
            onsets.append(dict(an=an, onset=f"{onset:%d/%m}/{onset.year + 543} {onset:%H:%M}"))
    pd.DataFrame(rows).to_csv(tmp_path / "icu.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(onsets).to_csv(tmp_path / "onset.csv", index=False, encoding="utf-8-sig")
    return dict(adapter="thai_hospital", site="TH-TEST", format="wide_csv", path=str(tmp_path / "icu.csv"),
                patient_id={"column": "an"},
                time={"column": "chart", "icu_admit_column": "icu_admit", "calendar": "buddhist", "dayfirst": True},
                static={"Age": {"column": "age"}, "Gender": {"column": "sex", "map": {"ชาย": 1, "หญิง": 0}},
                        "Unit1": {"value": 1}, "Unit2": {"value": 0}, "HospAdmTime": {"value": 0}},
                columns={"HR": {"column": "pulse", "unit": "/min"}, "SBP": {"column": "sbp", "unit": "mmHg"},
                         "MAP": {"column": "map", "unit": "mmHg"}, "Resp": {"column": "rr", "unit": "/min"},
                         "Temp": {"column": "temp", "unit": "C"}, "O2Sat": {"column": "spo2", "unit": "%"}},
                labels={"path": str(tmp_path / "onset.csv"), "patient_column": "an", "onset_column": "onset",
                        "shift_hours": 6})


def test_labels_follow_the_physionet_rule_and_stay_out_of_the_features(tmp_path):
    adapter = ThaiHospitalAdapter(thai_export(tmp_path, n=4))
    septic, other = PatientRef("AN000", "TH-TEST"), PatientRef("AN001", "TH-TEST")
    labels = adapter.load_labels(septic)
    assert labels.tolist() == [0.0] * 13 + [1.0] * 17           # onset in hour 20 -> positive from hour 14
    assert adapter.load_labels(other).sum() == 0
    assert "SepsisLabel" not in adapter.load_patient(septic).columns
    config = thai_export(tmp_path, n=4)
    config.pop("labels")
    assert ThaiHospitalAdapter(config).load_labels(septic) is None


def test_external_validation_writes_a_report_with_local_recalibration(tmp_path, project_root):
    import yaml
    dataset = tmp_path / "hosp.yaml"
    dataset.write_text(yaml.safe_dump(thai_export(tmp_path), allow_unicode=True), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("external_validation", project_root / "scripts" / "external_validation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "out"
    assert module.main(["--dataset", str(dataset), "--models", "xgb_clinical_v2", "--recalibrate", "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["patients"] == 40 and report["septic_patients"] == 20
    shipped = report["models"]["xgb_clinical_v2"]["shipped"]
    assert 0.5 < shipped["auroc_patient"] <= 1.0 and shipped["utility_official"] is not None
    assert {"mean_predicted", "observed_rate", "ece_10_bins"} <= set(shipped["calibration"])
    recal = report["models"]["xgb_clinical_v2"]["recalibration"]
    assert recal["evaluation_half_local"]["calibration"]["mean_predicted"] == pytest.approx(
        recal["evaluation_half_local"]["calibration"]["observed_rate"], abs=0.08)
    assert "External validation: TH-TEST" in (out / "report.md").read_text(encoding="utf-8")
