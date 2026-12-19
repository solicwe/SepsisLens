"""Canonical contract, unit conversion, and the three dataset adapters."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from sepsislens.adapters.datasets import build_adapter, units
from sepsislens.adapters.datasets.base_adapter import (DatasetError, PatientRef, ValidationReport,
                                                       hourly_from_events, to_canonical)
from sepsislens.adapters.datasets.mimic_eicu_adapter import MimicIVAdapter
from sepsislens.adapters.datasets.thai_hospital_adapter import (ThaiHospitalAdapter,
                                                                buddhist_to_gregorian, parse_times)
from sepsislens.domain.variables import MODEL_FEATURES
from tests.conftest import make_frame, needs_physionet


# ---------------------------------------------------------------- canonical contract
def test_canonical_orders_columns_and_sorts_hours():
    frame = make_frame(3).iloc[::-1]
    out = to_canonical(frame)
    assert list(out.columns) == list(MODEL_FEATURES)
    assert out.ICULOS.tolist() == [1.0, 2.0, 3.0] and out.dtypes.eq(np.float64).all()


@pytest.mark.parametrize("mutate,message", [
    (lambda f: f.drop(columns=["Lactate"]), "Missing canonical columns"),
    (lambda f: f.assign(ICULOS=[1, 1, 2]), "Duplicate"),
    (lambda f: f.assign(ICULOS=[0, 1, 2]), "positive integer"),
    (lambda f: f.assign(ICULOS=[1, 1.5, 2]), "positive integer"),
    (lambda f: f.assign(HR=[80, np.inf, 80]), "Infinite"),
    (lambda f: f.assign(HR=["a", "b", "c"]), "not numeric"),
    (lambda f: f.iloc[0:0], "empty"),
])
def test_canonical_rejects_broken_frames(mutate, message):
    with pytest.raises(DatasetError, match=message):
        to_canonical(mutate(make_frame(3)))


def test_canonical_blanks_impossible_values_only_when_asked():
    frame = make_frame(3, HR=[80.0, 900.0, 85.0], Temp=[36.5, 5.0, 37.0])
    assert to_canonical(frame).HR.tolist() == [80.0, 900.0, 85.0]
    report = ValidationReport()
    cleaned = to_canonical(frame, reject_implausible=True, report=report)
    assert np.isnan(cleaned.HR[1]) and np.isnan(cleaned.Temp[1])
    assert report.rejected == {"HR": 1, "Temp": 1} and report.total_rejected == 2


def test_patient_ref_blocks_path_traversal():
    with pytest.raises(DatasetError):
        PatientRef("../secret", "A")


def test_hourly_binning_drops_pre_admission_events_and_keeps_empty_hours():
    start = pd.Timestamp("2026-11-10 08:00")
    events = pd.DataFrame({
        "time": pd.to_datetime(["2026-11-10 07:30", "2026-11-10 08:10", "2026-11-10 08:50", "2026-11-10 10:05"]),
        "variable": ["HR", "HR", "HR", "HR"], "value": [50.0, 90.0, 96.0, 110.0]})
    hourly = hourly_from_events(events, start=start)
    assert hourly.ICULOS.tolist() == [1, 2, 3]
    assert hourly.HR.tolist()[0] == 96.0 and np.isnan(hourly.HR[1]) and hourly.HR[2] == 110.0
    assert hourly_from_events(events, start=start, aggregate="mean").HR[0] == 93.0


# ---------------------------------------------------------------- units
@pytest.mark.parametrize("variable,value,unit,expected", [
    ("Creatinine", 176.8, "µmol/L", 2.0),
    ("WBC", 15200, "cells/µL", 15.2),
    ("WBC", 15.2, "×10³/µL", 15.2),
    ("Platelets", 89000, "/mm3", 89.0),
    ("FiO2", 40, "%", 0.40),
    ("Temp", 101.3, "°F", 38.5),
    ("Glucose", 10, "mmol/L", 180.16),
    ("Bilirubin_total", 34.2, "umol/L", 2.0),
    ("Lactate", 36.03, "mg/dL", 4.0),
    ("Hgb", 104, "g/L", 10.4),
    ("PaCO2", 5.33, "kPa", 39.98),
    ("BUN", 10, "mmol/L", 28.01),
])
def test_unit_conversion(variable, value, unit, expected):
    assert units.convert(variable, value, unit) == pytest.approx(expected, rel=2e-3)


def test_unknown_unit_is_an_error_not_a_guess():
    with pytest.raises(DatasetError, match="Unknown unit"):
        units.convert("Creatinine", 1.0, "furlongs")


# ---------------------------------------------------------------- Thai calendar
def test_buddhist_era_conversion():
    assert buddhist_to_gregorian("10/11/2569 08:30") == "10/11/2026 08:30"
    assert buddhist_to_gregorian("2569-11-10T08:30:00") == "2026-11-10T08:30:00"
    assert buddhist_to_gregorian("10/11/2026 08:30") == "10/11/2026 08:30"
    parsed = parse_times(pd.Series(["10/11/2569 08:30"]), calendar="buddhist")
    assert parsed[0] == pd.Timestamp("2026-11-10 08:30")


# ---------------------------------------------------------------- Thai hospital adapter
THAI_WIDE = """an,sex,age_years,icu_admit_datetime,chart_datetime,pulse,spo2,temp,sbp,map,rr,fio2,wbc,cr,lactate
AN001,ชาย,67,10/11/2569 08:00,10/11/2569 08:15,112,93,38.6,96,66,24,40,15200,176.8,
AN001,ชาย,67,10/11/2569 08:00,10/11/2569 09:20,118,92,38.9,92,63,26,40,,,3.4
AN001,ชาย,67,10/11/2569 08:00,10/11/2569 11:05,999,91,39.0,88,60,28,50,,,
AN002,หญิง,54,10/11/2569 10:00,10/11/2569 10:30,84,98,36.8,124,88,16,21,7800,70.7,
"""


def thai_config(path, **overrides):
    config = dict(
        adapter="thai_hospital", site="TH-TEST", format="wide_csv", path=str(path),
        patient_id={"column": "an"},
        time={"column": "chart_datetime", "icu_admit_column": "icu_admit_datetime", "calendar": "buddhist"},
        static={"Age": {"column": "age_years"}, "Gender": {"column": "sex", "map": {"ชาย": 1, "หญิง": 0}},
                "Unit1": {"value": 1}, "Unit2": {"value": 0}, "HospAdmTime": {"value": 0}},
        columns={"HR": {"column": "pulse", "unit": "/min"}, "O2Sat": {"column": "spo2", "unit": "%"},
                 "Temp": {"column": "temp", "unit": "C"}, "SBP": {"column": "sbp", "unit": "mmHg"},
                 "MAP": {"column": "map", "unit": "mmHg"}, "Resp": {"column": "rr", "unit": "/min"},
                 "FiO2": {"column": "fio2", "unit": "%"}, "WBC": {"column": "wbc", "unit": "cells/uL"},
                 "Creatinine": {"column": "cr", "unit": "umol/L"},
                 "Lactate": {"column": "lactate", "unit": "mmol/L"}})
    config.update(overrides)
    return config


@pytest.fixture
def thai_csv(tmp_path):
    path = tmp_path / "icu_export.csv"
    path.write_text(THAI_WIDE, encoding="utf-8-sig")
    return path


def test_thai_wide_csv_maps_schema_units_calendar_and_hours(thai_csv):
    adapter = ThaiHospitalAdapter(thai_config(thai_csv))
    assert [r.patient_id for r in adapter.list_patients()] == ["AN001", "AN002"]
    frame = adapter.load_patient(PatientRef("AN001", "TH-TEST"))
    assert list(frame.columns) == list(MODEL_FEATURES)
    assert frame.ICULOS.tolist() == [1.0, 2.0, 3.0, 4.0]            # 08:15, 09:20, (empty), 11:05
    first = frame.iloc[0]
    assert first.HR == 112 and first.WBC == pytest.approx(15.2) and first.FiO2 == pytest.approx(0.40)
    assert first.Creatinine == pytest.approx(2.0, rel=1e-3)
    assert frame.Lactate[1] == pytest.approx(3.4) and np.isnan(frame.Lactate[0])
    assert np.isnan(frame.HR[2]) and frame.iloc[2][["SBP", "Temp"]].isna().all()   # hour with no charting
    assert (frame.Age == 67).all() and (frame.Gender == 1).all() and (frame.Unit1 == 1).all()
    assert np.isnan(frame.Platelets).all()                           # unmapped variables stay missing


def test_thai_adapter_rejects_impossible_values_and_reports_them(thai_csv):
    adapter = ThaiHospitalAdapter(thai_config(thai_csv))
    frame = adapter.load_patient(PatientRef("AN001", "TH-TEST"))
    assert np.isnan(frame.HR[3])                                     # HR 999 is impossible
    assert adapter.reports["AN001"].rejected == {"HR": 1}
    assert frame.SBP[3] == 88                                        # the rest of that row is kept


def test_thai_adapter_female_and_second_patient(thai_csv):
    frame = ThaiHospitalAdapter(thai_config(thai_csv)).load_patient(PatientRef("AN002", "TH-TEST"))
    assert (frame.Gender == 0).all() and frame.Creatinine[0] == pytest.approx(0.8, rel=1e-3)
    assert frame.FiO2[0] == pytest.approx(0.21)


def test_thai_adapter_config_errors_are_explicit(thai_csv):
    with pytest.raises(DatasetError, match="not canonical"):
        ThaiHospitalAdapter(thai_config(thai_csv, columns={"Pulse": {"column": "pulse"}}))
    with pytest.raises(DatasetError, match="missing columns"):
        ThaiHospitalAdapter(thai_config(thai_csv, columns={"HR": {"column": "nope"}})).list_patients()
    bad_unit = thai_config(thai_csv)
    bad_unit["columns"]["Creatinine"]["unit"] = "stones"
    with pytest.raises(DatasetError, match="Unknown unit"):
        ThaiHospitalAdapter(bad_unit).list_patients()
    bad_sex = thai_config(thai_csv)
    bad_sex["static"]["Gender"]["map"] = {"M": 1}
    with pytest.raises(DatasetError, match="not in the configured map"):
        ThaiHospitalAdapter(bad_sex).list_patients()
    with pytest.raises(FileNotFoundError):
        ThaiHospitalAdapter(thai_config(thai_csv)).load_patient(PatientRef("AN999", "TH-TEST"))


def test_thai_long_csv_with_per_row_units(tmp_path):
    path = tmp_path / "lis.csv"
    path.write_text(
        "an,result_time,item_code,result_value,result_unit\n"
        "AN010,2026-11-10 08:05,8867-4,121,/min\n"
        "AN010,2026-11-10 08:40,2160-0,221,umol/L\n"
        "AN010,2026-11-10 09:10,2160-0,2.6,mg/dL\n"
        "AN010,2026-11-10 09:15,LOCAL-XYZ,5,\n", encoding="utf-8")
    config = dict(adapter="thai_hospital", site="TH-LIS", format="long_csv", path=str(path),
                  patient_id={"column": "an"}, time={"column": "result_time", "dayfirst": False},
                  long={"code_column": "item_code", "value_column": "result_value", "unit_column": "result_unit"},
                  codes={"HR": {"codes": ["8867-4"], "unit": "/min"},
                         "Creatinine": {"codes": ["2160-0"], "unit": "mg/dL"}})
    frame = build_adapter(config, tmp_path).load_patient(PatientRef("AN010", "TH-LIS"))
    assert frame.HR[0] == 121
    assert frame.Creatinine.tolist() == pytest.approx([2.5, 2.6], rel=1e-3)


def test_thai_fhir_bundle_with_blood_pressure_components(tmp_path):
    def observation(code, value, unit, when, components=None):
        resource = {"resourceType": "Observation", "subject": {"reference": "Patient/P77"},
                    "effectiveDateTime": when, "code": {"coding": [{"system": "http://loinc.org", "code": code}]}}
        if value is not None:
            resource["valueQuantity"] = {"value": value, "unit": unit}
        if components:
            resource["component"] = [
                {"code": {"coding": [{"code": c}]}, "valueQuantity": {"value": v, "unit": "mmHg"}}
                for c, v in components]
        return {"resource": resource}

    bundle = {"resourceType": "Bundle", "entry": [
        {"resource": {"resourceType": "Patient", "id": "P77", "gender": "female", "birthDate": "1960-05-01"}},
        {"resource": {"resourceType": "Encounter", "subject": {"reference": "Patient/P77"},
                      "period": {"start": "2026-11-10T08:00:00+07:00"}}},
        observation("8867-4", 108, "/min", "2026-11-10T08:20:00+07:00"),
        observation("85354-9", None, None, "2026-11-10T08:25:00+07:00", [("8480-6", 94), ("8462-4", 52)]),
        observation("2524-7", 4.4, "mmol/L", "2026-11-10T09:30:00+07:00"),
    ]}
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    config = dict(adapter="thai_hospital", site="TH-FHIR", format="fhir_bundle", path=str(path),
                  time={"dayfirst": False},
                  codes={"HR": {"codes": ["8867-4"], "unit": "/min"}, "SBP": {"codes": ["8480-6"], "unit": "mmHg"},
                         "DBP": {"codes": ["8462-4"], "unit": "mmHg"},
                         "Lactate": {"codes": ["2524-7"], "unit": "mmol/L"}})
    frame = ThaiHospitalAdapter(config).load_patient(PatientRef("P77", "TH-FHIR"))
    assert frame.ICULOS.tolist() == [1.0, 2.0]
    assert (frame.HR[0], frame.SBP[0], frame.DBP[0]) == (108, 94, 52)
    assert frame.Lactate[1] == pytest.approx(4.4)
    assert (frame.Gender == 0).all() and (frame.Age == 66).all()


def test_template_config_is_valid_yaml_with_canonical_names(project_root):
    template = yaml.safe_load((project_root / "configs/datasets/thai_hospital_template.yaml").read_text("utf-8"))
    ThaiHospitalAdapter(template, project_root)            # mapping names are validated on construction
    for name, spec in template["columns"].items():
        assert units.known_units(name), name
        units.convert(name, 1.0, spec.get("unit", ""))


# ---------------------------------------------------------------- MIMIC-IV adapter (synthetic tables)
@pytest.fixture
def mimic_root(tmp_path):
    (tmp_path / "icu").mkdir()
    (tmp_path / "hosp").mkdir()
    pd.DataFrame([dict(subject_id=1, hadm_id=10, stay_id=100, first_careunit="Medical Intensive Care Unit (MICU)",
                       intime="2150-01-01 10:00:00", outtime="2150-01-02 10:00:00")]
                 ).to_csv(tmp_path / "icu/icustays.csv", index=False)
    chart = [(100, "2150-01-01 10:20:00", 220045, 104), (100, "2150-01-01 10:20:00", 223835, 50),
             (100, "2150-01-01 10:20:00", 220277, 94), (100, "2150-01-01 10:30:00", 220739, 3),
             (100, "2150-01-01 10:30:00", 223900, 4), (100, "2150-01-01 10:30:00", 223901, 6),
             (100, "2150-01-01 11:30:00", 220739, 4), (100, "2150-01-01 10:05:00", 226512, 80)]
    pd.DataFrame(chart, columns=["stay_id", "charttime", "itemid", "valuenum"]
                 ).to_csv(tmp_path / "icu/chartevents.csv", index=False)
    pd.DataFrame([(100, "2150-01-01 10:40:00", 226559, 30), (100, "2150-01-01 10:55:00", 226559, 10)],
                 columns=["stay_id", "charttime", "itemid", "value"]
                 ).to_csv(tmp_path / "icu/outputevents.csv", index=False)
    pd.DataFrame([(1, 10, "2150-01-01 10:45:00", 50813, 3.2), (1, 10, "2150-01-01 09:00:00", 50813, 9.9),
                  (1, 10, "2150-01-01 11:10:00", 50821, 75)],
                 columns=["subject_id", "hadm_id", "charttime", "itemid", "valuenum"]
                 ).to_csv(tmp_path / "hosp/labevents.csv", index=False)
    pd.DataFrame([dict(subject_id=1, gender="F", anchor_age=71)]).to_csv(tmp_path / "hosp/patients.csv", index=False)
    pd.DataFrame([dict(hadm_id=10, admittime="2150-01-01 04:00:00")]).to_csv(tmp_path / "hosp/admissions.csv", index=False)
    return tmp_path


def test_mimic_adapter_builds_gcs_urine_and_statics(mimic_root, project_root):
    config = yaml.safe_load((project_root / "configs/datasets/mimic_iv.yaml").read_text("utf-8"))
    config["root"] = str(mimic_root)
    config.pop("labels", None)                                  # no label tables in this synthetic release
    adapter = MimicIVAdapter(config)
    assert adapter.list_patients() == [PatientRef("100", "MIMIC")]
    frame = adapter.load_patient(PatientRef("100", "MIMIC"))
    assert frame.ICULOS.tolist() == [1.0, 2.0]
    assert frame.HR[0] == 104 and frame.FiO2[0] == pytest.approx(0.5)
    assert frame.GCS[0] == 13 and np.isnan(frame.GCS[1])       # hour 2 has only the eye component
    assert frame.Lactate[0] == pytest.approx(3.2)               # the pre-admission 9.9 is not used
    assert frame.PaO2[1] == 75
    assert frame.UrineOutput[0] == pytest.approx(0.5)           # 40 mL in the hour / 80 kg
    assert (frame.Age == 71).all() and (frame.Gender == 0).all()
    assert (frame.Unit1 == 1).all() and (frame.Unit2 == 0).all() and (frame.HospAdmTime == -6).all()
    assert adapter.load_labels(PatientRef("100", "MIMIC")) is None


# ---------------------------------------------------------------- PhysioNet 2019 (real files)
@needs_physionet
def test_physionet_adapter_returns_canonical_frame_without_label(physionet):
    frame = physionet.load_patient(PatientRef("p000009", "A"))
    assert list(frame.columns) == list(MODEL_FEATURES) and "SepsisLabel" not in frame
    assert frame.ICULOS.is_monotonic_increasing and frame.dtypes.eq(np.float64).all()
    labels = physionet.load_labels(PatientRef("p000009", "A"))
    assert len(labels) == len(frame) and set(labels.unique()) <= {0.0, 1.0}


@needs_physionet
def test_physionet_adapter_sites_listing_and_fingerprint(physionet):
    assert physionet.sites() == ("A", "B")
    assert [r.patient_id for r in physionet.list_patients("A", limit=2)] == ["p000001", "p000002"]
    assert physionet.list_patients("B", limit=1)[0].patient_id.startswith("p1")
    fingerprint = physionet.source_fingerprint(PatientRef("p000001", "A"))
    assert len(fingerprint) == 64 and fingerprint == physionet.source_fingerprint(PatientRef("p000001", "A"))
    assert not physionet.has_patient(PatientRef("p999999", "A"))
    with pytest.raises(DatasetError):
        physionet.load_patient(PatientRef("p000001", "Z"))


def test_build_adapter_rejects_unknown_kind(tmp_path):
    with pytest.raises(DatasetError, match="Unknown dataset adapter"):
        build_adapter({"adapter": "oracle_magic"}, tmp_path)
