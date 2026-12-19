"""Sepsis-3 labeller used to put PhysioNet-style labels on other ICU datasets."""
import numpy as np
import pandas as pd

from sepsislens.ml.training import sepsis3 as s3


def stay(hours=40, **columns):
    frame = pd.DataFrame({"ICULOS": np.arange(1, hours + 1)})
    for name in ("PaO2", "FiO2", "Platelets", "Bilirubin_total", "MAP", "GCS", "Creatinine"):
        frame[name] = columns.get(name, np.nan)
    index = frame["ICULOS"]
    return s3.LabelInputs(frame, columns.get("vent", pd.Series(False, index=index)),
                          columns.get("vaso", pd.DataFrame(index=index)), columns.get("urine", pd.Series(np.nan, index=index)),
                          columns.get("abx", []), columns.get("cultures", []))


def test_suspicion_pairs_antibiotic_and_culture_as_seymour_and_physionet():
    assert s3.suspicion_times([10], [20]) == [10.0]          # antibiotic first, culture within 24 h
    assert s3.suspicion_times([60], [5]) == [5.0]            # culture first, antibiotic within 72 h
    assert s3.suspicion_times([10], [40]) == []              # culture 30 h after the antibiotic
    assert s3.suspicion_times([80], [0]) == []               # antibiotic 80 h after the culture
    assert s3.suspicion_times([-3], [-2]) == [-3.0]          # before ICU admission still counts


def test_platelet_drop_gives_onset_and_physionet_labels():
    platelets = np.where(np.arange(1, 41) >= 15, 40.0, 200.0)      # coagulation 0 -> 3 at hour 15
    inputs = stay(Platelets=platelets, abx=[14], cultures=[16])
    label, t = s3.label_stay(inputs)
    assert t == 14.0                                               # min(t_suspicion 14, t_SOFA 15)
    assert label.tolist() == [0.0] * 7 + [1.0] * 33                 # positive from hour 8 = 14 - 6


def test_no_sofa_rise_or_no_suspicion_means_no_sepsis():
    assert s3.label_stay(stay(Platelets=200.0, abx=[14], cultures=[16]))[1] is None
    platelets = np.where(np.arange(1, 41) >= 15, 40.0, 200.0)
    assert s3.label_stay(stay(Platelets=platelets))[1] is None
    late = np.where(np.arange(1, 41) >= 35, 40.0, 200.0)                # rise 21 h after suspicion: outside +12 h
    assert s3.label_stay(stay(Platelets=late, abx=[14], cultures=[16]))[1] is None


def test_sofa_cardiovascular_and_respiratory_rules():
    index = pd.Index(range(1, 11))
    vaso = pd.DataFrame({"norepinephrine": [np.nan] * 5 + [0.05, 0.2, -1, np.nan, np.nan]}, index=index)
    sofa = s3.sofa_hourly(stay(10, MAP=80.0, vaso=vaso))
    assert sofa["cardiovascular"].tolist()[:8] == [0, 0, 0, 0, 0, 3, 4, 4]      # worst of 24 h keeps 4
    hourly = s3.sofa_hourly(stay(3, PaO2=[80, 80, 80], FiO2=[0.5, np.nan, np.nan]))
    assert hourly["respiration"].tolist() == [3 - 1, 2, 2]                       # P/F 160: 3 only with ventilation
    vent = pd.Series([True, True, True], index=range(1, 4))
    assert s3.sofa_hourly(stay(3, PaO2=[80, 80, 80], FiO2=[0.5, np.nan, np.nan], vent=vent))["respiration"].max() == 3


def test_urine_needs_a_full_day_with_at_least_twelve_recorded_hours():
    index = pd.Index(range(1, 31))
    sparse = pd.Series([np.nan] * 30, index=index)
    sparse.iloc[[2, 10, 20]] = 50.0                                   # three entries in a day: not usable
    assert np.isnan(s3.sofa_hourly(stay(30, urine=sparse))["renal"]).all()
    hourly = pd.Series(10.0, index=index)                             # 240 mL / 24 h -> renal 3
    assert s3.sofa_hourly(stay(30, urine=hourly))["renal"].iloc[-1] == 3
