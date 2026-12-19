"""PhysioNet/CinC Challenge 2012 records -> canonical hourly frames (evaluation only).

Source: https://physionet.org/content/challenge-2012/1.0.0/ (open access). Each record is a text
file `Time,Parameter,Value` covering the first 48 ICU hours; `Time` is hh:mm from ICU admission.
General descriptors (Age, Gender, Height, ICUType, Weight) come at 00:00 with -1 for unknown.
Units are those of PhysioNet 2019 except where noted in UNIT_CHECK (checked against the data).

The release has no pulse oximetry (SpO2), no antibiotics and no cultures, so it cannot carry
Sepsis-3 labels; scripts/evaluate_mortality_2012.py uses in-hospital death instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sepsislens.domain.variables import MODEL_FEATURES

from .base_adapter import ValidationReport, hourly_from_events, to_canonical

HOUR = "ICULOS"
# Non-invasive pressures are listed before invasive ones so that, at the same minute, the
# invasive reading is the one kept (hourly aggregate "last").
PARAMETERS = {
    "NISysABP": "SBP", "NIDiasABP": "DBP", "NIMAP": "MAP",
    "SysABP": "SBP", "DiasABP": "DBP", "MAP": "MAP",
    "HR": "HR", "Temp": "Temp", "RespRate": "Resp", "SaO2": "SaO2", "FiO2": "FiO2", "GCS": "GCS",
    "pH": "pH", "PaCO2": "PaCO2", "PaO2": "PaO2", "HCO3": "HCO3", "BUN": "BUN", "Creatinine": "Creatinine",
    "Glucose": "Glucose", "Platelets": "Platelets", "WBC": "WBC", "Lactate": "Lactate", "Mg": "Magnesium",
    "K": "Potassium", "HCT": "Hct", "ALP": "Alkalinephos", "AST": "AST", "Bilirubin": "Bilirubin_total",
    "TroponinI": "TroponinI",
}
ORDER = {name: i for i, name in enumerate(PARAMETERS)}
# ICUType: 1 coronary care, 2 cardiac surgery recovery, 3 medical ICU, 4 surgical ICU. PhysioNet 2019
# codes a medical ICU as Unit1 and a surgical ICU as Unit2 and leaves other units missing.
UNITS = {3: (1.0, 0.0), 4: (0.0, 1.0)}


def read_record(path: Path) -> tuple[str, pd.DataFrame]:
    """One record file -> (record id, canonical hourly frame incl. GCS), implausible values blanked."""
    raw = pd.read_csv(path, dtype={"Time": str, "Parameter": str})
    raw["Value"] = pd.to_numeric(raw["Value"], errors="coerce")
    static = raw[raw["Time"] == "00:00"].drop_duplicates("Parameter").set_index("Parameter")["Value"]
    record = str(int(static["RecordID"]))

    def known(name):
        value = static.get(name, np.nan)
        return np.nan if pd.isna(value) or value < 0 else float(value)

    hhmm = raw["Time"].str.split(":", expand=True).astype(int)
    minutes = hhmm[0] * 60 + hhmm[1]
    events = raw.assign(minutes=minutes, variable=raw["Parameter"].map(PARAMETERS))
    events = events[events["variable"].notna() & ~((events["Time"] == "00:00") & events["Parameter"].isin(["Weight"]))]
    events = events.assign(order=events["Parameter"].map(ORDER)).sort_values(["minutes", "order"], kind="mergesort")
    start = pd.Timestamp("2000-01-01")
    frame = hourly_from_events(pd.DataFrame({"time": start + pd.to_timedelta(events["minutes"], unit="min"),
                                             "variable": events["variable"], "value": events["Value"]}),
                               start=start, aggregate="last")
    unit1, unit2 = UNITS.get(int(known("ICUType")) if not np.isnan(known("ICUType")) else -1, (np.nan, np.nan))
    frame = frame.assign(Age=known("Age"), Gender=known("Gender"), Unit1=unit1, Unit2=unit2, HospAdmTime=np.nan)
    frame = frame[frame[HOUR] <= 48]
    gcs = frame["GCS"] if "GCS" in frame.columns else pd.Series(np.nan, index=frame.index)
    frame = frame.drop(columns=["GCS"], errors="ignore")
    frame = frame.assign(**{name: np.nan for name in MODEL_FEATURES if name not in frame.columns})
    canonical = to_canonical(frame, reject_implausible=True,
                             report=ValidationReport())
    canonical["GCS"] = gcs.where(gcs.between(3, 15)).to_numpy()
    return record, canonical


def read_outcomes(root: Path) -> pd.DataFrame:
    """RecordID -> SAPS-I, SOFA (first 24 h, as released), in-hospital death; -1 means unknown."""
    parts = [pd.read_csv(p) for p in sorted(root.glob("Outcomes-*.txt"))]
    out = pd.concat(parts, ignore_index=True).replace(-1, np.nan)
    out["RecordID"] = out["RecordID"].astype(int).astype(str)
    return out.set_index("RecordID")
