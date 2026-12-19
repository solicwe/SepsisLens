"""Causal, pathophysiology-aligned feature engineering for the v2 model.

One function builds features for training (many patients, grouped) and for live
inference (one patient), so the two can never drift apart.

Causality: every operation is a within-patient forward fill, a backward-looking
shift or a backward-looking rolling window. Row t never depends on a row after t.
`tests/ml/test_features.py` proves this by truncating histories.

Deliberately NOT included: "hours since last lab" and "number of labs ordered".
They are strong predictors on PhysioNet 2019 because they encode how suspicious the
treating team already was, but ordering habits differ between hospitals, so a model
leaning on them would not transfer to Thai hospital data. The model is kept on
physiology.

Missing values are left as NaN for XGBoost's native missing-value handling. No
imputer is fitted, so there is no imputation statistic that could leak across splits.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from sepsislens.domain import sofa as sofa_rules
from sepsislens.domain.thresholds import DEFAULT_THRESHOLDS as T
from sepsislens.domain.variables import MODEL_FEATURES, STATIC_FEATURES

HOUR = "ICULOS"
CLINICAL = [f for f in MODEL_FEATURES if f not in STATIC_FEATURES and f != HOUR]
TREND_VITALS = ["HR", "MAP", "SBP", "Resp", "Temp", "O2Sat"]
DELTA_HOURS = (1, 3, 6)
ROLLING_HOURS = 6
DELTA_LABS = ["Lactate", "Creatinine", "WBC", "Platelets", "Bilirubin_total", "BUN"]
FEATURE_VERSION = "clinical_v2"


def _count_true(*conditions: pd.Series) -> pd.Series:
    """Number of criteria known to be met (NaN comparisons are False, so missing adds nothing)."""
    total = conditions[0].astype(float)
    for condition in conditions[1:]:
        total = total + condition.astype(float)
    return total


def _steps(values: pd.Series, cuts, descending: bool) -> pd.Series:
    score = pd.Series(0.0, index=values.index)
    for cut in cuts:
        score = score + ((values < cut) if descending else (values >= cut)).astype(float)
    return score.where(values.notna())


def build_features(frame: pd.DataFrame, group: Optional[pd.Series] = None) -> pd.DataFrame:
    """Engineered features, row-aligned with `frame`.

    `frame` holds the 40 canonical model columns, sorted by hour within each patient.
    `group` identifies the patient of each row; omit it for a single patient.
    """
    single = group is None

    def ffill(data):
        return data.ffill() if single else data.groupby(group, sort=False).ffill()

    def shift(data, hours):
        return data.shift(hours) if single else data.groupby(group, sort=False).shift(hours)

    def rolling(data, statistic):
        if single:
            return getattr(data.rolling(ROLLING_HOURS, min_periods=1), statistic)()
        window = data.groupby(group, sort=False).rolling(ROLLING_HOURS, min_periods=1)
        return getattr(window, statistic)().reset_index(level=0, drop=True).reindex(data.index)

    raw = frame[CLINICAL]
    held = ffill(raw)                                           # sample-and-hold within the patient
    out = pd.concat([held, frame[list(STATIC_FEATURES) + [HOUR]]], axis=1)

    # ---- haemodynamics and oxygenation
    out["ShockIndex"] = held["HR"] / held["SBP"].where(held["SBP"] > 0)
    out["PulsePressure"] = held["SBP"] - held["DBP"]
    fio2 = held["FiO2"].where((held["FiO2"] >= 0.21) & (held["FiO2"] <= 1.0))
    out["SF_ratio"] = held["O2Sat"] / fio2
    out["BUN_Creatinine"] = held["BUN"] / held["Creatinine"].where(held["Creatinine"] > 0)

    # ---- bedside screens as the model sees them (lower bounds over available data)
    out["SIRS_count"] = _count_true(
        (held["Temp"] > T.sirs_temp_high) | (held["Temp"] < T.sirs_temp_low),
        held["HR"] > T.sirs_hr,
        (held["Resp"] > T.sirs_rr) | (held["PaCO2"] < T.sirs_paco2),
        (held["WBC"] > T.sirs_wbc_high) | (held["WBC"] < T.sirs_wbc_low))
    out["qSOFA_partial"] = _count_true(held["Resp"] >= T.qsofa_rr, held["SBP"] <= T.qsofa_sbp)
    out["Hypotension"] = ((held["MAP"] < T.hypotension_map) | (held["SBP"] < T.hypotension_sbp)).astype(float)

    # ---- partial SOFA organs (NaN when the organ cannot be scored)
    sofa = pd.DataFrame({
        "SOFA_coagulation": _steps(held["Platelets"], sofa_rules.PLATELET_CUTS, descending=True),
        "SOFA_liver": _steps(held["Bilirubin_total"], sofa_rules.BILIRUBIN_CUTS, descending=False),
        "SOFA_renal": _steps(held["Creatinine"], sofa_rules.CREATININE_CUTS, descending=False),
        "SOFA_cardiovascular": (held["MAP"] < sofa_rules.SOFA_MAP).astype(float).where(held["MAP"].notna()),
        "SOFA_respiratory": _steps(out["SF_ratio"].where(held["O2Sat"] <= T.sf_max_spo2),
                                   sofa_rules.SF_CUTS, descending=True).clip(upper=2),
    })
    out = pd.concat([out, sofa], axis=1)
    out["SOFA_partial"] = sofa.sum(axis=1, min_count=1)

    # ---- deterioration trends on vital signs (computed per block, emitted in a fixed order)
    vitals = held[TREND_VITALS]
    deltas = {hours: vitals - shift(vitals, hours) for hours in DELTA_HOURS}
    stats = {name: rolling(vitals, name) for name in ("mean", "min", "max", "std")}
    extra = {}
    for name in TREND_VITALS:
        for hours in DELTA_HOURS:
            extra[f"{name}_delta{hours}h"] = deltas[hours][name]
        for statistic in ("mean", "min", "max", "std"):
            extra[f"{name}_{statistic}{ROLLING_HOURS}h"] = stats[statistic][name]

    # ---- change between the two most recent measurements of key labs
    labs = raw[DELTA_LABS]
    change = ffill((labs - shift(held[DELTA_LABS], 1)).where(labs.notna()))
    for name in DELTA_LABS:
        extra[f"{name}_change"] = change[name]
    out = pd.concat([out, pd.DataFrame(extra, index=frame.index)], axis=1)
    return out.astype(np.float64)


def feature_names() -> list[str]:
    """Stable feature order, derived by running the builder on an empty-valued frame."""
    probe = pd.DataFrame({name: [np.nan, np.nan] for name in MODEL_FEATURES})
    probe[HOUR] = [1.0, 2.0]
    return list(build_features(probe).columns)
