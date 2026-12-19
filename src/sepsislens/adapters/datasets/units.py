"""Unit conversion into the canonical units of `domain.variables`.

Thai hospital laboratories commonly report SI units (creatinine in µmol/L, glucose in
mmol/L) or raw cell counts (WBC in cells/µL), while the canonical contract uses the
PhysioNet 2019 units. A unit the table does not know is an error, never a guess.

Factors are standard molar-mass conversions:
  creatinine 113.12 g/mol, urea nitrogen 28.01 g/mol per urea, bilirubin 584.66 g/mol,
  glucose 180.16 g/mol, lactate 90.08 g/mol, calcium 40.08, magnesium 24.305,
  phosphorus 30.97 g/mol.
"""
from __future__ import annotations

import re
from typing import Callable, Mapping

import pandas as pd

from .base_adapter import DatasetError


def _norm(unit: str) -> str:
    """Normalise a unit label. UCUM forms used by FHIR are accepted: annotations in braces are
    dropped ("{beats}/min" -> "/min"), square brackets removed ("mm[Hg]" -> "mmhg"), "Cel" is Celsius,
    "10*3/uL" is thousands per microlitre and "1" is a dimensionless fraction."""
    text = re.sub(r"\{[^}]*\}", "", (unit or "").strip()).lower().replace("[", "").replace("]", "")
    for old, new in (("μ", "u"), ("µ", "u"), ("^", ""), ("**", ""), ("*", ""), (" ", ""), ("×", "x"),
                     ("³", "3"), ("⁹", "9"), ("⁶", "6"), ("₂", "2"), ("°", "")):
        text = text.replace(old, new)
    return text


IDENTITY = lambda x: x      # noqa: E731


def _scale(factor: float) -> Callable:
    return lambda x: x * factor


COUNT_UNITS = {
    "x103/ul": IDENTITY, "103/ul": IDENTITY, "k/ul": IDENTITY, "x109/l": IDENTITY, "109/l": IDENTITY,
    "10e3/ul": IDENTITY, "10e9/l": IDENTITY, "thousand/ul": IDENTITY,
    "/ul": _scale(1e-3), "cells/ul": _scale(1e-3), "/mm3": _scale(1e-3), "cells/mm3": _scale(1e-3),
    "/cumm": _scale(1e-3), "cells/cumm": _scale(1e-3),
}
PRESSURE = {"mmhg": IDENTITY, "kpa": _scale(7.50062)}
PERCENT = {"%": IDENTITY, "percent": IDENTITY, "fraction": _scale(100.0), "ratio": _scale(100.0)}
PER_MIN = {"/min": IDENTITY, "bpm": IDENTITY, "permin": IDENTITY, "beats/min": IDENTITY,
           "breaths/min": IDENTITY, "1/min": IDENTITY, "": IDENTITY}
MMOL = {"mmol/l": IDENTITY, "meq/l": IDENTITY}

CONVERSIONS: Mapping[str, Mapping[str, Callable]] = {
    "HR": PER_MIN, "Resp": PER_MIN,
    "O2Sat": PERCENT, "SaO2": PERCENT, "Hct": {**PERCENT, "l/l": _scale(100.0)}, "Bands": PERCENT,
    "Temp": {"c": IDENTITY, "cel": IDENTITY, "celsius": IDENTITY, "degc": IDENTITY,
             "f": lambda x: (x - 32.0) * 5.0 / 9.0, "fahrenheit": lambda x: (x - 32.0) * 5.0 / 9.0,
             "degf": lambda x: (x - 32.0) * 5.0 / 9.0},
    "SBP": PRESSURE, "MAP": PRESSURE, "DBP": PRESSURE, "EtCO2": PRESSURE, "PaCO2": PRESSURE, "PaO2": PRESSURE,
    "FiO2": {"fraction": IDENTITY, "ratio": IDENTITY, "": IDENTITY, "1": IDENTITY, "%": _scale(0.01),
             "percent": _scale(0.01)},
    "pH": {"": IDENTITY, "ph": IDENTITY},
    "BaseExcess": MMOL, "HCO3": MMOL, "Chloride": MMOL, "Potassium": MMOL,
    "Lactate": {**MMOL, "mg/dl": _scale(1 / 9.008)},
    "Creatinine": {"mg/dl": IDENTITY, "umol/l": _scale(1 / 88.4)},
    "BUN": {"mg/dl": IDENTITY, "mmol/l": _scale(2.801)},
    "Bilirubin_total": {"mg/dl": IDENTITY, "umol/l": _scale(1 / 17.1)},
    "Bilirubin_direct": {"mg/dl": IDENTITY, "umol/l": _scale(1 / 17.1)},
    "Glucose": {"mg/dl": IDENTITY, "mmol/l": _scale(18.016)},
    "Calcium": {"mg/dl": IDENTITY, "mmol/l": _scale(4.008)},
    "Magnesium": {"mg/dl": IDENTITY, "mmol/dl": IDENTITY, "mmol/l": _scale(2.4305)},
    "Phosphate": {"mg/dl": IDENTITY, "mmol/l": _scale(3.097)},
    "AST": {"iu/l": IDENTITY, "u/l": IDENTITY}, "Alkalinephos": {"iu/l": IDENTITY, "u/l": IDENTITY},
    "TroponinI": {"ng/ml": IDENTITY, "ug/l": IDENTITY, "ng/l": _scale(1e-3), "pg/ml": _scale(1e-3)},
    "Hgb": {"g/dl": IDENTITY, "g/l": _scale(0.1)},
    "PTT": {"s": IDENTITY, "sec": IDENTITY, "seconds": IDENTITY},
    "Fibrinogen": {"mg/dl": IDENTITY, "g/l": _scale(100.0)},
    "WBC": COUNT_UNITS, "Platelets": COUNT_UNITS,
    "GCS": {"": IDENTITY, "score": IDENTITY},
    "UrineOutput": {"ml/kg/h": IDENTITY, "ml/kg/hr": IDENTITY},
    "Weight": {"kg": IDENTITY, "lb": _scale(0.45359237), "lbs": _scale(0.45359237)},
    "Height": {"cm": IDENTITY, "m": _scale(100.0), "in": _scale(2.54)},
    "Age": {"": IDENTITY, "y": IDENTITY, "years": IDENTITY, "ปี": IDENTITY},
}


def convert(variable: str, values, unit: str):
    """Convert a scalar or Series of `variable` from `unit` into the canonical unit."""
    table = CONVERSIONS.get(variable)
    if table is None:
        if _norm(unit) == "":
            return values
        raise DatasetError(f"No unit conversions are defined for {variable}; leave its unit empty")
    function = table.get(_norm(unit))
    if function is None:
        raise DatasetError(
            f"Unknown unit {unit!r} for {variable}. Known units: {sorted(k or '(none)' for k in table)}")
    if isinstance(values, pd.Series):
        return function(pd.to_numeric(values, errors="coerce"))
    return function(float(values))


def known_units(variable: str) -> list[str]:
    return sorted(CONVERSIONS.get(variable, {}))
