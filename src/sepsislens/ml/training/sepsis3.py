"""Sepsis-3 onset labels built the PhysioNet 2019 way, for any ICU dataset (evaluation only).

Reyna MA, et al. Crit Care Med 2020 (PhysioNet/CinC Challenge 2019), following Seymour 2016 and
Singer 2016:

  suspicion of infection  t_suspicion = the earlier of an antibiotic and a body-fluid culture, when
                          the antibiotic came first and a culture followed within 24 h, or the culture
                          came first and an antibiotic followed within 72 h
  organ dysfunction       t_SOFA = first hour within [t_suspicion - 24 h, t_suspicion + 12 h] where SOFA
                          is at least 2 points above its lowest value of the preceding 24 h
  onset                   t_sepsis = min(t_suspicion, t_SOFA)
  label                   1 for every ICU hour >= t_sepsis - 6, otherwise 0 (as in PhysioNet 2019)

SOFA here is the 24-hour-worst score per organ (Vincent 1996) from what each dataset records:
PaO2/FiO2 (3-4 only with mechanical ventilation), platelets, bilirubin, MAP and vasopressor doses,
GCS, creatinine and 24-hour urine. A missing organ scores 0, as in the MIT-LCP mimic-code SOFA; FiO2
without a chart value is taken as room air (0.21) when the patient is not ventilated. These are the
usual open-source conventions and they differ from the challenge organisers' exact pipeline, so labels
on other datasets are close to, not identical with, the PhysioNet labels.

Hours are ICU hours (ICULOS, 1 = first hour after ICU admission); events before admission have
hour <= 0 and still count for suspicion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

ABX_THEN_CULTURE_H, CULTURE_THEN_ABX_H = 24.0, 72.0
WINDOW_BEFORE_H, WINDOW_AFTER_H = 24.0, 12.0
LABEL_SHIFT_H = 6
FIO2_VALID_H = 8
URINE_MIN_RECORDED_H = 12          # project choice: hours with a recorded output needed for a 24-hour volume


@dataclass
class LabelInputs:
    """Hourly physiology (index = ICULOS 1..n) plus timed events, for one ICU stay."""
    hourly: pd.DataFrame                              # ICULOS, PaO2, FiO2, Platelets, Bilirubin_total, MAP, GCS, Creatinine
    ventilated: pd.Series                             # bool per ICULOS
    vasopressors: pd.DataFrame                        # per ICULOS, columns norepinephrine/epinephrine/dopamine/dobutamine:
                                                      # max dose µg/kg/min that hour, NaN = not given, -1 = given, dose unknown
    urine_ml: pd.Series                               # mL recorded in each ICU hour (NaN = nothing recorded)
    antibiotic_hours: list = field(default_factory=list)
    culture_hours: list = field(default_factory=list)


def _band(values, cuts, descending: bool) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    known = ~np.isnan(values)
    if descending:
        out[known] = sum((values[known] < c).astype(int) for c in cuts)
    else:
        out[known] = sum((values[known] >= c).astype(int) for c in cuts)
    return out


def sofa_hourly(inputs: LabelInputs) -> pd.DataFrame:
    """Per-hour organ scores, then the worst of the trailing 24 hours, and their total."""
    h = inputs.hourly.reset_index(drop=True)
    vent = inputs.ventilated.reindex(h["ICULOS"]).fillna(False).to_numpy(dtype=bool)
    fio2 = h["FiO2"].ffill(limit=FIO2_VALID_H).to_numpy(dtype=float)
    fio2 = np.where(np.isnan(fio2) & ~vent, 0.21, fio2)
    pf = h["PaO2"].to_numpy(dtype=float) / fio2
    resp = _band(pf, (400, 300, 200, 100), descending=True)
    resp = np.where((resp >= 3) & ~vent, 2, resp)
    coag = _band(h["Platelets"], (150, 100, 50, 20), descending=True)
    liver = _band(h["Bilirubin_total"], (1.2, 2.0, 6.0, 12.0), descending=False)
    cns = np.full(len(h), np.nan)
    gcs = h["GCS"].to_numpy(dtype=float)
    known = ~np.isnan(gcs)
    cns[known] = np.select([gcs[known] >= 15, gcs[known] >= 13, gcs[known] >= 10, gcs[known] >= 6], [0, 1, 2, 3], 4)
    renal = _band(h["Creatinine"], (1.2, 2.0, 3.5, 5.0), descending=False)
    urine = pd.Series(inputs.urine_ml.reindex(h["ICULOS"]).to_numpy(dtype=float))
    recorded_hours = urine.notna().rolling(24, min_periods=1).sum().to_numpy()
    urine_sum = urine.fillna(0).rolling(24, min_periods=1).sum().to_numpy()
    # A 24-hour volume only when 24 ICU hours have passed and at least 12 of them have a recorded
    # output; sparse charting would otherwise look like oliguria.
    usable = (h["ICULOS"].to_numpy() >= 24) & (recorded_hours >= URINE_MIN_RECORDED_H)
    urine_24 = np.where(usable, urine_sum, np.nan)
    renal_uo = np.where(np.isnan(urine_24), np.nan, np.where(urine_24 < 200, 4, np.where(urine_24 < 500, 3, 0)))
    renal = np.fmax(renal, renal_uo)
    cardio = np.where(h["MAP"].to_numpy(dtype=float) < 70, 1.0, np.where(h["MAP"].isna(), np.nan, 0.0))
    v = inputs.vasopressors.reindex(h["ICULOS"])
    for name in ("norepinephrine", "epinephrine", "dopamine", "dobutamine"):
        if name not in v:
            v[name] = np.nan
    ne, ep, dop, dob = (v[n].to_numpy(dtype=float) for n in ("norepinephrine", "epinephrine", "dopamine", "dobutamine"))
    catechol = np.fmax(ne, ep)                           # -1 = given, dose unknown -> at least 3
    score = np.full(len(h), np.nan)
    score = np.where(~np.isnan(dob) | ((dop >= 0) & (dop <= 5)) | (dop == -1), 2, score)
    score = np.where((dop > 5) | (catechol == -1) | ((catechol >= 0) & (catechol <= 0.1)), 3, score)
    score = np.where((dop > 15) | (catechol > 0.1), 4, score)
    cardio = np.fmax(cardio, score)
    organs = pd.DataFrame(dict(respiration=resp, coagulation=coag, liver=liver, cardiovascular=cardio, cns=cns,
                               renal=renal), index=h["ICULOS"].to_numpy())
    worst = organs.rolling(24, min_periods=1).max()
    worst["total"] = worst.fillna(0).sum(axis=1)
    return worst


def suspicion_times(antibiotic_hours, culture_hours) -> list[float]:
    """Seymour 2016 / PhysioNet 2019 pairing; returns each t_suspicion (sorted, unique)."""
    abx = sorted(float(a) for a in antibiotic_hours)
    cul = sorted(float(c) for c in culture_hours)
    times = set()
    for a in abx:
        after = [c for c in cul if a <= c <= a + ABX_THEN_CULTURE_H]
        before = [c for c in cul if a - CULTURE_THEN_ABX_H <= c < a]
        if before:
            times.add(min(before))
        elif after:
            times.add(a)
    return sorted(times)


def onset(sofa: pd.DataFrame, suspicions: list[float]) -> Optional[float]:
    """t_sepsis, or None. `sofa` is indexed by ICU hour with a `total` column."""
    hours = sofa.index.to_numpy(dtype=float)
    total = sofa["total"].to_numpy(dtype=float)
    baseline = pd.Series(total).rolling(25, min_periods=1).min().to_numpy()      # lowest of the preceding 24 h
    rise = total - baseline
    for t in suspicions:
        window = (hours >= t - WINDOW_BEFORE_H) & (hours <= t + WINDOW_AFTER_H) & (rise >= 2)
        if window.any():
            return float(min(t, hours[window][0]))
    return None


def labels(icu_hours, t_sepsis: Optional[float]) -> np.ndarray:
    icu_hours = np.asarray(icu_hours, dtype=float)
    if t_sepsis is None:
        return np.zeros(len(icu_hours))
    return (icu_hours >= np.ceil(t_sepsis) - LABEL_SHIFT_H).astype(float)


def label_stay(inputs: LabelInputs) -> tuple[np.ndarray, Optional[float]]:
    sofa = sofa_hourly(inputs)
    t = onset(sofa, suspicion_times(inputs.antibiotic_hours, inputs.culture_hours))
    return labels(inputs.hourly["ICULOS"], t), t
