"""Worst oxygenation in the last 24 hours (a caution for large fluid boluses).

V3, red-team follow-up: the fluid-overload caution looked only at the latest SpO2/FiO2 pair,
so when SpO2 rose above 98 % (where the surrogate is undefined) or FiO2 aged out of its 8-hour
window, a patient with S/F 124 earlier the same day was offered a 2,100 mL bolus again.

For every hour in the look-back, each PaO2 or SpO2 of that hour is paired with the latest FiO2
still inside its validity window at that hour (causal: nothing after the hour is used). SpO2 is
used only up to 98 % (Pandharipande 2009). The lowest P/F and S/F are returned with their hour.
The 24-hour look-back is a project choice (the routine-lab validity window).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

from .thresholds import DEFAULT_THRESHOLDS
from .variables import VALIDITY_HOURS, clean_number

LOOKBACK_HOURS = 24


@dataclass(frozen=True)
class OxygenationLow:
    kind: str            # "PaO2/FiO2" or "SpO2/FiO2"
    ratio: float
    hour: int

    @property
    def text_th(self) -> str:
        label = "PaO₂/FiO₂" if self.kind == "PaO2/FiO2" else "SpO₂/FiO₂"
        return f"{label} {self.ratio:.0f} เมื่อ ICU ชม.ที่ {self.hour}"


def worst_oxygenation(rows: Iterable[Mapping], current_hour: int, lookback: int = LOOKBACK_HOURS,
                      sf_max_spo2: float = DEFAULT_THRESHOLDS.sf_max_spo2
                      ) -> tuple[Optional[OxygenationLow], Optional[OxygenationLow]]:
    """(lowest P/F, lowest S/F) measured in [current_hour - lookback, current_hour]."""
    fio2_window = VALIDITY_HOURS.get("FiO2", 8)
    parsed = []
    for row in rows:
        try:
            hour = clean_number(row.get("ICULOS"))
        except ValueError:
            continue
        if hour is None or hour > current_hour:
            continue
        values = {}
        for name in ("FiO2", "PaO2", "O2Sat"):
            try:
                values[name] = clean_number(row.get(name))
            except ValueError:
                values[name] = None
        parsed.append((int(hour), values))
    parsed.sort(key=lambda item: item[0])
    fio2: Optional[tuple[int, float]] = None
    worst_pf = worst_sf = None
    for hour, values in parsed:
        if values["FiO2"] is not None and 0.21 <= values["FiO2"] <= 1.0:
            fio2 = (hour, values["FiO2"])
        if hour < current_hour - lookback or fio2 is None or hour - fio2[0] > fio2_window:
            continue
        if values["PaO2"] is not None and values["PaO2"] > 0:
            ratio = values["PaO2"] / fio2[1]
            if worst_pf is None or ratio < worst_pf.ratio:
                worst_pf = OxygenationLow("PaO2/FiO2", ratio, hour)
        spo2 = values["O2Sat"]
        if spo2 is not None and 0 < spo2 <= sf_max_spo2:
            ratio = spo2 / fio2[1]
            if worst_sf is None or ratio < worst_sf.ratio:
                worst_sf = OxygenationLow("SpO2/FiO2", ratio, hour)
    return worst_pf, worst_sf
