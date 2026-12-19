"""The current clinical picture: the latest still-valid measurement of each variable.

Causal by construction: only rows at or before `current_hour` are read, and a value
older than its validity window is treated as not available instead of being
silently carried forward for ever.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

from .variables import VALIDITY_HOURS, clean_number

HOUR_KEY = "ICULOS"


@dataclass(frozen=True)
class Reading:
    value: float
    hour: int            # hour the value was measured
    age_hours: int       # current hour minus measurement hour

    @property
    def is_current(self) -> bool:
        return self.age_hours == 0


def last_measured(rows: Iterable[Mapping], current_hour: int,
                  names: Optional[Iterable[str]] = None) -> dict[str, Reading]:
    """Most recent measurement of each variable at or before `current_hour`, any age."""
    wanted = None if names is None else set(names)
    latest: dict[str, Reading] = {}
    for row in rows:
        hour = clean_number(row.get(HOUR_KEY))
        if hour is None or hour > current_hour:
            continue
        hour = int(hour)
        for name, raw in row.items():
            if name == HOUR_KEY or (wanted is not None and name not in wanted):
                continue
            try:
                value = clean_number(raw)
            except ValueError:
                continue
            if value is None:
                continue
            previous = latest.get(name)
            if previous is None or hour >= previous.hour:
                latest[name] = Reading(value, hour, int(current_hour) - hour)
    return latest


def build_picture(rows: Iterable[Mapping], current_hour: int,
                  validity: Mapping[str, int] = VALIDITY_HOURS) -> dict[str, Reading]:
    """Latest measurement per variable that is still inside its validity window.

    Variables without a validity entry (demographics, admission context) never expire.
    """
    picture = {}
    for name, reading in last_measured(rows, current_hour).items():
        limit = validity.get(name)
        if limit is None or reading.age_hours <= limit:
            picture[name] = reading
    return picture


def values_of(picture: Mapping[str, Reading]) -> dict[str, float]:
    return {name: reading.value for name, reading in picture.items()}
