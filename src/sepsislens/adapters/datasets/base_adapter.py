"""Canonical Clinical Data Contract and the dataset adapter port.

Every data source (PhysioNet PSV files, a Thai hospital export, MIMIC-IV) is turned
into the same canonical hourly frame before anything else touches it:

    one row per ICU hour, sorted, unique, positive integer `ICULOS`
    the 40 model features in the frozen order (missing = NaN, never 0)
    optional extended variables (GCS, PaO2, Bands, UrineOutput, Weight, Height)
    float64 everywhere, no infinities
    no outcome label (labels travel separately and never reach the engine or UI)

Swapping the dataset means writing a YAML file for an existing adapter, or one new
adapter class. Nothing downstream changes.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from sepsislens.domain.variables import (CATALOGUE, EXTENDED_FEATURES, MODEL_FEATURES,
                                         STATIC_FEATURES)

HOUR = "ICULOS"
LABEL = "SepsisLabel"
EXPORT_TIME = "export_time"          # optional real timestamp column kept for traceability


class DatasetError(ValueError):
    """The source data cannot be mapped to the canonical contract."""


@dataclass(frozen=True)
class PatientRef:
    patient_id: str
    site: str

    def __post_init__(self):
        if not self.patient_id or Path(self.patient_id).name != self.patient_id:
            raise DatasetError(f"Invalid patient ID: {self.patient_id!r}")


@dataclass
class ValidationReport:
    rows: int = 0
    rejected: dict = field(default_factory=dict)      # variable -> count of implausible values blanked
    warnings: list = field(default_factory=list)

    @property
    def total_rejected(self) -> int:
        return sum(self.rejected.values())


def canonical_columns(frame: pd.DataFrame) -> list[str]:
    return list(MODEL_FEATURES) + [c for c in EXTENDED_FEATURES if c in frame.columns]


def to_canonical(frame: pd.DataFrame, *, reject_implausible: bool = False,
                 report: Optional[ValidationReport] = None) -> pd.DataFrame:
    """Coerce a mapped frame to the canonical contract, or raise DatasetError.

    `reject_implausible=True` blanks physically impossible values (see
    `domain.variables` for the published bounds) and counts them in `report`.
    It is off for PhysioNet replay so the frozen model sees the data it was trained on.
    """
    if frame is None or frame.empty:
        raise DatasetError("Patient record is empty")
    missing = [c for c in MODEL_FEATURES if c not in frame.columns]
    if missing:
        raise DatasetError(f"Missing canonical columns: {missing}")
    out = frame[canonical_columns(frame)].copy()
    for column in out.columns:
        try:
            out[column] = pd.to_numeric(out[column], errors="raise").astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise DatasetError(f"Column {column} is not numeric: {exc}") from exc
    values = out.to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise DatasetError("Infinite values are not allowed")
    hours = out[HOUR]
    if hours.isna().any() or (hours < 1).any() or (hours % 1 != 0).any():
        raise DatasetError("ICULOS must be a positive integer on every row")
    if hours.duplicated().any():
        raise DatasetError("Duplicate ICULOS hours")
    out = out.sort_values(HOUR, kind="mergesort").reset_index(drop=True)
    if reject_implausible:
        report = report if report is not None else ValidationReport()
        for column in out.columns:
            variable = CATALOGUE[column]
            if column == HOUR or (variable.low is None and variable.high is None):
                continue
            series = out[column]
            bad = series.notna() & ~series.map(variable.is_plausible)
            if bad.any():
                report.rejected[column] = report.rejected.get(column, 0) + int(bad.sum())
                out.loc[bad, column] = np.nan
    if report is not None:
        report.rows += len(out)
    return out


def fill_static(frame: pd.DataFrame, static: Mapping[str, float]) -> pd.DataFrame:
    """Broadcast per-admission constants (age, sex, unit) to every row."""
    for name in STATIC_FEATURES:
        if name in static and static[name] is not None:
            frame[name] = float(static[name])
        elif name not in frame.columns:
            frame[name] = np.nan
    return frame


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_sha256(frame: pd.DataFrame) -> str:
    """Stable fingerprint of a canonical frame, for sources that are not one file per patient."""
    payload = frame.to_csv(index=False, float_format="%.17g", na_rep="NaN").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class DatasetAdapter(ABC):
    """Port: the only way the rest of the system reads patient data."""

    name: str = "dataset"

    @abstractmethod
    def sites(self) -> tuple[str, ...]:
        """Hospital / site codes this source contains."""

    @abstractmethod
    def list_patients(self, site: Optional[str] = None, limit: Optional[int] = None) -> list[PatientRef]:
        """Deterministically ordered patient references."""

    @abstractmethod
    def load_patient(self, ref: PatientRef) -> pd.DataFrame:
        """Canonical hourly frame for one admission. Never contains the outcome label."""

    def load_labels(self, ref: PatientRef) -> Optional[pd.Series]:
        """Hourly outcome label indexed like `load_patient`, for training and evaluation only."""
        return None

    def source_fingerprint(self, ref: PatientRef) -> str:
        """SHA-256 identifying the exact source content replayed for this patient."""
        return frame_sha256(self.load_patient(ref))

    def has_patient(self, ref: PatientRef) -> bool:
        try:
            self.load_patient(ref)
            return True
        except (DatasetError, FileNotFoundError):
            return False

    def describe(self) -> dict:
        return dict(adapter=self.name, sites=list(self.sites()))


def hourly_from_events(events: pd.DataFrame, *, start: pd.Timestamp, aggregate: str = "last") -> pd.DataFrame:
    """Bin timestamped events of ONE admission into canonical ICU hours.

    `events` has columns `time` (datetime), `variable` (canonical name), `value` (float).
    Hour 1 covers [start, start + 1h). Events before `start` are dropped: the monitor
    must not see pre-admission data it would not have had.
    """
    if aggregate not in ("last", "mean", "median", "min", "max"):
        raise DatasetError(f"Unknown aggregation: {aggregate}")
    events = events.dropna(subset=["time", "value"])
    events = events[events["time"] >= start]
    if events.empty:
        raise DatasetError("No events at or after the ICU admission time")
    hours = ((events["time"] - start) / pd.Timedelta(hours=1)).astype(float)
    events = events.assign(**{HOUR: np.floor(hours).astype(int) + 1}).sort_values("time", kind="mergesort")
    wide = events.pivot_table(index=HOUR, columns="variable", values="value", aggfunc=aggregate)
    wide = wide.reindex(range(1, int(wide.index.max()) + 1))      # hours with no event stay as empty rows
    wide.columns.name = None
    return wide.reset_index()


def require_columns(frame: pd.DataFrame, columns: Iterable[str], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise DatasetError(f"{what} is missing columns: {missing}")


def ordered_unique(items: Sequence) -> list:
    return list(dict.fromkeys(items))


class CachedAdapter(DatasetAdapter):
    """Keeps loaded patients and fingerprints in memory for a long-running process.

    The monitor opens a simulator on every screen refresh; without this each refresh
    would re-read and re-hash every replay source. A source is therefore verified once
    per process, not once per refresh.
    """

    def __init__(self, inner: DatasetAdapter):
        self.inner, self.name = inner, inner.name
        self._frames: dict = {}
        self._fingerprints: dict = {}

    def sites(self) -> tuple[str, ...]:
        return self.inner.sites()

    def list_patients(self, site: Optional[str] = None, limit: Optional[int] = None) -> list[PatientRef]:
        return self.inner.list_patients(site, limit)

    def load_patient(self, ref: PatientRef) -> pd.DataFrame:
        if ref not in self._frames:
            self._frames[ref] = self.inner.load_patient(ref)
        return self._frames[ref].copy()

    def load_labels(self, ref: PatientRef) -> Optional[pd.Series]:
        return self.inner.load_labels(ref)

    def source_fingerprint(self, ref: PatientRef) -> str:
        if ref not in self._fingerprints:
            self._fingerprints[ref] = self.inner.source_fingerprint(ref)
        return self._fingerprints[ref]

    def has_patient(self, ref: PatientRef) -> bool:
        return ref in self._frames or self.inner.has_patient(ref)

    def describe(self) -> dict:
        return self.inner.describe()
