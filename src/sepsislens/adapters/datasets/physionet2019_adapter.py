"""PhysioNet/CinC Challenge 2019 adapter (one pipe-separated file per ICU stay).

Source: https://physionet.org/content/challenge-2019/1.0.0/ (doi:10.13026/v64v-d857).
Values are passed through untouched so the frozen model sees exactly the data it was
trained on. `SepsisLabel` is removed from the patient frame and is only reachable
through `load_labels`, which the engine and UI never call.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from .base_adapter import (HOUR, LABEL, DatasetAdapter, DatasetError, PatientRef, file_sha256,
                           to_canonical)

DEFAULT_SITES = {"A": "training_setA", "B": "training_setB"}


class PhysioNet2019Adapter(DatasetAdapter):
    name = "physionet2019"

    def __init__(self, root: Path, sites: Optional[Mapping[str, str]] = None):
        self.root = Path(root)
        self._sites = dict(sites or DEFAULT_SITES)
        if not self._sites:
            raise DatasetError("PhysioNet adapter needs at least one site folder")

    @classmethod
    def from_config(cls, config: Mapping, project_root: Path) -> "PhysioNet2019Adapter":
        root = Path(config.get("root", "."))
        return cls(root if root.is_absolute() else Path(project_root) / root, config.get("sites"))

    def sites(self) -> tuple[str, ...]:
        return tuple(self._sites)

    def path_of(self, ref: PatientRef) -> Path:
        if ref.site not in self._sites:
            raise DatasetError(f"Unknown site {ref.site!r}; known: {sorted(self._sites)}")
        return self.root / self._sites[ref.site] / f"{ref.patient_id}.psv"

    def list_patients(self, site: Optional[str] = None, limit: Optional[int] = None) -> list[PatientRef]:
        refs = []
        for code in ([site] if site else self.sites()):
            if code not in self._sites:
                raise DatasetError(f"Unknown site {code!r}")
            for path in sorted((self.root / self._sites[code]).glob("*.psv")):
                refs.append(PatientRef(path.stem, code))
                if limit is not None and len(refs) >= limit:
                    return refs
        return refs

    def _read(self, ref: PatientRef) -> pd.DataFrame:
        path = self.path_of(ref)
        if not path.is_file():
            raise FileNotFoundError(f"Patient file not found: {path}")
        return pd.read_csv(path, sep="|", dtype=np.float64)

    def load_patient(self, ref: PatientRef) -> pd.DataFrame:
        return to_canonical(self._read(ref).drop(columns=[LABEL], errors="ignore"))

    def load_labels(self, ref: PatientRef) -> Optional[pd.Series]:
        raw = self._read(ref)
        if LABEL not in raw.columns:
            return None
        return raw.sort_values(HOUR, kind="mergesort")[LABEL].reset_index(drop=True)

    def source_fingerprint(self, ref: PatientRef) -> str:
        return file_sha256(self.path_of(ref))

    def has_patient(self, ref: PatientRef) -> bool:
        try:
            return self.path_of(ref).is_file()
        except DatasetError:
            return False

    def describe(self) -> dict:
        return dict(adapter=self.name, root=str(self.root), sites=dict(self._sites))
