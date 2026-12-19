"""Training table: every labelled patient-hour of a dataset in one parquet file.

Only training and evaluation read this table. The live engine reads patients
through the dataset adapter, which never returns labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from sepsislens.adapters.datasets.base_adapter import LABEL, DatasetAdapter
from sepsislens.domain.variables import MODEL_FEATURES

PATIENT, SITE = "patient_id", "site"
TABLE_COLUMNS = [PATIENT, SITE, *MODEL_FEATURES, LABEL]


def build_training_table(adapter: DatasetAdapter, limit: Optional[int] = None, progress=None) -> pd.DataFrame:
    frames = []
    refs = adapter.list_patients(limit=limit)
    for index, ref in enumerate(refs):
        labels = adapter.load_labels(ref)
        if labels is None:
            raise ValueError(f"{adapter.name} has no outcome label for {ref.patient_id}; it cannot be used for training")
        frame = adapter.load_patient(ref)
        if len(labels) != len(frame):
            raise ValueError(f"Label/feature length mismatch for {ref.patient_id}")
        frame = frame[list(MODEL_FEATURES)].copy()
        frame.insert(0, SITE, ref.site)
        frame.insert(0, PATIENT, ref.patient_id)
        frame[LABEL] = labels.to_numpy()
        frames.append(frame)
        if progress and (index + 1) % 2000 == 0:
            progress(f"loaded {index + 1}/{len(refs)} patients")
    return pd.concat(frames, ignore_index=True)[TABLE_COLUMNS]


def load_training_table(adapter: DatasetAdapter, cache: Path, progress=None) -> pd.DataFrame:
    """Read the cached table, building it from the adapter on first use."""
    cache = Path(cache)
    if cache.is_file():
        table = pd.read_parquet(cache)
    else:
        table = build_training_table(adapter, progress=progress)
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(cache, index=False)
    missing = [c for c in TABLE_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"Training table is missing columns: {missing}")
    if table[LABEL].isna().any() or not table[LABEL].isin((0.0, 1.0)).all():
        raise ValueError("Labels must be 0/1 on every row")
    return table[TABLE_COLUMNS]
