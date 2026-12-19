"""Patient-level stratified train / validation / test split.

All hours of one patient go to exactly one split, so no patient's physiology is seen
in training and again in evaluation. Stratification keeps the sepsis prevalence equal.

With the defaults (sorted patient IDs, seed 42, 60/20/20) this reproduces the
SepsisLens V1 split: validation 8,067 patients / 312,005 rows and test 8,068 patients
/ 309,558 rows, the counts recorded in the V1 threshold and Phase 4 reports. Reusing it
means the V1 model is never evaluated on patients it was trained on.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


@dataclass(frozen=True)
class Split:
    train: tuple
    validation: tuple
    test: tuple

    def of(self, name: str) -> tuple:
        return getattr(self, name)

    def assert_disjoint(self) -> None:
        a, b, c = set(self.train), set(self.validation), set(self.test)
        if a & b or a & c or b & c:
            raise AssertionError("Patient leakage: a patient appears in more than one split")

    def digest(self) -> dict:
        return {name: hashlib.sha256("\n".join(self.of(name)).encode()).hexdigest()
                for name in ("train", "validation", "test")}

    def sizes(self) -> dict:
        return {name: len(self.of(name)) for name in ("train", "validation", "test")}


def patient_level_split(patient_labels: pd.Series, seed: int = SEED) -> Split:
    """`patient_labels`: index = patient ID, value = 1 if the patient ever has a positive label."""
    if patient_labels.index.has_duplicates:
        raise ValueError("One row per patient is required")
    ordered = patient_labels.sort_index()
    ids, labels = ordered.index.to_numpy(), ordered.to_numpy().astype(int)
    train, rest, _, rest_labels = train_test_split(ids, labels, test_size=0.4, random_state=seed, stratify=labels)
    validation, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest_labels)
    split = Split(tuple(sorted(train)), tuple(sorted(validation)), tuple(sorted(test)))
    split.assert_disjoint()
    return split
