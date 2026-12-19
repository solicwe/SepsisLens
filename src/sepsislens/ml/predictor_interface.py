"""The model port. Anything that implements `BaseSepsisPredictor` can drive the monitor.

To plug in LightGBM, CatBoost or a sequence model: subclass, implement the three
abstract methods, register the class under a `kind` in `ml/registry.py`, and add an
entry to `configs/model.yaml`. The engine, database, CDSS and UI do not change.

Contract every implementation must honour:
  * `build_features(frame)` is causal: row t depends only on rows with hour <= t.
  * `predict_patient(history)` returns one row per input hour, in hour order.
  * scores are finite and within [0, 1]; a calibrated probability is reported in a
    separate column and only when a calibrator artifact is loaded.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd

from .calibration import Calibrator

HOUR = "ICULOS"


class PredictorError(ValueError):
    pass


class ExplanationError(RuntimeError):
    """Attribution is unavailable. Callers show 'unavailable'; they never invent values."""


class BaseSepsisPredictor(ABC):
    model_id: str
    threshold: float
    fingerprint: str
    feature_names: tuple
    raw_feature_names: tuple            # canonical columns the model needs in the patient history
    calibrator: Optional[Calibrator] = None

    @abstractmethod
    def build_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Causal model inputs from an already validated, hour-sorted frame.

        One row per history hour, columns == feature_names.
        """

    def prepare_features(self, history: pd.DataFrame) -> pd.DataFrame:
        """Validate a raw history, then build its model inputs."""
        return self.build_features(self.validate_history(history))

    @abstractmethod
    def raw_scores(self, features: pd.DataFrame) -> np.ndarray:
        """Model scores in [0, 1] for prepared features."""

    @abstractmethod
    def explain_latest(self, history: pd.DataFrame) -> dict:
        """Exact attribution for the latest hour, or raise ExplanationError."""

    @property
    def calibration_status(self) -> str:
        return "uncalibrated" if self.calibrator is None else self.calibrator.status

    def validate_history(self, history: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(history, pd.DataFrame) or history.empty:
            raise PredictorError("Patient history is empty")
        missing = [c for c in self.raw_feature_names if c not in history.columns]
        if missing:
            raise PredictorError(f"Missing features: {missing}")
        if "Patient_ID" in history and history["Patient_ID"].nunique(dropna=False) != 1:
            raise PredictorError("History must contain exactly one patient")
        frame = history.copy()
        frame[HOUR] = pd.to_numeric(frame[HOUR], errors="raise")
        hours = frame[HOUR]
        if (hours.isna().any() or not np.isfinite(hours).all() or (hours < 1).any()
                or (hours % 1 != 0).any() or hours.duplicated().any()):
            raise PredictorError("Invalid or duplicate ICULOS")
        frame = frame.sort_values(HOUR, kind="mergesort").reset_index(drop=True)
        columns = list(self.raw_feature_names)
        if not all(dtype == np.float64 for dtype in frame[columns].dtypes):
            for column in columns:
                frame[column] = pd.to_numeric(frame[column], errors="raise").astype(np.float64)
        if np.isinf(frame[list(self.raw_feature_names)].to_numpy(dtype=float)).any():
            raise PredictorError("Infinite feature values")
        return frame

    def predict_patient(self, history: pd.DataFrame) -> pd.DataFrame:
        frame = self.validate_history(history)
        features = self.build_features(frame)
        scores = np.asarray(self.raw_scores(features), dtype=np.float64)
        if scores.shape != (len(features),) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise PredictorError("Invalid model scores")
        result = pd.DataFrame({
            HOUR: frame[HOUR].astype(int).to_numpy(),
            "score": scores,
            "alert": (scores >= self.threshold).astype(int),
        })
        result["p_calibrated"] = self.calibrator.transform(scores) if self.calibrator is not None else np.nan
        return result

    def predict_latest(self, history: pd.DataFrame) -> dict:
        """Score only the latest hour (what the live engine needs each tick).

        Features are still built from the whole history, so the result equals the last
        row of `predict_patient`.
        """
        frame = self.validate_history(history)
        features = self.build_features(frame).iloc[[-1]]
        score = float(np.asarray(self.raw_scores(features), dtype=np.float64)[0])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise PredictorError("Invalid model score")
        probability = None if self.calibrator is None else float(self.calibrator.transform([score])[0])
        return dict(ICULOS=int(frame[HOUR].iloc[-1]), score=score, alert=int(score >= self.threshold),
                    p_calibrated=probability)

    def describe(self) -> dict:
        return dict(model_id=self.model_id, threshold=self.threshold, fingerprint=self.fingerprint,
                    n_features=len(self.feature_names), calibration_status=self.calibration_status)
