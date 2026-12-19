"""XGBoost predictors behind the `BaseSepsisPredictor` port.

FrozenXGBPredictor      the V1 model: 40 raw PhysioNet features, patient forward-fill
                        then train-median fill. Scores are bit-identical to V1.
EngineeredXGBPredictor  the v2 model trained by `sepsislens.ml.training`: the same 40
                        inputs expanded by `ml.features.build_features`.

Both verify their artifact folder against `manifest.json` before loading anything.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sepsislens.domain.variables import MODEL_FEATURES
from sepsislens.infrastructure import artifacts

from . import features as feature_builder
from .calibration import Calibrator
from .predictor_interface import BaseSepsisPredictor, ExplanationError, PredictorError

ATTRIBUTION_NOTICE = (
    "TreeSHAP อธิบายว่าโมเดลให้น้ำหนักกับตัวแปรใดในหน่วย log-odds "
    "ไม่ใช่การพิสูจน์สาเหตุทางคลินิก"
)


class _XGBBase(BaseSepsisPredictor):
    MODEL_FILE = "xgb_model.json"
    raw_feature_names = tuple(MODEL_FEATURES)

    def __init__(self, artifact_dir: Path, threshold_profile: Optional[str] = None, model_id: Optional[str] = None):
        self.artifact_dir = Path(artifact_dir)
        self.manifest = artifacts.verify(self.artifact_dir)
        self.model_id = model_id or self.manifest.model_id
        self.threshold = float(self.manifest.threshold)
        self.threshold_profile = threshold_profile
        profiles = dict(self.manifest.extra.get("threshold_profiles", {}))
        if threshold_profile is not None:
            if threshold_profile not in profiles:
                raise PredictorError(f"Threshold profile {threshold_profile!r} is not in the manifest "
                                     f"(available: {sorted(profiles)})")
            self.profile_info = dict(profiles[threshold_profile])
            self.threshold = float(self.profile_info["threshold"])
            if not 0.0 <= self.threshold <= 1.0:
                raise PredictorError("Profile threshold must be within [0, 1]")
        else:
            self.profile_info = next((dict(p) for p in profiles.values()
                                      if abs(float(p["threshold"]) - self.threshold) < 1e-12), {})
        self.booster = xgb.Booster()
        self.booster.load_model(str(self.artifact_dir / self.MODEL_FILE))
        self.calibrator: Optional[Calibrator] = (
            Calibrator.load(self.artifact_dir / self.manifest.calibrator) if self.manifest.calibrator else None)

    def _check_booster(self) -> None:
        if self.booster.num_features() != len(self.feature_names):
            raise PredictorError("Model feature count mismatch")
        if self.booster.feature_names is not None and list(self.booster.feature_names) != list(self.feature_names):
            raise PredictorError("Model feature order mismatch")

    def _matrix(self, features: pd.DataFrame) -> xgb.DMatrix:
        if list(features.columns) != list(self.feature_names):
            raise PredictorError("Feature order does not match the model")
        return xgb.DMatrix(features.to_numpy(dtype=np.float64), feature_names=list(self.feature_names))

    def raw_scores(self, features: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster.predict(self._matrix(features)), dtype=np.float64)

    def observed_mask(self, history: pd.DataFrame) -> dict:
        """For the latest hour: was each raw feature ever measured, and how long ago?"""
        frame = self.validate_history(history)
        current = int(frame["ICULOS"].iloc[-1])
        mask = {}
        for name in self.raw_feature_names:
            seen = frame.loc[frame[name].notna(), "ICULOS"]
            mask[name] = None if seen.empty else current - int(seen.iloc[-1])
        return mask

    def explain_latest(self, history: pd.DataFrame) -> dict:
        """Exact TreeSHAP for the latest hour. Raises ExplanationError rather than approximating."""
        try:
            frame = self.validate_history(history)
            features = self.build_features(frame).iloc[[-1]]
            matrix = self._matrix(features)
            values = np.asarray(self.booster.predict(matrix, pred_contribs=True, approx_contribs=False))
            margin = float(self.booster.predict(matrix, output_margin=True)[0])
            score = float(self.booster.predict(matrix)[0])
            if values.shape != (1, len(self.feature_names) + 1) or not np.isfinite(values).all():
                raise ExplanationError("Invalid TreeSHAP attribution shape")
            if not np.isclose(values.sum(dtype=np.float64), margin, atol=1e-4, rtol=1e-5):
                raise ExplanationError("TreeSHAP attribution does not reconstruct the model margin")
            mask = self.observed_mask(frame)
            return dict(
                method="XGBoost native exact TreeSHAP", model_id=self.model_id,
                model_fingerprint=self.fingerprint, iculos=int(frame["ICULOS"].iloc[-1]),
                score_raw=score, calibration_status=self.calibration_status, output_units="raw log-odds",
                base_value=float(values[0, -1]), model_margin=margin,
                attributions=[dict(feature=name, value=float(features[name].iloc[0]),
                                   contribution=float(values[0, i]))
                              for i, name in enumerate(self.feature_names)],
                hours_since_measured=mask, notice=ATTRIBUTION_NOTICE)
        except ExplanationError:
            raise
        except Exception as exc:
            raise ExplanationError(f"TreeSHAP unavailable: {exc}") from exc


class FrozenXGBPredictor(_XGBBase):
    IMPUTER_FILE = "sepsis_imputer.joblib"
    feature_names = tuple(MODEL_FEATURES)

    def __init__(self, artifact_dir: Path, threshold_profile: Optional[str] = None, model_id: Optional[str] = None):
        super().__init__(artifact_dir, threshold_profile, model_id)
        imputer = joblib.load(self.artifact_dir / self.IMPUTER_FILE)
        if imputer.get("method") != "patient_ffill_then_train_median":
            raise PredictorError("Imputer method mismatch")
        if list(imputer["feature_columns"]) != list(self.feature_names):
            raise PredictorError("Feature order mismatch")
        self.medians = pd.Series(imputer["medians"], index=list(self.feature_names), dtype=float)
        if not np.isfinite(self.medians.to_numpy()).all():
            raise PredictorError("Invalid imputer medians")
        self._check_booster()
        self.fingerprint = artifacts.fingerprint(self.artifact_dir, [self.MODEL_FILE, self.IMPUTER_FILE])

    def build_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        # One patient only: forward-fill what was observed, then the train-only median.
        features = frame[list(self.feature_names)].ffill().fillna(self.medians)
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise PredictorError("Missing values after preprocessing")
        return features


class EngineeredXGBPredictor(_XGBBase):
    SPEC_FILE = "feature_spec.json"

    def __init__(self, artifact_dir: Path, threshold_profile: Optional[str] = None, model_id: Optional[str] = None):
        super().__init__(artifact_dir, threshold_profile, model_id)
        spec = json.loads((self.artifact_dir / self.SPEC_FILE).read_text(encoding="utf-8"))
        if spec.get("feature_version") != feature_builder.FEATURE_VERSION:
            raise PredictorError("Model was trained with a different feature version")
        self.feature_names = tuple(spec["feature_names"])
        built = feature_builder.feature_names()
        # A model may be trained on a declared subset of the engineered features (e.g. without
        # admission context); every name it uses must still be produced, in the builder's order.
        if spec.get("excluded_features"):
            expected = [name for name in built if name not in set(spec["excluded_features"])]
        else:
            expected = built
        if list(self.feature_names) != expected:
            raise PredictorError("Feature builder no longer matches the trained feature list")
        self._check_booster()
        self.fingerprint = artifacts.fingerprint(self.artifact_dir, [self.MODEL_FILE, self.SPEC_FILE])

    def build_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        return feature_builder.build_features(frame[list(MODEL_FEATURES)])[list(self.feature_names)]
