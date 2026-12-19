"""Model registry: `configs/model.yaml` decides which predictor the monitor uses."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

from .predictor_interface import BaseSepsisPredictor, PredictorError
from .xgb_predictor import EngineeredXGBPredictor, FrozenXGBPredictor

PREDICTOR_KINDS = {
    "xgb_raw40": FrozenXGBPredictor,
    "xgb_engineered": EngineeredXGBPredictor,
}


def register(kind: str, predictor_class) -> None:
    """Add a predictor implementation (LightGBM, CatBoost, LSTM ...) under a config `kind`."""
    if not issubclass(predictor_class, BaseSepsisPredictor):
        raise PredictorError("Predictor classes must implement BaseSepsisPredictor")
    PREDICTOR_KINDS[kind] = predictor_class


def load_predictor(model_config: Mapping, root: Path, model_id: Optional[str] = None) -> BaseSepsisPredictor:
    model_id = model_id or model_config.get("active_model")
    entry = (model_config.get("models") or {}).get(model_id)
    if entry is None:
        raise PredictorError(f"Model {model_id!r} is not defined in the model config")
    kind = entry.get("kind")
    if kind not in PREDICTOR_KINDS:
        raise PredictorError(f"Unknown predictor kind {kind!r}; registered: {sorted(PREDICTOR_KINDS)}")
    directory = Path(entry["artifact_dir"])
    directory = directory if directory.is_absolute() else Path(root) / directory
    profile = entry.get("threshold_profile")
    # A profile is another operating point of the same files. It runs under its own model id (the
    # config key), so scores and alerts stored under one threshold are never mixed with another.
    predictor = PREDICTOR_KINDS[kind](directory, profile, model_id if profile else None)
    base_id = predictor.manifest.model_id
    if predictor.model_id != model_id or not model_id.startswith(base_id):
        raise PredictorError(f"Artifact manifest is for {base_id!r}, config asked for {model_id!r}")
    predictor.label_th = entry.get("label_th", model_id)
    return predictor


def model_choices(model_config: Mapping) -> list[str]:
    return list((model_config.get("models") or {}).keys())


def load_active_predictor(app_config) -> BaseSepsisPredictor:
    return load_predictor(app_config.model, app_config.root)
