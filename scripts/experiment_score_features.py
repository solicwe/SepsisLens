"""Experiment: does adding bedside-score features (NEWS2 parts, qSOFA, SIRS with validity windows)
to the v2 recipe help? Trained on TRAIN, compared on VALIDATION only (the test split is not read).

    python scripts/experiment_score_features.py    # writes artifacts/experiments/score_features.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import score_baselines as sb  # noqa: E402
from sepsislens.domain.variables import MODEL_FEATURES  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_dataset_adapter  # noqa: E402
from sepsislens.ml import features as feature_builder  # noqa: E402
from sepsislens.ml.training import dataset as ds  # noqa: E402
from sepsislens.ml.training.split import patient_level_split  # noqa: E402
from sepsislens.ml.training.train import V2_EARLY_STOPPING, V2_MAX_ROUNDS, V2_PARAMS  # noqa: E402

PID, LABEL, HOUR = ds.PATIENT, "SepsisLabel", "ICULOS"


def main() -> int:
    started = time.time()
    config = load_app_config()
    table = ds.load_training_table(load_dataset_adapter(config.dataset, config.root),
                                   config.root / "data_cache" / "physionet2019.parquet")
    table = table.sort_values([PID, HOUR], kind="mergesort").reset_index(drop=True)
    split = patient_level_split(table.groupby(PID)[LABEL].max().astype(int))
    train, valid = table[PID].isin(split.train).to_numpy(), table[PID].isin(split.validation).to_numpy()
    feats = feature_builder.build_features(table[list(MODEL_FEATURES)], table[PID])
    v = sb.held(table, ["HR", "O2Sat", "Temp", "SBP", "Resp", "FiO2", "WBC", "PaCO2"])
    parts = sb.news2(v)
    extra = pd.DataFrame({f"NEWS2_{c}": parts[c] for c in parts.columns})
    extra["NEWS2_total"] = parts.fillna(0).sum(axis=1)
    extra["NEWS2_max6h"] = extra["NEWS2_total"].groupby(table[PID]).rolling(6, min_periods=1).max().reset_index(level=0, drop=True)
    extra["NEWS2_delta6h"] = extra["NEWS2_total"] - extra["NEWS2_total"].groupby(table[PID]).shift(6)
    extra["qSOFA_rr_sbp"] = (v.Resp >= 22).astype(float) + (v.SBP <= 100).astype(float)
    y = table[LABEL].to_numpy()
    results = {}
    for name, frame in (("v2 recipe", feats), ("v2 + bedside scores", pd.concat([feats, extra], axis=1))):
        names = list(frame.columns)
        booster = xgb.train(V2_PARAMS, xgb.DMatrix(frame[train], label=y[train], feature_names=names), V2_MAX_ROUNDS,
                            evals=[(xgb.DMatrix(frame[valid], label=y[valid], feature_names=names), "v")],
                            early_stopping_rounds=V2_EARLY_STOPPING, verbose_eval=False)
        rounds = booster.best_iteration + 1
        score = booster[:rounds].predict(xgb.DMatrix(frame[valid], feature_names=names))
        rows = table[valid].assign(s=score)
        patient = rows.groupby(PID).agg(y=(LABEL, "max"), m=("s", "max"))
        results[name] = dict(features=len(names), trees=rounds,
                             validation_auroc_hourly=float(roc_auc_score(y[valid], score)),
                             validation_auprc_hourly=float(average_precision_score(y[valid], score)),
                             validation_auroc_patient=float(roc_auc_score(patient.y, patient.m)))
        print(name, json.dumps(results[name]), flush=True)
    out = config.root / "artifacts" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    (out / "score_features.json").write_text(json.dumps(dict(results=results, split="train -> validation only",
                                                             runtime_seconds=round(time.time() - started, 1)),
                                                        indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
