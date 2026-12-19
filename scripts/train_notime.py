"""Train v2 without inputs that track time in the ICU (external test 2026-11-12).

    python scripts/train_notime.py         # about 2 minutes; writes artifacts/xgb_clinical_v2_notime/

On the MIMIC-IV and eICU demos the shipped v2 fell below NEWS2 because its score rises with ICU
length of stay (docs/BENCHMARK_LANDSCAPE.md, table 2). This model is the v2 recipe minus
  * the six admission-context inputs (as xgb_clinical_v2_noctx), and
  * time-balanced TRAIN weights: within each ICU-hour band the label prevalence is reweighted to
    the overall TRAIN prevalence, so knowing how long the patient has been in the ICU (directly or
    through proxies such as which labs exist yet) no longer helps. A first attempt that only dropped
    features with |Spearman rho| >= 0.30 against ICULOS removed nothing (largest 0.29) and left the
    drift at 0.38, so it was replaced by the weights.
Same split (seed 42): train on TRAIN, stop and select threshold / calibrator on VALIDATION, read
TEST once. `drift_validation` is the correlation of the score with ICULOS over label-negative
VALIDATION hours (shipped v2: 0.58 on test). The shipped files are not touched.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

from sepsislens.domain.variables import MODEL_FEATURES, NON_ACTIONABLE_FEATURES  # noqa: E402
from sepsislens.infrastructure import artifacts  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_dataset_adapter  # noqa: E402
from sepsislens.ml import calibration, features as feature_builder  # noqa: E402
from sepsislens.ml.training import dataset as ds, evaluate as ev  # noqa: E402
from sepsislens.ml.training.split import SEED, patient_level_split  # noqa: E402
from sepsislens.ml.training.train import (LABEL, V2_EARLY_STOPPING, V2_MAX_ROUNDS, V2_PARAMS, evaluate_arm, log,  # noqa: E402
                                          profile, provenance)

MODEL_ID = "xgb_clinical_v2_notime"
HOUR_BANDS = [0, 6, 12, 24, 48, 96, 10_000]


def time_balanced_weights(hours, labels) -> np.ndarray:
    """Weight so that P(label | ICU-hour band) equals the overall P(label) (TRAIN rows only)."""
    import pandas as pd
    band = pd.cut(hours, HOUR_BANDS, labels=False)
    overall = labels.mean()
    rate = pd.Series(labels).groupby(band).mean().reindex(band).to_numpy()
    return np.where(labels == 1, overall / rate, (1 - overall) / (1 - rate))


def is_context(name: str) -> bool:
    base = name if name in MODEL_FEATURES else name.split("_")[0]
    return base in NON_ACTIONABLE_FEATURES


def main() -> int:
    started = time.time()
    config = load_app_config()
    table = ds.load_training_table(load_dataset_adapter(config.dataset, config.root),
                                   config.root / "data_cache" / f"{config.dataset['adapter']}.parquet", progress=log)
    table = table.sort_values([ds.PATIENT, "ICULOS"], kind="mergesort").reset_index(drop=True)
    split = patient_level_split(table.groupby(ds.PATIENT)[LABEL].max().astype(int))
    member = {name: table[ds.PATIENT].isin(split.of(name)).to_numpy() for name in ("train", "validation", "test")}
    log("building engineered features")
    feats = feature_builder.build_features(table[list(MODEL_FEATURES)], table[ds.PATIENT])
    built = list(feats.columns)
    excluded = [n for n in built if is_context(n)]
    weights = time_balanced_weights(table.loc[member["train"], "ICULOS"].to_numpy(), table.loc[member["train"], LABEL].to_numpy())
    names = [n for n in built if n not in excluded]
    labels = table[LABEL].to_numpy()
    log(f"training on {int(member['train'].sum())} rows x {len(names)} features (excluded {excluded})")
    history: dict = {}
    booster = xgb.train(V2_PARAMS, xgb.DMatrix(feats.loc[member["train"], names], label=labels[member["train"]],
                                               weight=weights, feature_names=names),
                        V2_MAX_ROUNDS, evals=[(xgb.DMatrix(feats.loc[member["validation"], names],
                                                           label=labels[member["validation"]], feature_names=names),
                                               "validation")],
                        early_stopping_rounds=V2_EARLY_STOPPING, evals_result=history, verbose_eval=100)
    rounds = booster.best_iteration + 1
    booster = booster[:rounds]
    out = config.root / "artifacts" / MODEL_ID
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out / "xgb_model.json"))
    (out / "feature_spec.json").write_text(json.dumps(dict(
        feature_version=feature_builder.FEATURE_VERSION, feature_names=names, excluded_features=excluded,
        excluded_reason="admission context; TRAIN rows time-balanced by ICU-hour band", hour_bands=HOUR_BANDS), indent=2) + "\n", "utf-8")
    fingerprint = artifacts.fingerprint(out, ["xgb_model.json", "feature_spec.json"])
    table["score"] = booster.predict(xgb.DMatrix(feats[names], feature_names=names)).astype(np.float64)
    validation, test = table[member["validation"]], table[member["test"]]
    choice = ev.select_threshold(ev.patient_summary(validation), config.false_alarm_budget)
    calibrator = calibration.fit_platt(validation["score"], validation[LABEL],
                                       provenance("validation", validation, fingerprint))
    calibrator.save(out / "calibrator.json")
    profiles = {"high_sensitivity": profile("high_sensitivity", "v2 ไม่ขึ้นกับเวลานอน ICU", choice.threshold, validation,
                                            test, f"validation, budget {config.false_alarm_budget}")}
    report = dict(model_id=MODEL_ID, fingerprint=fingerprint, params=V2_PARAMS, rounds=rounds, excluded_features=excluded,
                  best_validation_aucpr=float(max(history["validation"]["aucpr"])),
                  threshold=choice.threshold, threshold_selection=choice.to_dict(), threshold_profiles=profiles,
                  top_features_by_gain=sorted(booster.get_score(importance_type="gain").items(), key=lambda kv: -kv[1])[:25],
                  validation=evaluate_arm(validation, choice.threshold, {"platt": calibrator}),
                  test=evaluate_arm(test, choice.threshold, {"platt": calibrator}),
                  hour_bands=HOUR_BANDS,
                  drift_validation=float(np.corrcoef(validation.loc[validation[LABEL] == 0, "score"],
                                                     validation.loc[validation[LABEL] == 0, "ICULOS"])[0, 1]),
                  split_seed=SEED, runtime_seconds=round(time.time() - started, 1))
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    artifacts.write_manifest(
        out, model_id=MODEL_ID, kind="xgb_engineered",
        file_names=["xgb_model.json", "feature_spec.json", "calibrator.json"], threshold=choice.threshold,
        calibrator="calibrator.json",
        description="v2 recipe without admission context and without features that track ICU time (train_notime.py).",
        extra=dict(split_seed=SEED, false_alarm_budget=config.false_alarm_budget, rounds=rounds,
                   threshold_profiles=profiles))
    test_d = report["test"]["discrimination"]
    log(f"validation AUROC {report['validation']['discrimination']['auroc_hourly']:.4f}, drift {report['drift_validation']:.2f}")
    log(f"{MODEL_ID}: {rounds} trees, test AUROC {test_d['auroc_hourly']:.4f}, threshold {choice.threshold:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
