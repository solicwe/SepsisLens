"""End-to-end reproducible training and evaluation.

    python -m sepsislens.ml.training.train            (from the project root, with src on the path)
    python scripts/train_models.py                    (same thing, sets the path for you)

What it does, in this order, and which patients each step may look at:

  1. table      all labelled patient-hours (cached parquet)                      -
  2. split      patient-level, stratified, seed 42 (reproduces the V1 split)     -
  3. frozen V1  score validation + test with the hash-verified frozen model      -
                reproduce its threshold with the documented selector             validation
                fit Platt (default) and isotonic calibrators                     validation
                evaluate once                                                    test
  4. v2 model   causal engineered features (no fitted imputer)                   -
                train XGBoost, early stopping on validation AUPRC                train (+ validation for stopping)
                fit calibrator, select threshold under the false-alarm budget    validation
                evaluate once                                                    test
  5. compare    paired patient-level bootstrap of v2 minus V1                    test
  6. artifacts  model, feature spec, calibrator, metrics, SHA-256 manifest

Hyper-parameters are fixed in this file before any result is seen and are not tuned
on the test split. The test split is read once per model, at the end.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sepsislens.domain.variables import MODEL_FEATURES
from sepsislens.infrastructure import artifacts
from sepsislens.infrastructure.config import load_app_config, load_dataset_adapter
from sepsislens.ml import calibration, features as feature_builder
from sepsislens.ml.registry import load_predictor
from sepsislens.ml.training import dataset as ds, evaluate as ev
from sepsislens.ml.training.split import SEED, patient_level_split

LABEL = "SepsisLabel"
V2_ID = "xgb_clinical_v2"
V2_PARAMS = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=6,
                 eta=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=10, reg_lambda=1.0,
                 max_bin=256, seed=SEED)
V2_MAX_ROUNDS, V2_EARLY_STOPPING = 2000, 60


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def provenance(split_name: str, rows: pd.DataFrame, fingerprint: str) -> dict:
    return dict(fitted_on=split_name, n_rows=int(len(rows)), n_patients=int(rows[ds.PATIENT].nunique()),
                n_positive_rows=int(rows[LABEL].sum()), model_fingerprint=fingerprint,
                created=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def frozen_scores(table: pd.DataFrame, predictor) -> np.ndarray:
    """Vectorised equivalent of FrozenXGBPredictor.predict_patient for many patients."""
    feats = table[list(MODEL_FEATURES)].groupby(table[ds.PATIENT], sort=False).ffill().fillna(predictor.medians)
    return predictor.raw_scores(feats[list(predictor.feature_names)])


def assert_matches_predictor(table: pd.DataFrame, scores: np.ndarray, predictor, patients) -> float:
    """The batch path must give the same numbers as the live per-patient path."""
    worst = 0.0
    for pid in patients:
        mask = (table[ds.PATIENT] == pid).to_numpy()
        live = predictor.predict_patient(table.loc[mask, list(MODEL_FEATURES)])["score"].to_numpy()
        worst = max(worst, float(np.abs(live - scores[mask]).max()))
    if worst > 1e-6:
        raise AssertionError(f"Batch scores differ from the live predictor by {worst}")
    return worst


def profile(name: str, label_th: str, threshold: float, validation: pd.DataFrame, test: pd.DataFrame, rule: str) -> dict:
    """One selectable operating point with its validation and test alert metrics."""
    keep = ("patient_sensitivity_any_time", "patient_early_detection_rate", "false_alert_patient_rate",
            "false_alerts_per_100_negative_patient_hours", "lead_time_hours_median")
    on_validation, on_test = ev.alert_metrics(validation, threshold), ev.alert_metrics(test, threshold)
    return dict(name=name, label_th=label_th, threshold=float(threshold), rule=rule,
                validation={k: on_validation[k] for k in keep}, test={k: on_test[k] for k in keep})


def evaluate_arm(rows: pd.DataFrame, threshold: float, calibrators: dict) -> dict:
    report = dict(discrimination=ev.discrimination_metrics(rows), alerts=ev.alert_metrics(rows, threshold),
                  calibration={"raw_score": ev.calibration_metrics(rows, "score")})
    for name, calibrator in calibrators.items():
        probabilities = rows.assign(p=calibrator.transform(rows["score"].to_numpy()))
        report["calibration"][name] = ev.calibration_metrics(probabilities, "p")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=None, help="training table parquet (built if missing)")
    parser.add_argument("--skip-v2", action="store_true", help="only calibrate and evaluate the frozen V1 model")
    args = parser.parse_args(argv)
    started = time.time()
    config = load_app_config()
    root = config.root
    budget = config.false_alarm_budget
    strict_margin = config.strict_margin
    cache = args.cache or root / "data_cache" / f"{config.dataset['adapter']}.parquet"

    log(f"loading training table ({cache})")
    table = ds.load_training_table(load_dataset_adapter(config.dataset, root), cache, progress=log)
    table = table.sort_values([ds.PATIENT, "ICULOS"], kind="mergesort").reset_index(drop=True)
    patient_labels = table.groupby(ds.PATIENT)[LABEL].max().astype(int)
    split = patient_level_split(patient_labels)
    member = {name: table[ds.PATIENT].isin(split.of(name)).to_numpy() for name in ("train", "validation", "test")}
    assert not (member["train"] & member["validation"]).any() and not (member["train"] & member["test"]).any()
    split_info = dict(seed=SEED, sizes=split.sizes(), sha256_of_sorted_ids=split.digest(),
                      rows={k: int(v.sum()) for k, v in member.items()},
                      positive_patients={k: int(patient_labels.loc[list(split.of(k))].sum()) for k in member})
    log(f"split: {split_info['sizes']} rows {split_info['rows']}")
    report = dict(created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  dataset=config.dataset.get("adapter"), false_alarm_budget=budget, split=split_info, models={})

    # ------------------------------------------------------------------ frozen V1
    frozen = load_predictor(config.model, root, "xgb_frozen_v1")
    log("scoring with the frozen V1 model")
    table["score"] = frozen_scores(table, frozen)
    parity = assert_matches_predictor(table, table["score"].to_numpy(), frozen,
                                      list(split.validation[:3]) + list(split.test[:3]))
    validation, test = table[member["validation"]], table[member["test"]]
    reproduced = ev.select_threshold(ev.patient_summary(validation), budget)
    log(f"V1 threshold reproduced on validation: {reproduced.threshold!r} (frozen {frozen.threshold!r})")
    v1_calibrators = {
        "platt": calibration.fit_platt(validation["score"], validation[LABEL],
                                       provenance("validation", validation, frozen.fingerprint)),
        "isotonic": calibration.fit_isotonic(validation["score"], validation[LABEL],
                                             provenance("validation", validation, frozen.fingerprint)),
    }
    v1_dir = frozen.artifact_dir
    v1_calibrators["platt"].save(v1_dir / "calibrator.json")
    manifest = frozen.manifest
    v1_profiles = {"frozen": profile("frozen", "V1 อ้างอิง (frozen)", frozen.threshold, validation, test,
                                     "frozen V1 threshold; reproduced on validation at the 0.5 budget")}
    artifacts.write_manifest(v1_dir, model_id=manifest.model_id, kind=manifest.kind,
                             file_names=["xgb_model.json", "sepsis_imputer.joblib", "calibrator.json"],
                             threshold=manifest.threshold, calibrator="calibrator.json",
                             description=manifest.description,
                             extra={**dict(manifest.extra), "threshold_profiles": v1_profiles})
    report["models"]["xgb_frozen_v1"] = dict(
        fingerprint=frozen.fingerprint, threshold=frozen.threshold, batch_vs_live_max_abs_diff=parity,
        threshold_reproduction=dict(reproduced.to_dict(), matches_frozen=bool(abs(reproduced.threshold - frozen.threshold) < 1e-9)),
        calibrator_default="platt", platt=dict(v1_calibrators["platt"].params), threshold_profiles=v1_profiles,
        validation=evaluate_arm(validation, frozen.threshold, v1_calibrators),
        test=evaluate_arm(test, frozen.threshold, v1_calibrators))
    v1_test_summary = ev.patient_summary(test)
    log(f"V1 test AUROC {report['models']['xgb_frozen_v1']['test']['discrimination']['auroc_hourly']:.4f}")

    # ------------------------------------------------------------------ v2
    if not args.skip_v2:
        log("building engineered features")
        feats = feature_builder.build_features(table[list(MODEL_FEATURES)], table[ds.PATIENT])
        names = list(feats.columns)
        assert names == feature_builder.feature_names()
        labels = table[LABEL].to_numpy()
        dtrain = xgb.DMatrix(feats[member["train"]], label=labels[member["train"]], feature_names=names)
        dvalid = xgb.DMatrix(feats[member["validation"]], label=labels[member["validation"]], feature_names=names)
        log(f"training v2 on {int(member['train'].sum())} rows x {len(names)} features")
        history: dict = {}
        booster = xgb.train(V2_PARAMS, dtrain, V2_MAX_ROUNDS, evals=[(dvalid, "validation")],
                            early_stopping_rounds=V2_EARLY_STOPPING, evals_result=history, verbose_eval=100)
        best_rounds = booster.best_iteration + 1
        booster = booster[:best_rounds]
        v2_dir = root / "artifacts" / V2_ID
        v2_dir.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(v2_dir / "xgb_model.json"))
        (v2_dir / "feature_spec.json").write_text(json.dumps(
            dict(feature_version=feature_builder.FEATURE_VERSION, feature_names=names), indent=2) + "\n", "utf-8")
        fingerprint = artifacts.fingerprint(v2_dir, ["xgb_model.json", "feature_spec.json"])
        table["score"] = booster.predict(xgb.DMatrix(feats, feature_names=names)).astype(np.float64)
        validation, test = table[member["validation"]], table[member["test"]]
        v2_summary = ev.patient_summary(validation)
        choice = ev.select_threshold(v2_summary, budget)
        strict_budget = budget * (1 - strict_margin)
        strict = ev.select_threshold(v2_summary, strict_budget)
        v2_profiles = {
            "high_sensitivity": profile("high_sensitivity", "v2 ความไวสูง", choice.threshold, validation, test,
                                        f"validation, budget {budget}"),
            "strict_budget": profile("strict_budget", "v2 คุมการเตือนผิดเข้ม", strict.threshold, validation, test,
                                     f"validation, budget {budget} with a {strict_margin:.0%} safety margin "
                                     f"(selected at {strict_budget:.3f})"),
        }
        v2_calibrators = {
            "platt": calibration.fit_platt(validation["score"], validation[LABEL],
                                           provenance("validation", validation, fingerprint)),
            "isotonic": calibration.fit_isotonic(validation["score"], validation[LABEL],
                                                 provenance("validation", validation, fingerprint)),
        }
        v2_calibrators["platt"].save(v2_dir / "calibrator.json")
        importance = booster.get_score(importance_type="gain")
        v2_report = dict(
            fingerprint=fingerprint, params=V2_PARAMS, rounds=best_rounds,
            best_validation_aucpr=float(max(history["validation"]["aucpr"])),
            threshold=choice.threshold, threshold_selection=choice.to_dict(),
            strict_threshold_selection=strict.to_dict(), threshold_profiles=v2_profiles,
            calibrator_default="platt", platt=dict(v2_calibrators["platt"].params),
            top_features_by_gain=sorted(importance.items(), key=lambda kv: -kv[1])[:25],
            validation=evaluate_arm(validation, choice.threshold, v2_calibrators),
            test=evaluate_arm(test, choice.threshold, v2_calibrators))
        (v2_dir / "metrics.json").write_text(json.dumps(v2_report, indent=2) + "\n", "utf-8")
        artifacts.write_manifest(
            v2_dir, model_id=V2_ID, kind="xgb_engineered",
            file_names=["xgb_model.json", "feature_spec.json", "calibrator.json"],
            threshold=choice.threshold, calibrator="calibrator.json",
            description="XGBoost on causal, physiology-only engineered features (SIRS/qSOFA/partial SOFA, shock index, trends).",
            extra=dict(split_seed=SEED, false_alarm_budget=budget, strict_margin=strict_margin, rounds=best_rounds,
                       threshold_profiles=v2_profiles))
        report["models"][V2_ID] = v2_report
        report["test_comparison_v2_minus_v1"] = ev.paired_bootstrap(
            v1_test_summary, ev.patient_summary(test), frozen.threshold, choice.threshold)
        log(f"v2 test AUROC {v2_report['test']['discrimination']['auroc_hourly']:.4f}, threshold {choice.threshold:.6f}")

    report["runtime_seconds"] = round(time.time() - started, 1)
    out = root / "artifacts" / "training_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    log(f"report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
