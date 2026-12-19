"""External test on other public ICU datasets, every predictor judged by the same Sepsis-3 labels.

    python scripts/evaluate_public_datasets.py          # MIMIC-IV demo + eICU-CRD demo (downloaded under data/)

For each dataset:
  1. canonical hourly frames from the dataset adapter (same 40 variables as PhysioNet 2019)
  2. Sepsis-3 labels built the PhysioNet 2019 way (sepsislens.ml.training.sepsis3); septic stays end
     3 h after t_sepsis and every stay at 336 h, as PhysioNet 2019 records do
  3. the shipped models (unchanged, shipped thresholds) and the bedside scores at their usual cut-offs
  4. AUROC with a 95 % patient-level bootstrap interval, AUPRC, official PhysioNet utility, patient
     sensitivity, false-alert rate, PPV

Two cohorts are reported. "all": every adult stay. "ICU-onset": septic stays already positive in
their first ICU hour are left out (sepsis present on arrival: nothing left to predict), which is
the prediction task PhysioNet 2019 rewards; the PhysioNet test split is scored the same way.
eICU adds both cohorts again restricted to hospitals that chart cultures (EICUAdapter.
culture_charting_stays, rule fixed before scoring): elsewhere suspicion of infection is invisible.

Post-hoc (added after the all-hours results, and labelled so): "first 48 ICU hours" keeps hours
1-48 of every stay. The shipped models' scores rise with ICU length of stay, a pattern PhysioNet
2019 rewards (sepsis there comes later in the stay) and the other datasets punish (sepsis there is
mostly present near admission). `drift` reports the correlation of each score with ICULOS over
non-septic hours, the size of that effect.

The eICU hospitals are new to the models. MIMIC comes from Beth Israel Deaconess, which is PhysioNet 2019
hospital system A (Reyna 2020): another era and extraction, the same hospital. Labels on these datasets come from our open-source pipeline,
not the challenge organisers', so they are close to but not identical with PhysioNet labels.
Output: artifacts/public_datasets.json (+ data_cache/<dataset>_sepsis3.parquet).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_report as br  # noqa: E402
import score_baselines as sb  # noqa: E402
from sepsislens.domain.variables import MODEL_FEATURES  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_dataset_adapter  # noqa: E402
from sepsislens.ml import features as feature_builder  # noqa: E402
from sepsislens.ml.registry import load_predictor  # noqa: E402
from sepsislens.ml.training import sepsis3  # noqa: E402

PID, LABEL, HOUR = "patient_id", "SepsisLabel", "ICULOS"
DATASETS = {"MIMIC-IV demo": "datasets/mimic_iv.yaml", "eICU-CRD demo": "datasets/eicu_demo.yaml"}
MAX_HOURS, AFTER_ONSET_H, MIN_HOURS = 336, 3, 4


def build(name: str, path: str, config) -> tuple[pd.DataFrame, dict]:
    cache = config.root / "data_cache" / f"{name.split()[0].lower()}_sepsis3.parquet"
    if cache.is_file():
        table = pd.read_parquet(cache)
        return table, json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
    adapter = load_dataset_adapter(path, config.root)
    rows, meta = [], dict(stays=0, skipped=0, septic=0, with_antibiotic=0, with_culture=0, onset_at_hour_1=0)
    for ref in adapter.list_patients():
        try:
            frame = adapter.load_patient(ref)
        except Exception:
            meta["skipped"] += 1
            continue
        inputs = adapter.label_inputs(ref, frame)
        label, t_sepsis = sepsis3.label_stay(inputs)
        frame = frame.assign(**{LABEL: label})
        if t_sepsis is not None:
            frame = frame[frame[HOUR] <= math.ceil(t_sepsis) + AFTER_ONSET_H]
            meta["septic"] += 1
            meta["onset_at_hour_1"] += int(t_sepsis <= 1)
        frame = frame[frame[HOUR] <= MAX_HOURS]
        if len(frame) < MIN_HOURS:
            meta["skipped"] += 1
            continue
        meta["stays"] += 1
        meta["with_antibiotic"] += bool(inputs.antibiotic_hours)
        meta["with_culture"] += bool(inputs.culture_hours)
        keep = list(MODEL_FEATURES) + (["GCS"] if "GCS" in frame.columns else [])
        part = frame[keep + [LABEL]].copy()
        part.insert(0, PID, ref.patient_id)
        rows.append(part)
    table = pd.concat(rows, ignore_index=True)
    if "GCS" not in table:
        table["GCS"] = np.nan
    meta["septic"] = int(table.groupby(PID)[LABEL].max().sum())
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    cache.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return table, meta


def bootstrap_auroc(frame: pd.DataFrame, score: str, reps: int = 300, seed: int = 42) -> list:
    codes, ids = pd.factorize(frame[PID], sort=True)
    rng = np.random.default_rng(seed)
    y, s = frame[LABEL].to_numpy(), frame[score].to_numpy()
    values = []
    for _ in range(reps):
        counts = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        weights = counts[codes]
        if len(np.unique(y[weights > 0])) == 2:
            values.append(roc_auc_score(y, s, sample_weight=weights))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def judge(frame: pd.DataFrame, score: str, cutoff: float) -> dict:
    flag = f"{score}_flag"
    frame = frame.assign(**{flag: (frame[score] >= cutoff).astype(int)})
    patient = frame.groupby(PID).agg(y=(LABEL, "max"), m=(score, "max"))
    alerts = br.alert_metrics(frame, flag)
    return dict(cutoff=float(cutoff), auroc_hourly=float(roc_auc_score(frame[LABEL], frame[score])),
                auroc_hourly_ci95=bootstrap_auroc(frame, score),
                auroc_patient=float(roc_auc_score(patient.y, patient.m)),
                auprc_hourly=float(average_precision_score(frame[LABEL], frame[score])),
                utility_official=br.normalized(br.utility_components(br.per_patient(frame, flag))),
                patient_sensitivity=alerts["patient_sensitivity"],
                false_alert_patient_rate=1 - alerts["patient_specificity"], patient_ppv=alerts["patient_ppv"])


def predictors(table: pd.DataFrame, config) -> pd.DataFrame:
    table = table.sort_values([PID, HOUR], kind="mergesort").reset_index(drop=True)
    feats = feature_builder.build_features(table[list(MODEL_FEATURES)], table[PID])
    out = table[[PID, HOUR, LABEL]].copy()
    for model_id, column in (("xgb_clinical_v2", "v2"), ("xgb_clinical_v2_noctx", "noctx"),
                              ("xgb_clinical_v2_notime", "notime"), ("xgb_frozen_v1", "v1")):
        model = load_predictor(config.model, config.root, model_id)
        if hasattr(model, "medians"):
            held = table[list(MODEL_FEATURES)].groupby(table[PID]).ffill().fillna(model.medians)
            out[column] = model.raw_scores(held[list(model.feature_names)])
        else:
            out[column] = model.raw_scores(feats[list(model.feature_names)])
        out.attrs[column] = model.threshold
    v = sb.held(table, ["HR", "O2Sat", "Temp", "SBP", "Resp", "FiO2", "WBC", "PaCO2"])
    gcs = table["GCS"].groupby(table[PID]).ffill(limit=8)
    parts = sb.news2(v)
    parts["consciousness"] = np.where(gcs < 15, 3.0, np.where(gcs.notna(), 0.0, np.nan))
    out["news2"] = parts.fillna(0).sum(axis=1)
    out["qsofa"] = (v.Resp >= 22).astype(float) + (v.SBP <= 100).astype(float) + (gcs < 15).astype(float)
    out["sirs"] = ((v.Temp > 38) | (v.Temp < 36)).astype(float) + (v.HR > 90).astype(float) + \
        ((v.Resp > 20) | (v.PaCO2 < 32)).astype(float) + ((v.WBC > 12) | (v.WBC < 4)).astype(float)
    out["sofa"] = feats["SOFA_partial"].fillna(0).to_numpy()
    return out


def physionet_test(config) -> pd.DataFrame:
    from sepsislens.ml.training import dataset as ds
    from sepsislens.ml.training.split import patient_level_split
    table = ds.load_training_table(load_dataset_adapter(config.dataset, config.root),
                                   config.root / "data_cache" / "physionet2019.parquet")
    split = patient_level_split(table.groupby(PID)[LABEL].max().astype(int))
    return table[table[PID].isin(split.test)].drop(columns=["site"], errors="ignore").assign(GCS=np.nan).reset_index(drop=True)


def icu_onset(scored: pd.DataFrame) -> pd.DataFrame:
    first = scored.sort_values([PID, HOUR]).groupby(PID)[LABEL].first()
    return scored[~scored[PID].isin(first[first == 1].index)]


PREDICTORS = (("SepsisLens v2", "v2", None), ("SepsisLens v2 no context", "noctx", None),
              ("SepsisLens v2 time-balanced", "notime", None), ("SepsisLens V1", "v1", None),
              ("NEWS2 >= 5", "news2", 5), ("qSOFA >= 2", "qsofa", 2), ("SIRS >= 2", "sirs", 2),
              ("SOFA (known) >= 2", "sofa", 2))


def main() -> int:
    started = time.time()
    config = load_app_config()
    report = dict(created=time.strftime("%Y-%m-%d %H:%M"), label_rule="PhysioNet 2019 Sepsis-3 (sepsislens.ml.training.sepsis3)",
                  datasets={})
    sources = [("PhysioNet 2019 test (internal)", None)] + list(DATASETS.items())
    for name, path in sources:
        print(f"[{time.strftime('%H:%M:%S')}] {name}: building labelled table", flush=True)
        table, meta = (physionet_test(config), dict(note="official challenge labels")) if path is None else build(name, path, config)
        scored = predictors(table, config)
        entry = dict(meta, cohorts={})
        cohorts = [("all", scored), ("ICU-onset", icu_onset(scored))]
        adapter = None if path is None else load_dataset_adapter(path, config.root)
        if hasattr(adapter, "culture_charting_stays"):
            charted = scored[scored[PID].astype(str).isin(adapter.culture_charting_stays())]
            cohorts += [("culture-charting hospitals", charted), ("culture-charting, ICU-onset", icu_onset(charted))]
        cohorts.append(("first 48 ICU hours (post-hoc)", scored[scored[HOUR] <= 48]))
        negative = scored[scored[LABEL] == 0]
        entry["drift_corr_score_vs_iculos_negative_hours"] = {
            label: float(np.corrcoef(negative[column], negative[HOUR])[0, 1]) for label, column, _ in PREDICTORS}
        for cohort, frame in cohorts:
            block = dict(rows=int(len(frame)), patients=int(frame[PID].nunique()),
                         septic_patients=int(frame.groupby(PID)[LABEL].max().sum()),
                         prevalence_hourly=float(frame[LABEL].mean()), results={})
            for label, column, cutoff in PREDICTORS:
                block["results"][label] = judge(frame, column, scored.attrs[column] if cutoff is None else cutoff)
                r = block["results"][label]
                print(f"   {cohort:<28} {label:<26} AUROC {r['auroc_hourly']:.3f} "
                      f"[{r['auroc_hourly_ci95'][0]:.3f}-{r['auroc_hourly_ci95'][1]:.3f}]  utility {r['utility_official']:.3f}",
                      flush=True)
            entry["cohorts"][cohort] = block
        report["datasets"][name] = entry
    report["runtime_seconds"] = round(time.time() - started, 1)
    out = config.root / "artifacts" / "public_datasets.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
