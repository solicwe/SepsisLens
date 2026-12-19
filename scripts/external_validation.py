"""External validation on a new hospital's labelled data: the first step before any clinical use.

    python scripts/external_validation.py --dataset configs/datasets/hosp01.yaml
    python scripts/external_validation.py --dataset configs/datasets/hosp01.yaml --recalibrate

The dataset YAML is the same one used to feed the monitor, plus a `labels:` entry pointing at a
separate onset-time file (see ThaiHospitalAdapter.load_labels). Every admission is scored with each
model exactly as shipped (nothing is refitted unless --recalibrate is given) and the report gives
what the red-team audit asked for at a new site:

  discrimination   hourly and patient AUROC / AUPRC
  utility          official PhysioNet 2019 normalized utility at the shipped threshold
  alerts           patient sensitivity, false-alert rate, PPV, alerts per 100 patient-days, lead time
  calibration      mean predicted vs observed hourly risk, ECE, Brier
  net benefit      hourly decision curve
  subgroups        age < 65 / >= 65, female / male
  baseline         SIRS >= 2 on the same admissions

--recalibrate splits the admissions 50/50 by patient (stratified, seed 42). On the first half it
fits a local Platt calibrator and re-selects the threshold under the same false-alarm budget; on
the second half it reports shipped versus local settings. Adopting local settings is a decision
for the hospital's clinical governance, so the script only writes them to the report.

Output: artifacts/external/<site>/report.json and report.md
"""
from __future__ import annotations

import argparse
import json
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
from sepsislens.adapters.datasets import build_adapter  # noqa: E402
from sepsislens.domain.variables import MODEL_FEATURES  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_yaml  # noqa: E402
from sepsislens.ml import calibration, features as feature_builder  # noqa: E402
from sepsislens.ml.registry import load_predictor  # noqa: E402
from sepsislens.ml.training import dataset as ds, evaluate as ev  # noqa: E402

PID, LABEL, HOUR = ds.PATIENT, "SepsisLabel", "ICULOS"
DEFAULT_MODELS = ("xgb_clinical_v2", "xgb_clinical_v2_noctx", "xgb_frozen_v1")


def scores_for(predictor, table: pd.DataFrame, feats: pd.DataFrame) -> np.ndarray:
    if hasattr(predictor, "medians"):                                       # frozen V1: ffill + train median
        held = table[list(MODEL_FEATURES)].groupby(table[PID]).ffill().fillna(predictor.medians)
        return predictor.raw_scores(held[list(predictor.feature_names)])
    return predictor.raw_scores(feats[list(predictor.feature_names)])


def safe_auc(metric, y, s):
    return float(metric(y, s)) if len(np.unique(y)) == 2 else None


def evaluate(frame: pd.DataFrame, score: str, probability: str | None, threshold: float) -> dict:
    flag = f"{score}_flag"
    frame = frame.assign(**{flag: (frame[score] >= threshold).astype(int)})
    patient = frame.groupby(PID).agg(y=(LABEL, "max"), m=(score, "max"))
    alerts = br.alert_metrics(frame, flag)
    out = dict(threshold=float(threshold),
               auroc_hourly=safe_auc(roc_auc_score, frame[LABEL], frame[score]),
               auprc_hourly=safe_auc(average_precision_score, frame[LABEL], frame[score]),
               auroc_patient=safe_auc(roc_auc_score, patient.y, patient.m),
               utility_official=br.normalized(br.utility_components(br.per_patient(frame, flag))),
               patient_sensitivity=alerts["patient_sensitivity"], false_alert_patient_rate=1 - alerts["patient_specificity"],
               patient_ppv=alerts["patient_ppv"], alerts_per_100_patient_days=alerts["alerts_per_100_patient_days"],
               lead_hours_median=alerts["timing"]["lead_hours_median"], timing=alerts["timing"])
    if probability is not None:
        out["calibration"] = ev.calibration_metrics(frame.rename(columns={probability: "_p"}), "_p")
        out["calibration"].pop("reliability", None)
        out["decision_curve"] = br.decision_curve(frame[LABEL].to_numpy(), frame[probability].to_numpy(),
                                                  (0.005, 0.01, 0.02, 0.03, 0.05, 0.1))
    return out


def split_half(table: pd.DataFrame, seed: int = 42) -> tuple[set, set]:
    labels = table.groupby(PID)[LABEL].max()
    rng = np.random.default_rng(seed)
    first = set()
    for value in (0, 1):
        ids = np.array(sorted(labels[labels == value].index))
        rng.shuffle(ids)
        first |= set(ids[: len(ids) // 2])
    return first, set(labels.index) - first


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    started = time.time()
    config = load_app_config()
    dataset = load_yaml(args.dataset if args.dataset.is_absolute() else ROOT / args.dataset)
    adapter = build_adapter(dataset, config.root)
    if not dataset.get("labels") and adapter.name == "thai_hospital":
        raise SystemExit("The dataset YAML has no `labels:` entry (onset-time file); external validation needs labels.")
    table = ds.build_training_table(adapter).sort_values([PID, HOUR], kind="mergesort").reset_index(drop=True)
    feats = feature_builder.build_features(table[list(MODEL_FEATURES)], table[PID])
    table["sirs"] = (feats["SIRS_count"] >= 2).astype(float)
    site = str(dataset.get("site", adapter.name))
    report = dict(created=time.strftime("%Y-%m-%d %H:%M"), site=site, dataset=str(args.dataset),
                  patients=int(table[PID].nunique()), septic_patients=int(table.groupby(PID)[LABEL].max().sum()),
                  rows=int(len(table)), prevalence_hourly=float(table[LABEL].mean()),
                  unit_rejections=dict(getattr(adapter, "unit_rejections", {})), models={})
    report["sirs_ge_2_baseline"] = evaluate(table, "sirs", None, 0.5)
    first_half, second_half = split_half(table) if args.recalibrate else (set(), set())
    for model_id in args.models:
        predictor = load_predictor(config.model, config.root, model_id)
        table[model_id] = scores_for(predictor, table, feats)
        table[f"{model_id}_p"] = predictor.calibrator.transform(table[model_id].to_numpy())
        entry = dict(shipped=evaluate(table, model_id, f"{model_id}_p", predictor.threshold))
        statics = table.groupby(PID).agg(age=("Age", "first"), sex=("Gender", "first"))
        groups = {"age < 65": statics.age < 65, "age >= 65": statics.age >= 65,
                  "female": statics.sex == 0, "male": statics.sex == 1}
        entry["subgroups"] = {}
        for name, mask in groups.items():
            sub = table[table[PID].isin(statics.index[mask.to_numpy()])]
            if sub[PID].nunique() >= 10:
                entry["subgroups"][name] = {k: v for k, v in evaluate(sub, model_id, f"{model_id}_p", predictor.threshold).items()
                                            if k in ("auroc_hourly", "patient_sensitivity", "false_alert_patient_rate",
                                                     "calibration")}
        if args.recalibrate:
            dev, test = table[table[PID].isin(first_half)], table[table[PID].isin(second_half)].copy()
            local = calibration.fit_platt(dev[model_id], dev[LABEL], dict(fitted_on=f"{site} first half", seed=42))
            choice = ev.select_threshold(ev.patient_summary(dev.rename(columns={model_id: "score"})), config.false_alarm_budget)
            test["_local_p"] = local.transform(test[model_id].to_numpy())
            entry["recalibration"] = dict(
                method="Platt on half of the site's admissions; threshold re-selected under the same budget",
                local_threshold=choice.threshold, local_platt=dict(local.params),
                evaluation_half_shipped=evaluate(test, model_id, f"{model_id}_p", predictor.threshold),
                evaluation_half_local=evaluate(test, model_id, "_local_p", choice.threshold))
        report["models"][model_id] = entry
    report["runtime_seconds"] = round(time.time() - started, 1)
    out = args.out or config.root / "artifacts" / "external" / site
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float) + "\n", "utf-8")
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    print(f"written {out / 'report.json'} and report.md")
    return 0


def markdown(report: dict) -> str:
    def pct(value):
        return "—" if value is None else f"{value * 100:.1f} %"

    def num(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    lines = [f"# External validation: {report['site']}", "",
             f"{report['patients']:,} admissions ({report['septic_patients']:,} with sepsis), {report['rows']:,} hours, "
             f"hourly prevalence {pct(report['prevalence_hourly'])}. Created {report['created']}.", "",
             "| Model | Utility | AUROC hourly | AUROC patient | Sensitivity | False-alert patients | PPV | "
             "Predicted / observed hourly risk |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for model_id, entry in report["models"].items():
        m = entry["shipped"]
        cal = m.get("calibration", {})
        lines.append(f"| {model_id} | {num(m['utility_official'])} | {num(m['auroc_hourly'])} | {num(m['auroc_patient'])} | "
                     f"{pct(m['patient_sensitivity'])} | {pct(m['false_alert_patient_rate'])} | {pct(m['patient_ppv'])} | "
                     f"{pct(cal.get('mean_predicted'))} / {pct(cal.get('observed_rate'))} |")
    s = report["sirs_ge_2_baseline"]
    lines.append(f"| SIRS ≥ 2 | {num(s['utility_official'])} | {num(s['auroc_hourly'])} | {num(s['auroc_patient'])} | "
                 f"{pct(s['patient_sensitivity'])} | {pct(s['false_alert_patient_rate'])} | {pct(s['patient_ppv'])} | — |")
    for model_id, entry in report["models"].items():
        if "recalibration" in entry:
            r = entry["recalibration"]
            a, b = r["evaluation_half_shipped"], r["evaluation_half_local"]
            lines += ["", f"## Local recalibration, {model_id} (evaluation half)", "",
                      "| Setting | Threshold | Utility | Sensitivity | False-alert patients | Predicted / observed |",
                      "| --- | --- | --- | --- | --- | --- |",
                      f"| shipped | {a['threshold']:.6f} | {num(a['utility_official'])} | {pct(a['patient_sensitivity'])} | "
                      f"{pct(a['false_alert_patient_rate'])} | {pct(a['calibration']['mean_predicted'])} / "
                      f"{pct(a['calibration']['observed_rate'])} |",
                      f"| local | {b['threshold']:.6f} | {num(b['utility_official'])} | {pct(b['patient_sensitivity'])} | "
                      f"{pct(b['false_alert_patient_rate'])} | {pct(b['calibration']['mean_predicted'])} / "
                      f"{pct(b['calibration']['observed_rate'])} |",
                      "", "Adopting local settings is a decision for the hospital's clinical governance."]
    if report["unit_rejections"]:
        lines += ["", f"Values rejected for an unknown unit: {report['unit_rejections']}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
