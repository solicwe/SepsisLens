"""Standard bedside scores versus the AI models on the same held-out patients.

    python scripts/score_baselines.py        # writes artifacts/score_baselines.json (about 2 minutes)

Every score is computed hourly from values still inside their validity window (vital signs 4 h,
temperature and FiO2 8 h, routine labs 24 h, as on the monitor), on the same TEST patients as
scripts/benchmark_report.py, and judged two ways: as a continuous risk score (AUROC/AUPRC) and as
an alert at its usual cut-off (official PhysioNet utility, sensitivity, false-alert rate, PPV).

  NEWS2   Royal College of Physicians 2017, Chart 1 (SpO2 Scale 1). PhysioNet has no level of
          consciousness, so that item is 0 for everyone; supplemental oxygen = FiO2 > 0.21 when
          FiO2 was charted, otherwise air. NEWS2 here is therefore a LOWER BOUND.
  qSOFA   Seymour 2016: RR >= 22, SBP <= 100 (mentation not available: lower bound).
  SIRS    Bone 1992: temperature, heart rate, RR or PaCO2, WBC.
  SOFA    the partial SOFA of the monitor (known organs only, a lower bound).
"""
from __future__ import annotations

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
from sepsislens.domain.variables import MODEL_FEATURES, VALIDITY_HOURS  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_dataset_adapter  # noqa: E402
from sepsislens.ml import features as feature_builder  # noqa: E402
from sepsislens.ml.registry import load_predictor  # noqa: E402
from sepsislens.ml.training import dataset as ds  # noqa: E402
from sepsislens.ml.training.split import patient_level_split  # noqa: E402

PID, LABEL, HOUR = ds.PATIENT, "SepsisLabel", "ICULOS"


def held(frame: pd.DataFrame, names) -> pd.DataFrame:
    """Latest value still inside its validity window (rows are consecutive ICU hours per patient)."""
    out = {}
    for name in names:
        out[name] = frame[name].groupby(frame[PID]).ffill(limit=VALIDITY_HOURS.get(name, 24))
    return pd.DataFrame(out)


def band(values: pd.Series, edges, points) -> pd.Series:
    """Score by inclusive upper edges: edges=[8, 11, 20, 24], points=[3, 1, 0, 2, 3] for RR."""
    out = pd.Series(np.nan, index=values.index)
    known = values.notna()
    idx = np.searchsorted(np.asarray(edges, dtype=float), values[known].to_numpy(), side="left")
    out[known] = np.asarray(points, dtype=float)[idx]
    return out


def news2(v: pd.DataFrame) -> pd.DataFrame:
    """RCP 2017 Chart 1. Bands use the chart's whole-number limits (e.g. RR 9-11 -> 1)."""
    parts = pd.DataFrame({
        "rr": band(v.Resp, [8, 11, 20, 24], [3, 1, 0, 2, 3]),
        "spo2": band(v.O2Sat, [91, 93, 95], [3, 2, 1, 0]),
        "oxygen": np.where(v.FiO2 > 0.21, 2.0, 0.0),
        "sbp": band(v.SBP, [90, 100, 110, 219], [3, 2, 1, 0, 3]),
        "pulse": band(v.HR, [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3]),
        "temp": band(v.Temp, [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2]),
    }, index=v.index)
    # A value between two whole-number limits (PhysioNet hourly values can be averages, e.g. RR 11.5)
    # falls in the band that starts above the lower limit (11.5 -> 12-20).
    return parts


def evaluate(frame: pd.DataFrame, score: str, cutoff: float) -> dict:
    flag = f"{score}_flag"
    frame = frame.assign(**{flag: (frame[score] >= cutoff).astype(int)})
    patient = frame.groupby(PID).agg(y=(LABEL, "max"), m=(score, "max"))
    alerts = br.alert_metrics(frame, flag)
    return dict(cutoff=cutoff,
                auroc_hourly=float(roc_auc_score(frame[LABEL], frame[score])),
                auprc_hourly=float(average_precision_score(frame[LABEL], frame[score])),
                auroc_patient=float(roc_auc_score(patient.y, patient.m)),
                utility_official=br.normalized(br.utility_components(br.per_patient(frame, flag))),
                patient_sensitivity=alerts["patient_sensitivity"],
                false_alert_patient_rate=1 - alerts["patient_specificity"], patient_ppv=alerts["patient_ppv"],
                alerts_per_100_patient_days=alerts["alerts_per_100_patient_days"],
                first_alert_lead_median_h=alerts["timing"]["lead_hours_median"],
                alerted_0_to_12h_before_reference=alerts["timing"]["alert_0_to_12h_before_reference"],
                eligible_septic=alerts["timing"]["eligible_septic_patients"])


def main() -> int:
    started = time.time()
    config = load_app_config()
    table = ds.load_training_table(load_dataset_adapter(config.dataset, config.root),
                                   config.root / "data_cache" / "physionet2019.parquet")
    table = table.sort_values([PID, HOUR], kind="mergesort").reset_index(drop=True)
    split = patient_level_split(table.groupby(PID)[LABEL].max().astype(int))
    test = table[table[PID].isin(split.test)].reset_index(drop=True)
    v = held(test, ["HR", "O2Sat", "Temp", "SBP", "Resp", "FiO2", "WBC", "PaCO2"])
    parts = news2(v)
    test["news2"] = parts.fillna(0).sum(axis=1)
    test["qsofa"] = (v.Resp >= 22).astype(float) + (v.SBP <= 100).astype(float)
    test["sirs"] = ((v.Temp > 38) | (v.Temp < 36)).astype(float) + (v.HR > 90).astype(float) + \
        ((v.Resp > 20) | (v.PaCO2 < 32)).astype(float) + ((v.WBC > 12) | (v.WBC < 4)).astype(float)
    feats = feature_builder.build_features(test[list(MODEL_FEATURES)], test[PID])
    test["sofa"] = feats["SOFA_partial"].fillna(0)
    v2 = load_predictor(config.model, config.root, "xgb_clinical_v2")
    test["v2"] = v2.raw_scores(feats[list(v2.feature_names)])
    noctx = load_predictor(config.model, config.root, "xgb_clinical_v2_noctx")
    test["noctx"] = noctx.raw_scores(feats[list(noctx.feature_names)])
    report = dict(created=time.strftime("%Y-%m-%d %H:%M"), patients=int(test[PID].nunique()),
                  septic=int(test.groupby(PID)[LABEL].max().sum()),
                  news2_completeness=float(parts.notna().all(axis=1).mean()),
                  scores={})
    for key, column, cutoff, note in (
            ("NEWS2 >= 5", "news2", 5, "RCP 2017 'medium' trigger; consciousness not available (lower bound)"),
            ("NEWS2 >= 7", "news2", 7, "RCP 2017 'high' trigger"),
            ("qSOFA >= 2", "qsofa", 2, "RR and SBP only (mentation not available)"),
            ("SIRS >= 2", "sirs", 2, "Bone 1992"),
            ("SOFA (known) >= 2", "sofa", 2, "partial SOFA, Sepsis-3 organ-dysfunction cut-off"),
            ("SepsisLens v2", "v2", v2.threshold, "shipped threshold (false-alarm budget)"),
            ("SepsisLens v2 no context", "noctx", noctx.threshold, "shipped threshold")):
        report["scores"][key] = dict(evaluate(test, column, cutoff), note=note)
        print(f"{key:<26} AUROC {report['scores'][key]['auroc_hourly']:.3f}  utility "
              f"{report['scores'][key]['utility_official']:.3f}", flush=True)
    report["runtime_seconds"] = round(time.time() - started, 1)
    out = config.root / "artifacts" / "score_baselines.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
