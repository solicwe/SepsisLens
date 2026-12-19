"""PhysioNet/CinC Challenge 2012 (open access): does each risk score track how ill ICU patients are?

    python scripts/evaluate_mortality_2012.py      # data in data/challenge-2012-1.0.0 (sets a, b, c + outcomes)

12,000 adult ICU stays, first 48 hours, from MIMIC-II: Beth Israel Deaconess 2001-2008, the same
hospital as PhysioNet 2019 system A, so some patients may be the same. This is NOT an external
hospital. The release has no antibiotics or cultures, so Sepsis-3 cannot be labelled; the outcome
is in-hospital death, which none of the models was trained to predict. Reported:
  1. discrimination of in-hospital death by each score's highest value over ICU hours 1-24 and
     1-48 (patient-level AUROC, 95 % bootstrap CI), next to SAPS-I and SOFA as released with the
     challenge (worst of the first 24 h);
  2. alert burden: share of stays alerted within 48 h, among survivors and among deaths;
  3. time drift: correlation of each hourly score with ICU hour over survivors' hours.
Pulse oximetry (SpO2) is not in the release, so NEWS2 runs without its SpO2 item.
Output: artifacts/mortality_2012.json (+ data_cache/challenge2012.parquet).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_public_datasets as ep  # noqa: E402
from sepsislens.adapters.datasets.base_adapter import DatasetError  # noqa: E402
from sepsislens.adapters.datasets.challenge2012 import read_outcomes, read_record  # noqa: E402
from sepsislens.domain.variables import MODEL_FEATURES  # noqa: E402
from sepsislens.infrastructure.config import load_app_config  # noqa: E402

PID, HOUR, LABEL = ep.PID, ep.HOUR, ep.LABEL
DATA = ROOT / "data" / "challenge-2012-1.0.0"
DEATH = "In-hospital_death"
SCORES = (("SepsisLens v2", "v2"), ("SepsisLens v2 no context", "noctx"), ("SepsisLens v2 time-balanced", "notime"),
          ("SepsisLens V1", "v1"), ("NEWS2", "news2"), ("qSOFA", "qsofa"), ("SIRS", "sirs"), ("SOFA (known)", "sofa"))
CUTOFFS = {"news2": 5, "qsofa": 2, "sirs": 2, "sofa": 2}


def build(config) -> pd.DataFrame:
    cache = config.root / "data_cache" / "challenge2012.parquet"
    if cache.is_file():
        return pd.read_parquet(cache)
    rows, empty = [], []
    for path in sorted(DATA.glob("set-*/*.txt")):
        try:
            record, frame = read_record(path)
        except DatasetError:          # a few records hold only the 00:00 descriptors
            empty.append(path.stem)
            continue
        part = frame[list(MODEL_FEATURES) + ["GCS"]].copy()
        part.insert(0, PID, record)
        rows.append(part)
    print(f"skipped {len(empty)} records without measurements: {empty}", flush=True)
    table = pd.concat(rows, ignore_index=True).assign(**{LABEL: 0})
    table.to_parquet(cache, index=False)
    return table


def auroc_ci(y: np.ndarray, s: np.ndarray, reps: int = 1000, seed: int = 42) -> list:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            values.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> int:
    started = time.time()
    config = load_app_config()
    table = build(config)
    print(f"{table[PID].nunique()} stays, {len(table)} hours", flush=True)
    scored = ep.predictors(table, config)
    outcomes = read_outcomes(DATA)
    report = dict(created=time.strftime("%Y-%m-%d %H:%M"), stays=int(table[PID].nunique()),
                  deaths=int(outcomes[DEATH].sum()), death_rate=float(outcomes[DEATH].mean()),
                  note="same hospital as PhysioNet 2019 system A; outcome is in-hospital death, not sepsis; no SpO2",
                  discrimination={}, alert_burden={}, drift_corr_survivor_hours={})
    for window in (24, 48):
        peak = scored[scored[HOUR] <= window].groupby(PID)[[c for _, c in SCORES]].max()
        frame = peak.join(outcomes, how="inner")
        y = frame[DEATH].to_numpy().astype(int)
        block = {}
        for label, column in SCORES:
            s = frame[column].to_numpy()
            block[label] = dict(auroc=float(roc_auc_score(y, s)), ci95=auroc_ci(y, s), stays=int(len(frame)))
        if window == 24:
            for label in ("SAPS-I", "SOFA"):
                known = frame[frame[label].notna()]
                yy, ss = known[DEATH].to_numpy().astype(int), known[label].to_numpy()
                block[f"{label} (released with the challenge)"] = dict(auroc=float(roc_auc_score(yy, ss)),
                                                                       ci95=auroc_ci(yy, ss), stays=int(len(known)))
        report["discrimination"][f"max over hours 1-{window}"] = block
        for label, ci in block.items():
            print(f"   1-{window} h  {label:<44} AUROC {ci['auroc']:.3f} [{ci['ci95'][0]:.3f}-{ci['ci95'][1]:.3f}]", flush=True)
    peak = scored.groupby(PID)[[c for _, c in SCORES]].max().join(outcomes[DEATH], how="inner")
    for label, column in SCORES:
        cutoff = CUTOFFS.get(column, scored.attrs.get(column))
        alerted = peak[column] >= cutoff
        report["alert_burden"][label] = dict(cutoff=float(cutoff), all=float(alerted.mean()),
                                             survivors=float(alerted[peak[DEATH] == 0].mean()),
                                             deaths=float(alerted[peak[DEATH] == 1].mean()))
    survivors = scored[scored[PID].isin(outcomes.index[outcomes[DEATH] == 0])]
    report["drift_corr_survivor_hours"] = {label: float(np.corrcoef(survivors[c], survivors[HOUR])[0, 1])
                                           for label, c in SCORES}
    report["runtime_seconds"] = round(time.time() - started, 1)
    out = config.root / "artifacts" / "mortality_2012.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(alert_burden=report["alert_burden"], drift=report["drift_corr_survivor_hours"]), indent=1))
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
