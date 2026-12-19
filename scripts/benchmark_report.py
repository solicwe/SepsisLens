"""Independent benchmark of the selectable models on the held-out test split.

    python scripts/benchmark_report.py            # writes artifacts/benchmark_report.json (about 3 minutes)

Written for the red-team audit (2026-11-12). Everything here is evaluation only: nothing is
trained or tuned on test patients, except the clearly labelled ablation model, which is trained
on the TRAIN split only to measure how much the context features matter.

Contents
  1. official PhysioNet 2019 normalized utility (hourly binary predictions, as the challenge scored)
     and the utility of the one-alert-per-admission policy the monitor actually uses
  2. hourly AUROC / AUPRC, hourly and patient-level sensitivity, specificity, PPV, number needed
     to evaluate, alert burden
  3. timing of the first alert relative to the challenge reference time (first positive label + 6 h)
  4. 95 % patient-level bootstrap intervals
  5. subgroups (hospital, age, sex, ICU type): discrimination, calibration-in-the-large, alerts
  6. dataset-artifact probes: ICU hour alone, measurement intensity alone, and v2 retrained
     without admission-context features
  7. explanation audit at every first alert: how much of the model's push comes from admission
     context or from values that were never measured, and how old the measured drivers are
  8. a SIRS >= 2 first-alert baseline on the same patients
  9. (V3) v2 without admission context, an hourly decision curve (net benefit), and the
     official utility at the threshold that maximises utility on VALIDATION (selected there,
     reported on test) next to the shipped budget-based threshold

The utility function reproduces evaluate_sepsis_score.py of the official challenge evaluator
(physionetchallenges/evaluation-2019). It is checked against the V1 project's own run of that
evaluator: legacy hourly utility 0.281742998781368 for the frozen V1 model on this test split.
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

from sepsislens.domain.variables import MODEL_FEATURES, NON_ACTIONABLE_FEATURES  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_dataset_adapter  # noqa: E402
from sepsislens.ml import features as feature_builder  # noqa: E402
from sepsislens.ml.registry import load_predictor  # noqa: E402
from sepsislens.ml.training import dataset as ds  # noqa: E402
from sepsislens.ml.training.split import patient_level_split  # noqa: E402

LABEL, HOUR, PID = "SepsisLabel", "ICULOS", ds.PATIENT
V1_DOCUMENTED_UTILITY = 0.281742998781368
CONTEXT = sorted(NON_ACTIONABLE_FEATURES)
DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3.0
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0
RNG_SEED, BOOT = 42, 300


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ------------------------------------------------------------------ official utility
def patient_utility(labels: np.ndarray, predictions: np.ndarray) -> float:
    """compute_prediction_utility() of the official evaluator, vectorised over hours."""
    n = len(labels)
    septic = bool(labels.any())
    t_sepsis = int(np.argmax(labels)) - DT_OPTIMAL if septic else np.inf
    m_1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b_1 = -m_1 * DT_EARLY
    m_2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b_2 = -m_2 * DT_LATE
    m_3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b_3 = -m_3 * DT_OPTIMAL
    t = np.arange(n, dtype=float)
    u = np.zeros(n)
    inside = t <= t_sepsis + DT_LATE
    p = predictions.astype(bool)
    if septic:
        rel = t - t_sepsis
        early = rel <= DT_OPTIMAL
        tp_early = inside & p & early
        tp_late = inside & p & ~early
        fn_late = inside & ~p & ~early
        u[tp_early] = np.maximum(m_1 * rel[tp_early] + b_1, U_FP)
        u[tp_late] = m_2 * rel[tp_late] + b_2
        u[fn_late] = m_3 * rel[fn_late] + b_3
    else:
        u[inside & p] = U_FP
        u[inside & ~p] = U_TN
    return float(u.sum())


def utility_components(groups: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Per patient: (observed, best, inaction) utilities, as the official evaluator sums them."""
    out = np.zeros((len(groups), 3))
    for k, (labels, predictions) in enumerate(groups):
        n = len(labels)
        best = np.zeros(n)
        if labels.any():
            t_sepsis = int(np.argmax(labels)) - DT_OPTIMAL
            best[max(0, int(t_sepsis + DT_EARLY)): min(int(t_sepsis + DT_LATE + 1), n)] = 1
        out[k] = (patient_utility(labels, predictions), patient_utility(labels, best),
                  patient_utility(labels, np.zeros(n)))
    return out


def hourly_utility_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the official utility if that hour is predicted positive, and if negative.

    The challenge utility is a sum over hours and each hour's term depends only on that hour's
    prediction, so any threshold can be scored as sum(where(score >= t, u_pos, u_neg)).
    """
    u_pos, u_neg = np.zeros(len(frame)), np.zeros(len(frame))
    start = 0
    for labels in (g.to_numpy() for _, g in frame.groupby(PID, sort=True)[LABEL]):
        n = len(labels)
        u_pos[start:start + n] = _hourly(labels, np.ones(n))
        u_neg[start:start + n] = _hourly(labels, np.zeros(n))
        start += n
    return u_pos, u_neg


def _hourly(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    n = len(labels)
    septic = bool(labels.any())
    t_sepsis = int(np.argmax(labels)) - DT_OPTIMAL if septic else np.inf
    m_1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b_1 = -m_1 * DT_EARLY
    m_2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b_2 = -m_2 * DT_LATE
    m_3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b_3 = -m_3 * DT_OPTIMAL
    t = np.arange(n, dtype=float)
    u = np.zeros(n)
    inside = t <= t_sepsis + DT_LATE
    p = predictions.astype(bool)
    if septic:
        rel = t - t_sepsis
        early = rel <= DT_OPTIMAL
        u[inside & p & early] = np.maximum(m_1 * rel[inside & p & early] + b_1, U_FP)
        u[inside & p & ~early] = m_2 * rel[inside & p & ~early] + b_2
        u[inside & ~p & ~early] = m_3 * rel[inside & ~p & ~early] + b_3
    else:
        u[inside & p] = U_FP
    return u


def utility_curve(frame: pd.DataFrame, score: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Normalized official utility at each threshold (frame sorted by patient then hour)."""
    u_pos, u_neg = hourly_utility_arrays(frame)
    best = utility_components(per_patient(frame.assign(_z=0), "_z"))[:, 1].sum()
    inaction = u_neg.sum()
    order = np.argsort(score)
    sorted_scores = score[order]
    gain = (u_pos - u_neg)[order]
    suffix = np.concatenate([np.cumsum(gain[::-1])[::-1], [0.0]])       # sum of gains for rows >= index
    index = np.searchsorted(sorted_scores, thresholds, side="left")
    observed = inaction + suffix[index]
    return (observed - inaction) / (best - inaction)


def decision_curve(y: np.ndarray, probability: np.ndarray, points) -> list[dict]:
    """Hourly net benefit, NB = TP/N - FP/N x pt/(1-pt) (Vickers & Elkin 2006)."""
    n, out = len(y), []
    prevalence = y.mean()
    for pt in points:
        flag = probability >= pt
        tp, fp = np.sum(flag & (y == 1)), np.sum(flag & (y == 0))
        out.append(dict(threshold_probability=pt, net_benefit=float(tp / n - fp / n * pt / (1 - pt)),
                        treat_all=float(prevalence - (1 - prevalence) * pt / (1 - pt))))
    return out


def normalized(components: np.ndarray) -> float:
    observed, best, inaction = components.sum(axis=0)
    return float((observed - inaction) / (best - inaction))


# ------------------------------------------------------------------ helpers
def per_patient(frame: pd.DataFrame, column: str) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(g[LABEL].to_numpy(), g[column].to_numpy()) for _, g in frame.groupby(PID, sort=True)]


def first_alert_pulse(frame: pd.DataFrame, flag: str) -> pd.Series:
    """1 only at the first hour the flag is on (the monitor raises one alert per admission)."""
    on = frame[flag].astype(bool)
    first = on & ~on.groupby(frame[PID]).cummax().groupby(frame[PID]).shift(1, fill_value=False)
    return first.astype(int)


def patient_table(frame: pd.DataFrame, flag: str) -> pd.DataFrame:
    g = frame.groupby(PID, sort=True)
    table = pd.DataFrame({
        "label": g[LABEL].max().astype(int), "hours": g.size(), "first_hour": g[HOUR].min(),
        "onset": frame[HOUR].where(frame[LABEL] == 1).groupby(frame[PID]).min(),
        "alert_hour": frame[HOUR].where(frame[flag].astype(bool)).groupby(frame[PID]).min(),
    })
    table["alerted"] = table.alert_hour.notna()
    table["reference"] = table.onset + 6
    table["lead"] = table.reference - table.alert_hour
    return table


def alert_metrics(frame: pd.DataFrame, flag: str) -> dict:
    t = patient_table(frame, flag)
    pos, neg = t[t.label == 1], t[t.label == 0]
    alerted = t[t.alerted]
    tp, fp = int(pos.alerted.sum()), int(neg.alerted.sum())
    hourly_pred, hourly_y = frame[flag].astype(bool).to_numpy(), frame[LABEL].to_numpy().astype(bool)
    eligible = pos[pos.onset > pos.first_hour]                      # onset observed after admission
    lead = eligible.lead[eligible.alerted]
    timing = {
        "eligible_septic_patients": int(len(eligible)),
        "alert_more_than_12h_before_reference": int((lead > 12).sum()),
        "alert_0_to_12h_before_reference": int(((lead > 0) & (lead <= 12)).sum()),
        "alert_0_to_3h_after_reference": int(((lead <= 0) & (lead >= -3)).sum()),
        "alert_more_than_3h_after_reference": int((lead < -3).sum()),
        "no_alert": int((~eligible.alerted).sum()),
        "lead_hours_median": float(lead.median()) if len(lead) else None,
        "lead_hours_iqr": [float(lead.quantile(0.25)), float(lead.quantile(0.75))] if len(lead) else None,
    }
    patient_days = t.hours.sum() / 24
    return dict(
        patients=int(len(t)), septic=int(len(pos)), alerted_patients=int(len(alerted)),
        patient_sensitivity=tp / len(pos), patient_specificity=1 - fp / len(neg),
        patient_ppv=tp / max(len(alerted), 1), number_needed_to_evaluate=len(alerted) / max(tp, 1),
        false_alert_patients=fp, alerts_per_100_patient_days=100 * len(alerted) / patient_days,
        false_alerts_per_100_negative_patient_hours=100 * fp / neg.hours.sum(),
        hourly_sensitivity=float(hourly_pred[hourly_y].mean()), hourly_specificity=float(1 - hourly_pred[~hourly_y].mean()),
        hourly_ppv=float(hourly_y[hourly_pred].mean()) if hourly_pred.any() else None,
        timing=timing)


def bootstrap(frame: pd.DataFrame, score: str, flag: str, reps: int = BOOT) -> dict:
    """Patient-level bootstrap (full size) for hourly AUROC, patient sensitivity / false-alert rate and
    utility. A resample is expressed as a count per patient and applied as weights, which gives the
    same statistics as concatenating the drawn patients without copying rows."""
    rng = np.random.default_rng(RNG_SEED)
    codes, ids = pd.factorize(frame[PID], sort=True)
    n = len(ids)
    comps = utility_components(per_patient(frame, flag))            # same sorted patient order
    t = patient_table(frame, flag)
    label, alerted = t.label.to_numpy() == 1, t.alerted.to_numpy().astype(float)
    y, s = frame[LABEL].to_numpy(), frame[score].to_numpy()
    aurocs, utils, sens, fars = [], [], [], []
    for _ in range(reps):
        counts = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        observed, best, inaction = counts @ comps
        utils.append((observed - inaction) / (best - inaction))
        sens.append(np.average(alerted[label], weights=counts[label]))
        fars.append(np.average(alerted[~label], weights=counts[~label]))
        aurocs.append(roc_auc_score(y, s, sample_weight=counts[codes]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return dict(reps=reps, utility=ci(utils), patient_sensitivity=ci(sens), false_alert_patient_rate=ci(fars),
                auroc_hourly=ci(aurocs))


def evaluate(frame: pd.DataFrame, score: str, threshold: float) -> dict:
    flag = f"{score}_alert"
    frame[flag] = (frame[score] >= threshold).astype(int)
    pulse = f"{score}_pulse"
    frame[pulse] = first_alert_pulse(frame, flag)
    pt = frame.groupby(PID)[score].max()
    labels_pt = frame.groupby(PID)[LABEL].max()
    return dict(
        threshold=float(threshold),
        auroc_hourly=float(roc_auc_score(frame[LABEL], frame[score])),
        auprc_hourly=float(average_precision_score(frame[LABEL], frame[score])),
        prevalence_hourly=float(frame[LABEL].mean()),
        auroc_patient_max=float(roc_auc_score(labels_pt, pt)),
        utility_official_hourly=normalized(utility_components(per_patient(frame, flag))),
        utility_first_alert_pulse=normalized(utility_components(per_patient(frame, pulse))),
        alerts=alert_metrics(frame, flag),
        bootstrap=bootstrap(frame, score, flag))


def subgroups(frame: pd.DataFrame, score: str, prob: str, threshold: float) -> dict:
    statics = frame.groupby(PID).agg(site=("site", "first"), age=("Age", "first"), sex=("Gender", "first"),
                                     unit1=("Unit1", "first"), unit2=("Unit2", "first"))
    unit = np.where(statics.unit1 == 1, "MICU", np.where(statics.unit2 == 1, "SICU", "unknown"))
    groups = {
        "hospital A": statics.site == "A", "hospital B": statics.site == "B",
        "age < 65": statics.age < 65, "age >= 65": statics.age >= 65,
        "female": statics.sex == 0, "male": statics.sex == 1,
        "MICU": pd.Series(unit == "MICU", index=statics.index), "SICU": pd.Series(unit == "SICU", index=statics.index),
        "unit unknown": pd.Series(unit == "unknown", index=statics.index),
    }
    out = {}
    for name, mask in groups.items():
        ids = statics.index[mask.to_numpy()]
        sub = frame[frame[PID].isin(ids)]
        if sub[LABEL].nunique() < 2:
            out[name] = dict(patients=int(len(ids)), note="only one outcome class")
            continue
        t = patient_table(sub.assign(_a=(sub[score] >= threshold).astype(int)), "_a")
        out[name] = dict(
            patients=int(len(ids)), septic_patients=int(t.label.sum()),
            auroc_hourly=float(roc_auc_score(sub[LABEL], sub[score])),
            auroc_patient_max=float(roc_auc_score(t.label, sub.groupby(PID)[score].max().loc[t.index])),
            mean_predicted_hourly=float(sub[prob].mean()), observed_hourly=float(sub[LABEL].mean()),
            patient_sensitivity=float(t.alerted[t.label == 1].mean()),
            false_alert_patient_rate=float(t.alerted[t.label == 0].mean()))
    return out


# ------------------------------------------------------------------ explanation audit
def explanation_audit(frame: pd.DataFrame, feats: pd.DataFrame, booster: xgb.Booster, names: list[str],
                      flag: str, raw_measured: pd.DataFrame, age_hours: pd.DataFrame) -> dict:
    """TreeSHAP at every first alert: context share, unmeasured share, staleness of drivers."""
    first = first_alert_pulse(frame, flag).astype(bool).to_numpy()
    rows = feats[first]
    contribs = booster.predict(xgb.DMatrix(rows.to_numpy(np.float64), feature_names=names), pred_contribs=True)[:, :-1]
    base_of = {}
    for name in names:
        match = feature_builder.feature_names  # noqa: F841 (documentation only)
        base = name.split("_")[0] if name not in MODEL_FEATURES else name
        base_of[name] = base if base in MODEL_FEATURES else None
    context_cols = [i for i, n in enumerate(names) if (base_of[n] or n) in CONTEXT]
    measured = raw_measured[first].reset_index(drop=True)
    ages = age_hours[first].reset_index(drop=True)
    pos = np.clip(contribs, 0, None)
    total = pos.sum(axis=1)
    context_share = pos[:, context_cols].sum(axis=1) / np.where(total > 0, total, 1)
    unmeasured = np.zeros_like(pos)
    for i, n in enumerate(names):
        base = base_of[n]
        if base is not None and base not in CONTEXT and base in measured.columns:
            unmeasured[:, i] = ~measured[base].to_numpy()
    unmeasured_share = (pos * unmeasured).sum(axis=1) / np.where(total > 0, total, 1)
    top = contribs.argmax(axis=1)
    top_is_context = np.isin(top, context_cols)
    top_is_unmeasured = unmeasured[np.arange(len(top)), top].astype(bool)
    # age of the strongest measured physiological driver
    phys_ages = []
    for r in range(len(rows)):
        order = np.argsort(-contribs[r])
        for i in order:
            base = base_of[names[i]]
            if contribs[r, i] <= 0:
                break
            if base and base not in CONTEXT and measured.at[r, base]:
                phys_ages.append(ages.at[r, base])
                break
    phys_ages = np.array(phys_ages, dtype=float)
    feature_rank = pd.Series(names)[pd.Series(top).value_counts().index[:8]].tolist()
    return dict(
        first_alerts=int(len(rows)),
        median_share_of_positive_push_from_admission_context=float(np.median(context_share)),
        alerts_where_context_is_the_largest_driver=float(top_is_context.mean()),
        median_share_from_never_measured_inputs=float(np.median(unmeasured_share)),
        alerts_where_an_unmeasured_input_is_the_largest_driver=float(top_is_unmeasured.mean()),
        strongest_measured_driver_age_hours_median=float(np.median(phys_ages)) if len(phys_ages) else None,
        strongest_measured_driver_older_than_12h=float((phys_ages > 12).mean()) if len(phys_ages) else None,
        most_frequent_largest_drivers=feature_rank)


def main() -> int:
    started = time.time()
    config = load_app_config()
    table = ds.load_training_table(load_dataset_adapter(config.dataset, config.root),
                                   config.root / "data_cache" / "physionet2019.parquet")
    table = table.sort_values([PID, HOUR], kind="mergesort").reset_index(drop=True)
    split = patient_level_split(table.groupby(PID)[LABEL].max().astype(int))
    is_test = table[PID].isin(split.test).to_numpy()
    is_train = table[PID].isin(split.train).to_numpy()
    log("building features for all patients")
    feats = feature_builder.build_features(table[list(MODEL_FEATURES)], table[PID])
    names = list(feats.columns)
    test = table[is_test].reset_index(drop=True)
    test_feats = feats[is_test].reset_index(drop=True)
    report = dict(created=time.strftime("%Y-%m-%d %H:%M"), test_patients=int(test[PID].nunique()),
                  test_rows=int(len(test)), models={})

    # ---- scores
    frozen = load_predictor(config.model, config.root, "xgb_frozen_v1")
    held = test[list(MODEL_FEATURES)].groupby(test[PID]).ffill().fillna(frozen.medians)
    test["v1"] = frozen.raw_scores(held[list(frozen.feature_names)])
    test["v1_p"] = frozen.calibrator.transform(test["v1"].to_numpy())
    v2 = load_predictor(config.model, config.root, "xgb_clinical_v2")
    strict = load_predictor(config.model, config.root, "xgb_clinical_v2_strict")
    test["v2"] = v2.raw_scores(test_feats[list(v2.feature_names)])
    test["v2_p"] = v2.calibrator.transform(test["v2"].to_numpy())
    test["sirs"] = (test_feats["SIRS_count"] >= 2).astype(float)
    noctx = load_predictor(config.model, config.root, "xgb_clinical_v2_noctx")
    test["noctx"] = noctx.raw_scores(test_feats[list(noctx.feature_names)])
    test["noctx_p"] = noctx.calibrator.transform(test["noctx"].to_numpy())

    log("utility check against the V1 project's official-evaluator run")
    test["v1_flag"] = (test["v1"] >= frozen.threshold).astype(int)
    check = normalized(utility_components(per_patient(test, "v1_flag")))
    report["utility_implementation_check"] = dict(reproduced=check, documented=V1_DOCUMENTED_UTILITY,
                                                  abs_difference=abs(check - V1_DOCUMENTED_UTILITY))
    log(f"  reproduced {check:.12f} vs documented {V1_DOCUMENTED_UTILITY:.12f}")

    for key, score, threshold in (("xgb_frozen_v1", "v1", frozen.threshold),
                                  ("xgb_clinical_v2", "v2", v2.threshold),
                                  ("xgb_clinical_v2_strict", "v2", strict.threshold),
                                  ("xgb_clinical_v2_noctx", "noctx", noctx.threshold),
                                  ("sirs_ge_2_baseline", "sirs", 0.5)):
        log(f"evaluating {key}")
        report["models"][key] = evaluate(test, score, threshold)

    log("decision curve and validation-selected utility thresholds")
    is_val = table[PID].isin(split.validation).to_numpy()
    val = table[is_val].reset_index(drop=True)
    val_feats = feats[is_val].reset_index(drop=True)
    val_held = val[list(MODEL_FEATURES)].groupby(val[PID]).ffill().fillna(frozen.medians)
    val_scores = {"v1": frozen.raw_scores(val_held[list(frozen.feature_names)]),
                  "v2": v2.raw_scores(val_feats[list(v2.feature_names)]),
                  "noctx": noctx.raw_scores(val_feats[list(noctx.feature_names)])}
    sensitivity = {}
    for key, score, shipped in (("xgb_frozen_v1", "v1", frozen.threshold), ("xgb_clinical_v2", "v2", v2.threshold),
                                ("xgb_clinical_v2_noctx", "noctx", noctx.threshold)):
        grid = np.unique(np.quantile(val_scores[score], np.linspace(0.5, 0.999, 400)))
        on_val = utility_curve(val, val_scores[score], grid)
        best = float(grid[int(np.argmax(on_val))])
        on_test = utility_curve(test, test[score].to_numpy(), np.array([shipped, best]))
        assert abs(on_test[0] - report["models"][key]["utility_official_hourly"]) < 1e-9
        sensitivity[key] = dict(shipped_threshold=float(shipped), test_utility_at_shipped=float(on_test[0]),
                                validation_best_threshold=best, validation_best_utility=float(on_val.max()),
                                test_utility_at_validation_best=float(on_test[1]))
    report["utility_at_validation_selected_threshold"] = sensitivity
    y = test[LABEL].to_numpy()
    points = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10)
    report["decision_curve_hourly"] = dict(
        note="hourly calibrated probability vs the hourly label; each hour treated as a decision",
        prevalence=float(y.mean()),
        models={"xgb_frozen_v1": decision_curve(y, test["v1_p"].to_numpy(), points),
                "xgb_clinical_v2": decision_curve(y, test["v2_p"].to_numpy(), points),
                "xgb_clinical_v2_noctx": decision_curve(y, test["noctx_p"].to_numpy(), points),
                "sirs_ge_2_baseline": decision_curve(y, test["sirs"].to_numpy(), points)})

    log("subgroups")
    report["subgroups"] = {"xgb_clinical_v2": subgroups(test, "v2", "v2_p", v2.threshold),
                           "xgb_frozen_v1": subgroups(test, "v1", "v1_p", frozen.threshold)}

    log("artifact probes")
    measured_any = table[list(MODEL_FEATURES)].notna()
    lab_cols = [c for c in MODEL_FEATURES if c not in ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
                                                        *CONTEXT)]
    intensity = measured_any[lab_cols].sum(axis=1).groupby(table[PID]).rolling(24, min_periods=1).sum()
    intensity = intensity.reset_index(level=0, drop=True).sort_index()
    test["lab_count_24h"] = intensity[is_test].to_numpy()
    probes = dict(
        auroc_icu_hour_alone=float(roc_auc_score(test[LABEL], test[HOUR])),
        auroc_lab_orders_last_24h_alone=float(roc_auc_score(test[LABEL], test["lab_count_24h"])),
    )
    log("ablation: v2 retrained on TRAIN without admission-context features")
    keep = [n for n in names if (n.split("_")[0] if n not in MODEL_FEATURES else n) not in CONTEXT]
    labels = table[LABEL].to_numpy()
    is_val = table[PID].isin(split.validation).to_numpy()
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=6, eta=0.05,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=10, reg_lambda=1.0, max_bin=256, seed=42)
    dtrain = xgb.DMatrix(feats.loc[is_train, keep], label=labels[is_train], feature_names=keep)
    dvalid = xgb.DMatrix(feats.loc[is_val, keep], label=labels[is_val], feature_names=keep)
    ablation = xgb.train(params, dtrain, 2000, evals=[(dvalid, "validation")], early_stopping_rounds=60, verbose_eval=False)
    ablation = ablation[: ablation.best_iteration + 1]
    test["v2_noctx"] = ablation.predict(xgb.DMatrix(test_feats[keep], feature_names=keep))
    probes["auroc_v2_without_context_features"] = float(roc_auc_score(test[LABEL], test["v2_noctx"]))
    probes["auprc_v2_without_context_features"] = float(average_precision_score(test[LABEL], test["v2_noctx"]))
    probes["context_features_removed"] = CONTEXT
    report["artifact_probes"] = probes

    log("explanation audit at first alerts")
    raw = test[list(MODEL_FEATURES)]
    ever = raw.notna().groupby(test[PID]).cummax()
    hour = test[HOUR]
    last_seen = pd.DataFrame({c: hour.where(raw[c].notna()).groupby(test[PID]).ffill() for c in MODEL_FEATURES})
    ages = pd.DataFrame({c: hour - last_seen[c] for c in MODEL_FEATURES})
    test["v2_flag"] = (test["v2"] >= v2.threshold).astype(int)
    report["explanation_audit"] = {
        "xgb_clinical_v2": explanation_audit(test, test_feats[list(v2.feature_names)], v2.booster,
                                             list(v2.feature_names), "v2_flag", ever, ages),
        "xgb_frozen_v1": explanation_audit(test, held[list(frozen.feature_names)], frozen.booster,
                                           list(frozen.feature_names), "v1_flag", ever, ages),
    }
    report["runtime_seconds"] = round(time.time() - started, 1)
    out = config.root / "artifacts" / "benchmark_report.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
