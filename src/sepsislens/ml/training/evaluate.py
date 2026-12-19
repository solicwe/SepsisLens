"""Alert-level evaluation and threshold selection under a false-alarm budget.

Alert policy being evaluated: ONE alert per admission, raised the first hour the score
reaches the threshold. Everything here is computed from two numbers per patient:

    M  the highest score anywhere in the record        (does the patient ever alert?)
    E  the highest score up to the first positive label (does the alert come in time?)

Definitions (identical to the V1 selector so results are comparable):
  false alert          a patient with no positive label whose M reaches the threshold
  budget               100 x false alerts / total observed hours of label-negative patients
  early detection      a label-positive patient whose E reaches the threshold, i.e. the
                       alert is raised at or before the first positive label hour
  any-time detection   a label-positive patient whose M reaches the threshold

The PhysioNet label turns positive 6 hours before the challenge's sepsis reference
time, so "at or before the first positive label" means at least about 6 hours before
that reference. It is a label-derived benchmark, not a verified clinical onset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import dataset as ds
from ..calibration import brier_score, expected_calibration_error, reliability_table

HOUR, LABEL = "ICULOS", "SepsisLabel"
LABEL_SHIFT_HOURS = 6


def patient_summary(rows: pd.DataFrame, score_column: str = "score") -> pd.DataFrame:
    """One row per patient: label, hours, M, E, first positive-label hour."""
    rows = rows.sort_values([ds.PATIENT, HOUR], kind="mergesort")
    grouped = rows.groupby(ds.PATIENT, sort=True)
    positive_seen = grouped[LABEL].cummax()
    before_or_at_onset = (positive_seen == 0) | ((rows[LABEL] == 1) & (grouped[LABEL].cumsum() == 1))
    onset_hour = rows[HOUR].where(rows[LABEL] == 1).groupby(rows[ds.PATIENT]).min()
    summary = pd.DataFrame({
        "label": grouped[LABEL].max().astype(int),
        "hours": grouped.size(),
        "first_hour": grouped[HOUR].min(),
        "last_hour": grouped[HOUR].max(),
        "M": grouped[score_column].max(),
        "E": rows[score_column].where(before_or_at_onset).groupby(rows[ds.PATIENT]).max(),
    })
    summary["onset_hour"] = onset_hour
    return summary


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    early_detected: int
    false_alert_patients: int
    budget_used: float
    candidates: int
    feasible: int

    def to_dict(self) -> dict:
        return dict(threshold=self.threshold, early_detected=self.early_detected,
                    false_alert_patients=self.false_alert_patients, budget_used=self.budget_used,
                    candidates=self.candidates, feasible=self.feasible)


def select_threshold(summary: pd.DataFrame, budget: float) -> ThresholdChoice:
    """Highest early-detection count within the budget; ties -> fewest false alerts -> highest threshold."""
    positives, negatives = summary[summary.label == 1], summary[summary.label == 0]
    negative_hours = float(negatives.hours.sum())
    if positives.empty or negatives.empty or negative_hours <= 0:
        raise ValueError("Threshold selection needs both positive and negative patients")
    top = float(summary.M.max())
    candidates = np.unique(np.concatenate([
        negatives.M.to_numpy(), positives.E.to_numpy(), positives.M.to_numpy(),
        [0.0, 0.5, 1.0, np.nextafter(top, np.inf)]]))
    candidates = candidates[np.isfinite(candidates)]
    negative_m = np.sort(negatives.M.to_numpy())
    positive_e = np.sort(positives.E.to_numpy())
    false_alerts = len(negative_m) - np.searchsorted(negative_m, candidates, side="left")
    early = len(positive_e) - np.searchsorted(positive_e, candidates, side="left")
    used = 100.0 * false_alerts / negative_hours
    feasible = used <= budget
    if not feasible.any():
        raise ValueError("No threshold satisfies the false-alarm budget")
    order = np.lexsort((-candidates, false_alerts, -early))          # last key is primary
    best = next(i for i in order if feasible[i])
    return ThresholdChoice(float(candidates[best]), int(early[best]), int(false_alerts[best]),
                           float(used[best]), int(len(candidates)), int(feasible.sum()))


def alert_metrics(rows: pd.DataFrame, threshold: float, score_column: str = "score") -> dict:
    """Patient-level alert performance at a fixed threshold."""
    summary = patient_summary(rows, score_column)
    positives, negatives = summary[summary.label == 1], summary[summary.label == 0]
    alerted = summary.M >= threshold
    crossing = rows[rows[score_column] >= threshold].groupby(ds.PATIENT)[HOUR].min()
    summary["first_alert_hour"] = crossing
    detected = positives[alerted.loc[positives.index]]
    early = positives[positives.E >= threshold]
    # Lead time against the challenge reference (first positive label + 6 h). Patients whose
    # label is already positive on the first row are left out: their onset is not observed.
    eligible = positives[positives.onset_hour > positives.first_hour]
    eligible_detected = eligible[eligible.M >= threshold]
    lead = (eligible_detected.onset_hour + LABEL_SHIFT_HOURS
            - summary.loc[eligible_detected.index, "first_alert_hour"])
    negative_hours = float(negatives.hours.sum())
    false_alerts = int(alerted.loc[negatives.index].sum())
    return dict(
        threshold=float(threshold), patients=int(len(summary)),
        positive_patients=int(len(positives)), negative_patients=int(len(negatives)),
        patient_sensitivity_any_time=_rate(len(detected), len(positives)),
        patient_early_detection_rate=_rate(len(early), len(positives)),
        false_alert_patients=false_alerts,
        false_alert_patient_rate=_rate(false_alerts, len(negatives)),
        false_alerts_per_100_negative_patient_hours=100.0 * false_alerts / negative_hours if negative_hours else None,
        negative_patient_hours=negative_hours,
        lead_time_eligible_patients=int(len(eligible)), lead_time_detected_patients=int(len(lead)),
        lead_time_hours_median=_stat(lead, np.median), lead_time_hours_mean=_stat(lead, np.mean),
        lead_time_hours_p25=_stat(lead, lambda x: np.percentile(x, 25)),
        lead_time_hours_p75=_stat(lead, lambda x: np.percentile(x, 75)),
        alerts_before_reference=int((lead > 0).sum()),
        alerts_within_12h_before_reference=int(((lead > 0) & (lead <= 12)).sum()),
    )


def discrimination_metrics(rows: pd.DataFrame, score_column: str = "score") -> dict:
    labels, scores = rows[LABEL].to_numpy(), rows[score_column].to_numpy()
    summary = patient_summary(rows, score_column)
    return dict(
        rows=int(len(rows)), positive_rows=int(labels.sum()), prevalence_rows=float(labels.mean()),
        auroc_hourly=float(roc_auc_score(labels, scores)),
        auprc_hourly=float(average_precision_score(labels, scores)),
        auroc_patient_max_score=float(roc_auc_score(summary.label, summary.M)),
        auprc_patient_max_score=float(average_precision_score(summary.label, summary.M)),
    )


def calibration_metrics(rows: pd.DataFrame, probability_column: str) -> dict:
    labels, probabilities = rows[LABEL].to_numpy(), rows[probability_column].to_numpy()
    return dict(brier=brier_score(probabilities, labels),
                ece_10_bins=expected_calibration_error(probabilities, labels),
                mean_predicted=float(probabilities.mean()), observed_rate=float(labels.mean()),
                reliability=reliability_table(probabilities, labels))


def paired_bootstrap(summary_a: pd.DataFrame, summary_b: pd.DataFrame, threshold_a: float,
                     threshold_b: float, iterations: int = 1000, seed: int = 42) -> dict:
    """Patient-level paired bootstrap of (model B - model A) on the same patients.

    Both summaries come from `patient_summary` on the same split. Each resample draws
    patients with replacement and recomputes every metric, numerator and denominator.
    Returns the observed difference and its 2.5th-97.5th percentile interval.
    """
    if not summary_a.index.equals(summary_b.index):
        raise ValueError("Paired bootstrap needs the same patients in the same order")
    label = summary_a.label.to_numpy()
    arrays = dict(
        any_a=(summary_a.M >= threshold_a).to_numpy(), any_b=(summary_b.M >= threshold_b).to_numpy(),
        early_a=(summary_a.E >= threshold_a).to_numpy(), early_b=(summary_b.E >= threshold_b).to_numpy(),
        m_a=summary_a.M.to_numpy(), m_b=summary_b.M.to_numpy())

    def metrics(index) -> dict:
        y = label[index]
        positive, negative = y == 1, y == 0
        if not positive.any() or not negative.any():
            return {}
        pick = {k: v[index] for k, v in arrays.items()}
        return dict(
            patient_sensitivity_any_time=pick["any_b"][positive].mean() - pick["any_a"][positive].mean(),
            patient_early_detection_rate=pick["early_b"][positive].mean() - pick["early_a"][positive].mean(),
            false_alert_patient_rate=pick["any_b"][negative].mean() - pick["any_a"][negative].mean(),
            auroc_patient_max_score=roc_auc_score(y, pick["m_b"]) - roc_auc_score(y, pick["m_a"]))

    observed = metrics(np.arange(len(label)))
    rng = np.random.default_rng(seed)
    draws = [metrics(rng.integers(0, len(label), len(label))) for _ in range(iterations)]
    draws = [d for d in draws if d]
    result = {}
    for name, value in observed.items():
        sample = np.array([d[name] for d in draws])
        result[name] = dict(difference=float(value), ci95_low=float(np.percentile(sample, 2.5)),
                            ci95_high=float(np.percentile(sample, 97.5)))
    return dict(iterations=len(draws), seed=seed, direction="model B minus model A", metrics=result)


def _rate(numerator: int, denominator: int):
    return float(numerator) / denominator if denominator else None


def _stat(values: pd.Series, function):
    return float(function(values.to_numpy())) if len(values) else None
