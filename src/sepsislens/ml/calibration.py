"""Probability calibration: turn a raw model score into a calibrated risk.

A raw classifier score orders patients but is not a probability a clinician can read.
A calibrator maps score -> observed event rate, fitted ONLY on validation patients
(never on training patients, whose scores are optimistic, and never on test patients).

Two standard methods:
  Platt scaling       logistic regression on the logit of the score (Platt 1999).
                      Two parameters, smooth, stable with few positives.
  Isotonic regression monotone step function (Zadrozny & Elkan 2002).
                      More flexible, needs more data, can overfit small validation sets.

What the calibrated number means here: the probability that the PhysioNet 2019
`SepsisLabel` is positive for THIS HOUR (the label turns on 6 hours before the
challenge's sepsis reference time), in a population like the calibration set. It is
not a diagnosis and it does not transfer to another hospital without recalibration.

Calibrators are plain JSON so they can be hashed, diffed and audited.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

EPS = 1e-6


class CalibrationError(ValueError):
    pass


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=np.float64), EPS, 1 - EPS)
    return np.log(clipped / (1 - clipped))


def _check(scores, labels=None) -> tuple[np.ndarray, Optional[np.ndarray]]:
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.size == 0 or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise CalibrationError("Scores must be finite numbers within [0, 1]")
    if labels is None:
        return scores, None
    labels = np.asarray(labels, dtype=np.float64).ravel()
    if labels.shape != scores.shape or not np.isin(labels, (0.0, 1.0)).all():
        raise CalibrationError("Labels must be 0/1 and match the scores")
    if labels.min() == labels.max():
        raise CalibrationError("Calibration needs both outcome classes")
    return scores, labels


@dataclass(frozen=True)
class Calibrator:
    method: str                    # "platt" or "isotonic"
    params: Mapping
    provenance: Mapping            # fitted_on, n_rows, n_patients, n_positive_rows, model_fingerprint, created

    @property
    def status(self) -> str:
        return f"{self.method}_validation"

    def transform(self, scores) -> np.ndarray:
        scores, _ = _check(scores)
        if self.method == "platt":
            z = self.params["slope"] * _logit(scores) + self.params["intercept"]
            return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))     # clip: no overflow, same values
        if self.method == "isotonic":
            return np.interp(scores, self.params["x"], self.params["y"])
        raise CalibrationError(f"Unknown calibration method: {self.method}")

    def to_json(self) -> str:
        return json.dumps(dict(method=self.method, params=dict(self.params), provenance=dict(self.provenance)),
                          indent=2, ensure_ascii=False) + "\n"

    def save(self, path: Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Calibrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        calibrator = cls(data["method"], data["params"], data.get("provenance", {}))
        if calibrator.method == "platt":
            if not all(math.isfinite(float(calibrator.params[k])) for k in ("slope", "intercept")):
                raise CalibrationError("Platt parameters must be finite")
            if calibrator.params["slope"] <= 0:
                raise CalibrationError("Platt slope must be positive: calibration may not reverse the ranking")
        elif calibrator.method == "isotonic":
            x, y = np.asarray(calibrator.params["x"]), np.asarray(calibrator.params["y"])
            if x.size < 2 or x.shape != y.shape or (np.diff(x) <= 0).any() or (np.diff(y) < 0).any():
                raise CalibrationError("Isotonic knots must be strictly increasing in x and non-decreasing in y")
        else:
            raise CalibrationError(f"Unknown calibration method: {calibrator.method}")
        return calibrator


def fit_platt(scores, labels, provenance: Optional[Mapping] = None) -> Calibrator:
    """Unregularised logistic fit of the label on logit(score) by Newton's method."""
    scores, labels = _check(scores, labels)
    x = _logit(scores)
    slope, intercept = 1.0, 0.0
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(slope * x + intercept, -500, 500)))
        w = np.clip(p * (1 - p), 1e-12, None)
        g_slope, g_intercept = np.sum((p - labels) * x), np.sum(p - labels)
        h_ss, h_si, h_ii = np.sum(w * x * x), np.sum(w * x), np.sum(w)
        det = h_ss * h_ii - h_si * h_si
        if det <= 0:
            break
        step_slope = (h_ii * g_slope - h_si * g_intercept) / det
        step_intercept = (h_ss * g_intercept - h_si * g_slope) / det
        slope, intercept = slope - step_slope, intercept - step_intercept
        if abs(step_slope) + abs(step_intercept) < 1e-10:
            break
    if not (math.isfinite(slope) and math.isfinite(intercept)) or slope <= 0:
        raise CalibrationError("Platt scaling did not converge to a monotone mapping")
    return Calibrator("platt", dict(slope=float(slope), intercept=float(intercept)), dict(provenance or {}))


def fit_isotonic(scores, labels, provenance: Optional[Mapping] = None) -> Calibrator:
    from sklearn.isotonic import IsotonicRegression
    scores, labels = _check(scores, labels)
    model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(scores, labels)
    x, y = np.asarray(model.X_thresholds_, float), np.asarray(model.y_thresholds_, float)
    keep = np.concatenate(([True], np.diff(x) > 0))
    x, y = x[keep], y[keep]
    if x[0] > 0:
        x, y = np.insert(x, 0, 0.0), np.insert(y, 0, y[0])
    if x[-1] < 1:
        x, y = np.append(x, 1.0), np.append(y, y[-1])
    return Calibrator("isotonic", dict(x=x.tolist(), y=y.tolist()), dict(provenance or {}))


def brier_score(probabilities, labels) -> float:
    p, y = _check(probabilities, labels)
    return float(np.mean((p - y) ** 2))


def reliability_table(probabilities, labels, bins: int = 10) -> list[dict]:
    """Equal-count bins of predicted probability with the observed event rate in each."""
    p, y = _check(probabilities, labels)
    order = np.argsort(p, kind="mergesort")
    rows = []
    for chunk in np.array_split(order, bins):
        if chunk.size:
            rows.append(dict(n=int(chunk.size), mean_predicted=float(p[chunk].mean()),
                             observed_rate=float(y[chunk].mean())))
    return rows


def expected_calibration_error(probabilities, labels, bins: int = 10) -> float:
    table = reliability_table(probabilities, labels, bins)
    total = sum(row["n"] for row in table)
    return float(sum(row["n"] / total * abs(row["mean_predicted"] - row["observed_rate"]) for row in table))
