"""qSOFA with three-valued logic.

Seymour CW, et al. JAMA 2016;315(8):762-74. Respiratory rate >= 22 /min, systolic
blood pressure <= 100 mmHg, altered mentation (GCS < 15). One point each.

SSC 2026 Recommendation 4 advises against qSOFA as the *single* screening tool
because of low sensitivity; a positive qSOFA should still alert the clinician.
It is shown here beside SIRS, never instead of it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from .bedside import EMPTY, BedsideAssessment
from .thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds
from .variables import clean_number

COMPONENT_LABEL_TH = {
    "respiratory_rate": "หายใจ ≥22 /นาที",
    "systolic_bp": "SBP ≤100 mmHg",
    "mentation": "ระดับความรู้สึกตัวเปลี่ยน (GCS <15)",
}


@dataclass(frozen=True)
class QsofaResult:
    components: dict
    score_lower: int
    score_upper: int
    decision: str            # MET / NOT_MET / UNKNOWN

    @property
    def total(self) -> Optional[int]:
        return self.score_lower if self.score_lower == self.score_upper else None

    def to_dict(self) -> dict:
        return dict(components=dict(self.components), score_lower=self.score_lower,
                    score_upper=self.score_upper, decision=self.decision, total=self.total)


def evaluate(values: Mapping, bedside: BedsideAssessment = EMPTY,
             thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS) -> QsofaResult:
    resp = clean_number(values.get("Resp"))
    sbp = clean_number(values.get("SBP"))
    gcs = clean_number(values.get("GCS"))
    mentation = bedside.mentation_altered
    if mentation is None and gcs is not None:
        mentation = gcs < thresholds.qsofa_gcs
    components = {
        "respiratory_rate": None if resp is None else resp >= thresholds.qsofa_rr,
        "systolic_bp": None if sbp is None else sbp <= thresholds.qsofa_sbp,
        "mentation": mentation,
    }
    lower = sum(1 for v in components.values() if v is True)
    upper = lower + sum(1 for v in components.values() if v is None)
    if lower >= thresholds.qsofa_required:
        decision = "MET"
    elif upper < thresholds.qsofa_required:
        decision = "NOT_MET"
    else:
        decision = "UNKNOWN"
    return QsofaResult(components, lower, upper, decision)
