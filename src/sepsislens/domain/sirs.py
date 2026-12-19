"""Adult SIRS with three-valued logic.

Bone RC, et al. Chest 1992;101(6):1644-55, doi:10.1378/chest.101.6.1644.
SIRS screens for systemic inflammation; it is not a sepsis diagnosis.
WBC unit is 10^3/uL.

A missing input can never make a criterion negative. For a criterion with two
alternatives (respiratory rate OR PaCO2; WBC OR bands), one positive alternative
is enough to meet it, but a negative needs every alternative to be known.
Normal WBC with unmeasured bands is therefore UNKNOWN, not "not met".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Optional

from .thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds
from .variables import clean_number

POLICY = "SIRS_VALIDITY_WINDOW_V2"
FIELDS = ("Temp", "HR", "Resp", "PaCO2", "WBC", "Bands")
COMPONENTS = ("temperature", "heart_rate", "respiration", "leukocytes")
COMPONENT_LABEL_TH = {
    "temperature": "อุณหภูมิ >38 หรือ <36 °C",
    "heart_rate": "ชีพจร >90 /นาที",
    "respiration": "หายใจ >20 /นาที หรือ PaCO₂ <32 mmHg",
    "leukocytes": "WBC >12 หรือ <4 ×10³/µL หรือ band >10%",
}

MET, NOT_MET, UNKNOWN = "MET", "NOT_MET", "UNKNOWN"


def tri_or(*parts: Optional[bool]) -> Optional[bool]:
    if any(p is True for p in parts):
        return True
    return None if any(p is None for p in parts) else False


@dataclass(frozen=True)
class SirsResult:
    policy: str
    values: dict
    components: dict
    score_lower: int
    score_upper: int
    decision: str
    missing_fields: tuple
    invalid_fields: tuple
    unresolved_components: tuple

    @property
    def total(self) -> Optional[int]:
        return self.score_lower if not self.unresolved_components else None

    @property
    def complete(self) -> bool:
        return not self.unresolved_components

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(total=self.total, complete=self.complete)
        for key in ("missing_fields", "invalid_fields", "unresolved_components"):
            data[key] = list(data[key])
        return data


def evaluate(observation: Mapping, thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS) -> SirsResult:
    values: dict[str, Optional[float]] = {}
    invalid: list[str] = []
    for name in FIELDS:
        value = clean_number(observation.get(name))
        if value is not None and (value < 0 or (name == "Bands" and value > 100)):
            invalid.append(name)
            value = None
        values[name] = value

    def check(name, rule) -> Optional[bool]:
        return None if values[name] is None else bool(rule(values[name]))

    t = thresholds
    components = {
        "temperature": check("Temp", lambda v: v > t.sirs_temp_high or v < t.sirs_temp_low),
        "heart_rate": check("HR", lambda v: v > t.sirs_hr),
        "respiration": tri_or(check("Resp", lambda v: v > t.sirs_rr),
                              check("PaCO2", lambda v: v < t.sirs_paco2)),
        "leukocytes": tri_or(check("WBC", lambda v: v > t.sirs_wbc_high or v < t.sirs_wbc_low),
                             check("Bands", lambda v: v > t.sirs_bands)),
    }
    lower = sum(1 for v in components.values() if v is True)
    unknown = tuple(k for k, v in components.items() if v is None)
    upper = lower + len(unknown)
    if lower >= t.sirs_required:
        decision = MET
    elif upper < t.sirs_required:
        decision = NOT_MET
    else:
        decision = UNKNOWN
    return SirsResult(
        policy=POLICY, values=values, components=components,
        score_lower=lower, score_upper=upper, decision=decision,
        missing_fields=tuple(k for k, v in values.items() if v is None),
        invalid_fields=tuple(invalid), unresolved_components=unknown,
    )
