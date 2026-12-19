"""One call that turns a patient's revealed history into the full clinical assessment."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

from . import alert_policy, pillars as pillar_rules, qsofa as qsofa_rules, sirs as sirs_rules, sofa as sofa_rules
from .alert_policy import AlertPolicy, TierDecision
from .bedside import EMPTY, BedsideAssessment
from .care import EMPTY_CARE, CareState
from .oxygenation import OxygenationLow, worst_oxygenation
from .picture import Reading, build_picture, last_measured, values_of
from .thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds


@dataclass(frozen=True)
class ClinicalAssessment:
    hour: int
    picture: Mapping[str, Reading]          # still-valid measurements
    last_seen: Mapping[str, Reading]        # latest measurement of anything, any age
    bedside: BedsideAssessment
    sirs: sirs_rules.SirsResult
    qsofa: qsofa_rules.QsofaResult
    sofa: sofa_rules.SofaResult
    pillars: pillar_rules.PillarAssessment
    tier: TierDecision
    care: CareState = field(default=EMPTY_CARE)
    resuscitation_start: Optional[int] = None   # time zero, else the first hour that met CRITICAL
    worst_pf: Optional[OxygenationLow] = None    # lowest PaO2/FiO2 in the last 24 h
    worst_sf: Optional[OxygenationLow] = None    # lowest SpO2/FiO2 in the last 24 h

    def value(self, name: str) -> Optional[float]:
        reading = self.picture.get(name)
        return None if reading is None else reading.value

    def to_dict(self) -> dict:
        return dict(hour=self.hour, bedside=self.bedside.to_dict(), sirs=self.sirs.to_dict(),
                    qsofa=self.qsofa.to_dict(), sofa=self.sofa.to_dict(),
                    pillars=self.pillars.to_dict(), tier=self.tier.to_dict(),
                    care=[e.to_dict() for e in self.care.events])


def assess_picture(picture: Mapping[str, Reading], last_seen: Mapping[str, Reading], current_hour: int, *,
                   bedside: BedsideAssessment = EMPTY,
                   ai_above_threshold: Optional[bool] = None,
                   ai_alert_active: bool = False,
                   thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS,
                   policy: AlertPolicy = AlertPolicy(),
                   care: CareState = EMPTY_CARE,
                   critical_recently: Optional[int] = None,
                   resuscitation_start: Optional[int] = None,
                   oxygenation: tuple = (None, None)) -> ClinicalAssessment:
    """Assess from an already-built clinical picture (see `domain.picture`)."""
    values = values_of(picture)
    if bedside.gcs is not None:
        values["GCS"] = bedside.gcs
    sirs = sirs_rules.evaluate(values, thresholds)
    qsofa = qsofa_rules.evaluate(values, bedside, thresholds)
    sofa = sofa_rules.evaluate(values, bedside, thresholds)
    pillars = pillar_rules.assess(picture, bedside, thresholds, sofa,
                                  check_map_consistency=policy.map_consistency_check)
    tier = alert_policy.decide(ai_above_threshold=ai_above_threshold, ai_alert_active=ai_alert_active,
                               sirs=sirs, qsofa=qsofa, sofa=sofa, pillars=pillars,
                               bedside=bedside, policy=policy, critical_recently=critical_recently)
    start = care.time_zero if care.time_zero is not None else resuscitation_start
    return ClinicalAssessment(int(current_hour), picture, last_seen, bedside, sirs, qsofa, sofa, pillars, tier, care,
                              start, oxygenation[0], oxygenation[1])


def assess_patient(rows: Iterable[Mapping], current_hour: int, **options) -> ClinicalAssessment:
    """Assess one patient at `current_hour` from rows revealed so far.

    Rows after `current_hour` are ignored, so passing a full record cannot leak the future.
    Options are those of `assess_picture`.
    """
    rows = list(rows)
    options.setdefault("oxygenation", worst_oxygenation(rows, current_hour))
    return assess_picture(build_picture(rows, current_hour), last_measured(rows, current_hour),
                          current_hour, **options)
