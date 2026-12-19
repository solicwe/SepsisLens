"""Alert tiers shown on the monitor.

The tier is a transparent rule over the AI score and the published bedside screens.
It is a project policy for prioritising attention, not a validated diagnostic rule,
and every switch below can be changed in `configs/alert_policy.yaml`.

Colours follow the IEC 60601-1-8 alarm-priority convention (high = red,
medium = yellow, low = cyan). This software is not a certified alarm system.

  CRITICAL  hypoperfusion physiology (MAP <65, SBP <90 or lactate >=4) together with a
            positive sepsis screen. Wording: "possible septic shock", never a diagnosis.
  WARNING   the AI score is at or above its threshold, an AI alert is waiting for
            acknowledgement, or the clinician suspects infection and known SOFA >= 2.
  WATCH     SIRS >= 2, qSOFA >= 2, known SOFA >= 2, any bedside symptom, or
            hypoperfusion without a positive screen.
  NORMAL    none of the above. Says nothing about data quality: see data status.

V3 additions after the red-team audit (project policy, awaiting clinical sign-off; every
number is a switch in `configs/alert_policy.yaml`):
  * a MAP that disagrees with the SBP/DBP of the same hour does not make the tier CRITICAL
    on its own; it raises a WARNING to confirm the pressure first
  * CRITICAL is held for `critical_hold_hours` after the last hour that met it, so the
    tier does not flap as MAP crosses 65 from hour to hour (shown as "held")
  * `ai_in_tier = false` runs the AI silently (silent-mode studies): scores and alerts are
    stored but never move the tier
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from enum import IntEnum
from typing import Optional

from .bedside import EMPTY, FLAG_LABEL_TH, BedsideAssessment
from .pillars import PillarAssessment
from .qsofa import QsofaResult
from .sirs import SirsResult
from .sofa import SofaResult


class Tier(IntEnum):
    NORMAL = 0
    WATCH = 1
    WARNING = 2
    CRITICAL = 3


TIER_LABEL_TH = {
    Tier.NORMAL: "ปกติ",
    Tier.WATCH: "เฝ้าระวัง",
    Tier.WARNING: "เตือน Sepsis ระยะเริ่มต้น",
    Tier.CRITICAL: "วิกฤต: สงสัย Septic shock",
}
TIER_PRIORITY = {Tier.NORMAL: "none", Tier.WATCH: "low", Tier.WARNING: "medium", Tier.CRITICAL: "high"}
ACK_REASON_TH = {"assessed": "ประเมินแล้ว เฝ้าดูต่อ", "treating": "เริ่มรักษาแบบ sepsis แล้ว",
                 "not_sepsis": "ไม่ใช่ sepsis ตอนนี้", "legacy": "รับทราบ (ก่อนมีการระบุเหตุผล)"}
SYMPTOM_FLAGS = ("altered_mental_status", "dyspnea", "clinical_worsening", "oliguria",
                 "cxr_abnormal", "mottled_skin")


@dataclass(frozen=True)
class AlertPolicy:
    watch_on_sirs: bool = True
    watch_on_qsofa: bool = True
    watch_on_sofa: bool = True
    watch_on_bedside: bool = True
    warning_on_sepsis3_screen: bool = True
    critical_requires_screen: bool = True
    map_consistency_check: bool = True
    ai_in_tier: bool = True
    critical_hold_hours: int = 2          # keep CRITICAL this many hours after it was last met
    alert_expire_hours: int = 6           # an unacknowledged alert stops holding the tier after this
                                          # many consecutive hours without its trigger
    rearm_hours: int = 6                  # after an alert is closed, a new one needs this many hours
                                          # without the trigger first
    snooze_hours: int = 12                # "not sepsis now": no new AI alert for this many hours

    @classmethod
    def from_mapping(cls, values: Optional[dict]) -> "AlertPolicy":
        values = dict(values or {})
        defaults = {f.name: f.default for f in fields(cls)}
        unknown = set(values) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown alert policy keys: {sorted(unknown)}")
        for name, value in values.items():
            if isinstance(defaults[name], bool):
                if not isinstance(value, bool):
                    raise ValueError("Alert policy switches must be true or false")
            elif isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 72:
                raise ValueError(f"{name} must be a whole number of hours between 0 and 72")
        return cls(**values)


@dataclass(frozen=True)
class TierDecision:
    tier: Tier
    reasons: tuple[str, ...]
    screen_positive: bool
    hypoperfusion: bool
    sepsis3_screen: bool
    held: bool = False                 # CRITICAL kept from an earlier hour (hysteresis), not met now

    @property
    def label_th(self) -> str:
        return TIER_LABEL_TH[self.tier]

    @property
    def critical_met(self) -> bool:
        """CRITICAL by this hour's own data (what the hold rule looks back for)."""
        return self.tier is Tier.CRITICAL and not self.held

    def to_dict(self) -> dict:
        return dict(tier=self.tier.name, label_th=self.label_th, reasons=list(self.reasons),
                    screen_positive=self.screen_positive, hypoperfusion=self.hypoperfusion,
                    sepsis3_screen=self.sepsis3_screen, priority=TIER_PRIORITY[self.tier], held=self.held)


def decide(*, ai_above_threshold: Optional[bool], ai_alert_active: bool, sirs: SirsResult,
           qsofa: QsofaResult, sofa: SofaResult, pillars: PillarAssessment,
           bedside: BedsideAssessment = EMPTY, policy: AlertPolicy = AlertPolicy(),
           critical_recently: Optional[int] = None) -> TierDecision:
    """`critical_recently`: the latest earlier hour (inside the hold window) whose own data met CRITICAL."""
    if not policy.ai_in_tier:
        ai_above_threshold, ai_alert_active = None, False
    ai_positive = bool(ai_above_threshold) or ai_alert_active
    infection = bedside.suspected_infection is True
    sepsis3 = infection and sofa.at_least_two
    screen_positive = (ai_positive or sirs.decision == "MET" or qsofa.decision == "MET" or infection)
    hypoperfusion = pillars.hypoperfusion
    unconfirmed = policy.map_consistency_check and pillars.hypotension_unconfirmed

    critical, warning, watch = [], [], []
    if hypoperfusion and (screen_positive or not policy.critical_requires_screen):
        if pillars.has("hypotension") and not unconfirmed:
            critical.append("ความดันโลหิตต่ำ (MAP <65 หรือ SBP <90)")
        if pillars.has("lactate_high"):
            critical.append("Lactate ≥4 mmol/L")
    if unconfirmed:
        warning.append("MAP ต่ำแต่ขัดกับ SBP/DBP: ยืนยันค่าความดันก่อน")
    if ai_above_threshold:
        warning.append("คะแนน AI ถึงหรือเกินเกณฑ์แจ้งเตือน")
    elif ai_alert_active:
        warning.append("มีการแจ้งเตือน AI ที่ยังไม่ได้รับทราบ")
    if sepsis3 and policy.warning_on_sepsis3_screen:
        warning.append("สงสัยการติดเชื้อ ร่วมกับ SOFA ที่ทราบ ≥2")
    if policy.watch_on_sirs and sirs.decision == "MET":
        watch.append(f"SIRS {sirs.score_lower}/4")
    if policy.watch_on_qsofa and qsofa.decision == "MET":
        watch.append(f"qSOFA {qsofa.score_lower}/3")
    if policy.watch_on_sofa and sofa.at_least_two:
        watch.append(f"SOFA ที่ทราบ ≥{sofa.total_known}")
    if policy.watch_on_bedside:
        watch.extend(FLAG_LABEL_TH[name] for name in SYMPTOM_FLAGS if bedside.flag(name) is True)
    if hypoperfusion and not critical:
        watch.append("ความดันต่ำหรือ lactate สูง โดยยังไม่มีผลคัดกรอง sepsis เป็นบวก")

    held = False
    if not critical and critical_recently is not None and policy.critical_hold_hours > 0:
        held = True
        critical.append(f"เพิ่งเข้าเกณฑ์วิกฤตเมื่อ ICU ชม.ที่ {critical_recently}: "
                        f"คงระดับวิกฤตไว้ {policy.critical_hold_hours} ชม. หลังพ้นเกณฑ์")
    if critical:
        tier, reasons = Tier.CRITICAL, critical + warning + watch
    elif warning:
        tier, reasons = Tier.WARNING, warning + watch
    elif watch:
        tier, reasons = Tier.WATCH, watch
    else:
        tier, reasons = Tier.NORMAL, []
    return TierDecision(tier, tuple(reasons), screen_positive, hypoperfusion, sepsis3, held)
