"""The three-pillar bedside assessment the consulting intensivist described.

  Pillar 1  symptoms and neurological status      (entered at the bedside)
  Pillar 2  physical examination and vital signs  (monitor data)
  Pillar 3  laboratory and organ dysfunction      (lab data, SOFA organs, imaging tick)

Every finding names the published criterion it comes from. Findings are listed,
never weighted or summed into a new score: no validated weighting exists for this
combination, so inventing one would be an unvalidated diagnostic claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional

from . import sofa as sofa_rules
from .bedside import EMPTY, FLAG_LABEL_TH, BedsideAssessment
from .picture import Reading
from .thresholds import DEFAULT_THRESHOLDS, SOURCES, ClinicalThresholds
from .variables import Pillar


class Status(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    ABNORMAL = "abnormal"
    CRITICAL = "critical"


@dataclass(frozen=True)
class Finding:
    code: str
    pillar: Pillar
    label_th: str
    status: Status
    detail: str = ""
    source: str = ""
    severity: Severity = Severity.ABNORMAL
    age_hours: Optional[int] = None

    def to_dict(self) -> dict:
        return dict(code=self.code, pillar=self.pillar.value, label_th=self.label_th,
                    status=self.status.value, detail=self.detail, source=self.source,
                    severity=self.severity.value, age_hours=self.age_hours)


@dataclass(frozen=True)
class PillarAssessment:
    findings: tuple[Finding, ...]

    def of(self, pillar: Pillar, status: Optional[Status] = None) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings
                     if f.pillar is pillar and (status is None or f.status is status))

    def present(self, pillar: Optional[Pillar] = None) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.status is Status.PRESENT
                     and (pillar is None or f.pillar is pillar))

    def has(self, code: str) -> bool:
        return any(f.code == code and f.status is Status.PRESENT for f in self.findings)

    def status_of(self, code: str) -> Status:
        return next((f.status for f in self.findings if f.code == code), Status.UNKNOWN)

    @property
    def hypotension(self) -> bool:
        return self.has("hypotension")

    @property
    def hypotension_unconfirmed(self) -> bool:
        """Hypotension rests only on a MAP that disagrees with the SBP/DBP of the same hour."""
        return self.has("hypotension") and self.has("map_discordant")

    @property
    def hypoperfusion(self) -> bool:
        """SSC 2026 Rec. 10 rationale: hypotension or lactate at the resuscitation threshold."""
        return self.has("hypotension") or self.has("lactate_high")

    @property
    def hypoperfusion_confirmed(self) -> bool:
        """Hypoperfusion that does not rest on a discordant MAP alone."""
        return (self.has("hypotension") and not self.hypotension_unconfirmed) or self.has("lactate_high")

    def to_dict(self) -> dict:
        return dict(findings=[f.to_dict() for f in self.findings])


def _tri(value: Optional[bool]) -> Status:
    return Status.UNKNOWN if value is None else Status.PRESENT if value else Status.ABSENT


def assess(picture: Mapping[str, Reading], bedside: BedsideAssessment = EMPTY,
           thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS,
           sofa: Optional[sofa_rules.SofaResult] = None, check_map_consistency: bool = True) -> PillarAssessment:
    t = thresholds
    if sofa is None:
        sofa = sofa_rules.evaluate({k: r.value for k, r in picture.items()}, bedside, t)
    findings: list[Finding] = []

    def reading(name) -> Optional[Reading]:
        return picture.get(name)

    def numeric(code, pillar, label, name, rule, text, source, severity=Severity.ABNORMAL):
        r = reading(name)
        if r is None:
            findings.append(Finding(code, pillar, label, Status.UNKNOWN, "ไม่มีค่าที่ยังใช้ได้", source, severity))
        else:
            findings.append(Finding(code, pillar, label, _tri(bool(rule(r.value))), text(r.value),
                                    source, severity, r.age_hours))

    def flag(code, pillar, name, source=SOURCES["bedside"], severity=Severity.ABNORMAL, detail=""):
        findings.append(Finding(code, pillar, FLAG_LABEL_TH[name], _tri(bedside.flag(name)),
                                detail, source, severity))

    # ---- Pillar 1: symptoms and neurological status
    gcs = bedside.gcs if bedside.gcs is not None else (reading("GCS").value if reading("GCS") else None)
    mentation = bedside.mentation_altered if gcs is None else gcs < 15
    findings.append(Finding("altered_mentation", Pillar.SYMPTOMS, FLAG_LABEL_TH["altered_mental_status"],
                            _tri(mentation), "" if gcs is None else f"GCS {gcs:.0f}",
                            f"{SOURCES['qsofa']}; {SOURCES['criteria_2001']}"))
    flag("dyspnea", Pillar.SYMPTOMS, "dyspnea")
    flag("clinical_worsening", Pillar.SYMPTOMS, "clinical_worsening")

    # ---- Pillar 2: physical examination and vital signs
    numeric("temperature", Pillar.EXAM, "ไข้ หรือ อุณหภูมิต่ำ", "Temp",
            lambda x: x > t.sirs_temp_high or x < t.sirs_temp_low, lambda x: f"{x:.1f} °C", SOURCES["sirs"])
    numeric("tachycardia", Pillar.EXAM, "ชีพจรเร็ว", "HR",
            lambda x: x > t.sirs_hr, lambda x: f"{x:.0f} /นาที", SOURCES["sirs"])
    numeric("tachypnea", Pillar.EXAM, "หายใจเร็ว", "Resp",
            lambda x: x > t.sirs_rr, lambda x: f"{x:.0f} /นาที", SOURCES["sirs"])

    mean, sbp, dbp = reading("MAP"), reading("SBP"), reading("DBP")
    # Plausibility of the blood-pressure triplet (V3, red-team finding): compared only when all
    # three were measured in the same hour.
    same_hour = mean is not None and sbp is not None and dbp is not None and mean.hour == sbp.hour == dbp.hour
    if same_hour and not dbp.value <= mean.value <= sbp.value:
        findings.append(Finding("bp_implausible", Pillar.EXAM, "ค่าความดันเป็นไปไม่ได้: ตรวจสาย/วัดซ้ำ", Status.PRESENT,
                                f"MAP {mean.value:.0f} อยู่นอกช่วง DBP–SBP ({dbp.value:.0f}–{sbp.value:.0f}) จึงไม่นำ MAP มาใช้",
                                SOURCES["bp_consistency"], age_hours=mean.age_hours))
        mean = None
    low_map = None if mean is None else mean.value < t.hypotension_map
    low_sbp = None if sbp is None else sbp.value < t.hypotension_sbp
    hypotension = True if (low_map or low_sbp) else None if (low_map is None and low_sbp is None) else False
    pressure_text = " · ".join(text for text in (
        f"MAP {mean.value:.0f}" if mean else "", f"SBP {sbp.value:.0f}" if sbp else "") if text)
    ages = [r.age_hours for r in (mean, sbp) if r]
    findings.append(Finding("hypotension", Pillar.EXAM, "ความดันโลหิตต่ำ (MAP <65 หรือ SBP <90)",
                            _tri(hypotension), pressure_text, SOURCES["hypoperfusion"],
                            Severity.CRITICAL, min(ages) if ages else None))
    if check_map_consistency and same_hour and low_map and not low_sbp:
        estimate = dbp.value + (sbp.value - dbp.value) / 3
        if estimate >= t.hypotension_map:
            findings.append(Finding(
                "map_discordant", Pillar.EXAM, "MAP ต่ำแต่ขัดกับ SBP/DBP: ยืนยันค่าความดันก่อน", Status.PRESENT,
                f"MAP {mean.value:.0f} แต่ค่าประมาณจาก {sbp.value:.0f}/{dbp.value:.0f} ≈ {estimate:.0f}",
                SOURCES["bp_consistency"], age_hours=mean.age_hours))
    if hypotension is None:
        borderline = None
    elif hypotension:
        borderline = False
    else:
        borderline = bool((sbp and sbp.value <= t.borderline_sbp) or (mean and mean.value < t.borderline_map))
    findings.append(Finding("borderline_pressure", Pillar.EXAM, "ความดันปริ่ม (SBP ≤100 หรือ MAP <70)",
                            _tri(borderline), pressure_text,
                            f"{SOURCES['qsofa']}; {SOURCES['sofa']}", age_hours=min(ages) if ages else None))
    flag("mottled_skin", Pillar.EXAM, "mottled_skin", "SSC 2026, Recommendations 11 และ 52")
    if bedside.crt_seconds is not None:
        findings.append(Finding("crt_prolonged", Pillar.EXAM, f"CRT ยาว (>{t.crt_prolonged_s:g} วินาที)",
                                _tri(bedside.crt_seconds > t.crt_prolonged_s), f"CRT {bedside.crt_seconds:g} วินาที",
                                SOURCES["crt"]))

    # ---- Pillar 3: laboratory and organ dysfunction
    numeric("leukocytes", Pillar.LABS, "เม็ดเลือดขาวสูงหรือต่ำ", "WBC",
            lambda x: x > t.sirs_wbc_high or x < t.sirs_wbc_low, lambda x: f"WBC {x:.1f} ×10³/µL", SOURCES["sirs"])
    lactate = reading("Lactate")
    if lactate is None:
        findings.append(Finding("lactate_elevated", Pillar.LABS, "Lactate สูง (>2 mmol/L)", Status.UNKNOWN,
                                "ยังไม่มีค่า lactate ที่ใช้ได้", SOURCES["hypoperfusion"]))
        findings.append(Finding("lactate_high", Pillar.LABS, "Lactate ≥4 mmol/L", Status.UNKNOWN,
                                "", SOURCES["hypoperfusion"], Severity.CRITICAL))
    else:
        text = f"Lactate {lactate.value:.1f} mmol/L"
        findings.append(Finding("lactate_elevated", Pillar.LABS, "Lactate สูง (>2 mmol/L)",
                                _tri(lactate.value > t.lactate_elevated), text, SOURCES["hypoperfusion"],
                                age_hours=lactate.age_hours))
        findings.append(Finding("lactate_high", Pillar.LABS, "Lactate ≥4 mmol/L",
                                _tri(lactate.value >= t.lactate_high), text, SOURCES["hypoperfusion"],
                                Severity.CRITICAL, lactate.age_hours))
    organ_names = {"respiratory": "การแลกเปลี่ยนก๊าซผิดปกติ", "coagulation": "เกล็ดเลือดต่ำ",
                   "liver": "การทำงานของตับผิดปกติ (bilirubin สูง)", "renal": "การทำงานของไตผิดปกติ (creatinine สูง)"}
    for organ, label in organ_names.items():
        score = sofa.organs[organ]
        status = Status.UNKNOWN if score.score is None else _tri(score.score >= 1)
        detail = score.basis if score.score is None else f"{score.basis} · SOFA {score.score}"
        findings.append(Finding(f"organ_{organ}", Pillar.LABS, label, status, detail or score.note,
                                SOURCES["sofa"],
                                Severity.CRITICAL if (score.score or 0) >= 3 else Severity.ABNORMAL))
    numeric("aptt_prolonged", Pillar.LABS, "aPTT ยาว (>60 วินาที)", "PTT",
            lambda x: x > t.aptt_prolonged, lambda x: f"aPTT {x:.1f} วินาที", SOURCES["criteria_2001"])
    rate = bedside.urine_rate
    flag("oliguria", Pillar.LABS, "oliguria", SOURCES["criteria_2001"],
         detail="" if rate is None else f"{rate:.2f} mL/kg/ชม. ใน {bedside.urine_hours:g} ชม.")
    flag("cxr_abnormal", Pillar.LABS, "cxr_abnormal")
    return PillarAssessment(tuple(findings))
