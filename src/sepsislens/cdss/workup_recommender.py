"""Workup recommender: which tests to send next, and why, for this patient right now.

Deterministic rules over the clinical assessment. Nothing is suggested for a patient
with no positive signal (tier NORMAL), to avoid alert fatigue.

Sources (Surviving Sepsis Campaign 2026, Intensive Care Med 2026;52:863-936):
  Rec 7   blood cultures as soon as possible, ideally before antimicrobials
  Rec 8   measure blood lactate
  Rec 19  rapidly assess infectious vs non-infectious causes of acute illness
  Rec 51  serial lactate to guide resuscitation when lactate is elevated
  Rec 52  capillary refill time as an adjunct measure of perfusion
SSC Hour-1 bundle 2018 (Levy, Evans, Rhodes): remeasure lactate if the first value is > 2 mmol/L.
No repeat interval is stated in the sources checked; `lactate_repeat_hours` is a project default.
"How old may a result be" windows are project defaults in configs/alert_policy.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from sepsislens.domain.alert_policy import Tier
from sepsislens.domain.assessment import ClinicalAssessment
from sepsislens.domain.picture import Reading
from sepsislens.domain.pillars import Status
from sepsislens.domain.thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds

NOW, SOON, ROUTINE = "now", "soon", "routine"
URGENCY_ORDER = {NOW: 0, SOON: 1, ROUTINE: 2}
URGENCY_LABEL_TH = {NOW: "ด่วน", SOON: "ภายในเวรนี้", ROUTINE: "ติดตาม"}
DEFAULT_WINDOWS = dict(lactate_repeat_hours=4, routine_lab_hours=24, blood_gas_hours=12)


@dataclass(frozen=True)
class WorkupItem:
    code: str
    urgency: str
    text_th: str
    reason_th: str
    source: str

    def to_dict(self) -> dict:
        return dict(code=self.code, urgency=self.urgency, urgency_th=URGENCY_LABEL_TH[self.urgency],
                    text_th=self.text_th, reason_th=self.reason_th, source=self.source)


def _age_text(reading: Optional[Reading]) -> str:
    if reading is None:
        return "ยังไม่เคยมีผล"
    return "ผลชั่วโมงนี้" if reading.age_hours == 0 else f"ผลล่าสุดเมื่อ {reading.age_hours} ชม.ก่อน"


def recommend_workup(assessment: ClinicalAssessment, windows: Optional[Mapping] = None,
                     thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS) -> tuple[WorkupItem, ...]:
    tier = assessment.tier
    if tier.tier is Tier.NORMAL:
        return ()
    w = {**DEFAULT_WINDOWS, **dict(windows or {})}
    seen, bedside, pillars = assessment.last_seen, assessment.bedside, assessment.pillars
    items: list[WorkupItem] = []

    def add(code, urgency, text, reason, source):
        items.append(WorkupItem(code, urgency, text, reason, source))

    def stale(name: str, hours: float) -> bool:
        reading = seen.get(name)
        return reading is None or reading.age_hours > hours

    # ---- lactate (SSC 2026 Rec 8, 51)
    lactate = seen.get("Lactate")
    if lactate is None:
        add("lactate", NOW, "เจาะ serum lactate", "ยังไม่เคยมีผล lactate ในการนอน ICU ครั้งนี้", "SSC 2026 Rec 8")
    elif lactate.value > thresholds.lactate_elevated:
        if lactate.age_hours >= w["lactate_repeat_hours"]:
            add("lactate_repeat", NOW, "เจาะ serum lactate ซ้ำ",
                f"lactate {lactate.value:.1f} mmol/L ({_age_text(lactate)}) สูงกว่า 2 และครบกำหนดตรวจซ้ำ",
                "SSC 2026 Rec 51; SSC bundle 2018")
        else:
            add("lactate_repeat", SOON, f"นัดเจาะ lactate ซ้ำภายใน {w['lactate_repeat_hours']} ชม.",
                f"lactate {lactate.value:.1f} mmol/L ({_age_text(lactate)}) สูงกว่า 2",
                "SSC 2026 Rec 51; SSC bundle 2018")
    elif lactate.age_hours > w["routine_lab_hours"]:
        add("lactate", SOON, "เจาะ serum lactate", f"{_age_text(lactate)} เก่าเกิน {w['routine_lab_hours']} ชม.",
            "SSC 2026 Rec 8")

    # ---- blood cultures (SSC 2026 Rec 7)
    if tier.tier >= Tier.WARNING or bedside.suspected_infection is True:
        add("blood_culture", NOW, "ส่ง hemoculture 2 ชุด ก่อนให้ยาปฏิชีวนะ (ห้ามทำให้การให้ยาล่าช้า)",
            "ผลคัดกรอง sepsis เป็นบวก: " + tier.reasons[0] if tier.reasons else "สงสัยการติดเชื้อ",
            "SSC 2026 Rec 7")

    # ---- bedside assessment gaps
    if bedside.mentation_altered is None and "GCS" not in assessment.picture:
        add("assess_mentation", NOW, "ประเมินระดับความรู้สึกตัว (GCS) แล้วบันทึกที่หน้าจอ",
            "ยังไม่มีข้อมูลระดับความรู้สึกตัว ทำให้ qSOFA และ SOFA ระบบประสาทยังสรุปไม่ได้", "qSOFA; SOFA")
    if bedside.oliguria is None and "UrineOutput" not in assessment.picture:
        add("assess_urine", SOON, "บันทึกปริมาณปัสสาวะ (mL/kg/ชม.)", "ยังไม่มีข้อมูลปริมาณปัสสาวะ",
            "Levy 2003; SOFA ไต")
    if tier.hypoperfusion and bedside.mottled_skin is None:
        add("assess_crt", NOW, "ตรวจ capillary refill time และผิวลาย", "มีภาวะความดันต่ำหรือ lactate สูง",
            "SSC 2026 Rec 52")
    vitals_missing = [n for n in ("HR", "MAP", "Resp", "Temp") if n not in assessment.picture]
    if vitals_missing:
        add("vitals", NOW, "วัดสัญญาณชีพซ้ำ: " + ", ".join(vitals_missing),
            "ไม่มีค่าที่ยังใช้ได้ในช่วงเวลาที่กำหนด", "ข้อกำหนดความสดของข้อมูล (project)")

    # ---- laboratory panels
    routine = w["routine_lab_hours"]
    if stale("WBC", routine):
        add("cbc", SOON, "ส่ง CBC", f"WBC: {_age_text(seen.get('WBC'))}", "SIRS (Bone 1992)")
    if stale("Creatinine", routine) or stale("BUN", routine):
        add("renal", SOON, "ส่ง BUN / Creatinine", f"Creatinine: {_age_text(seen.get('Creatinine'))}", "SOFA ไต")
    if stale("Bilirubin_total", 2 * routine):
        add("liver", ROUTINE, "ส่ง liver function test (bilirubin, AST, ALP)",
            f"Bilirubin: {_age_text(seen.get('Bilirubin_total'))}", "SOFA ตับ")
    if stale("Platelets", routine):
        add("platelets", SOON, "ตรวจเกล็ดเลือด (รวมใน CBC)", f"Platelets: {_age_text(seen.get('Platelets'))}",
            "SOFA การแข็งตัวของเลือด")
    elif pillars.has("organ_coagulation") and stale("PTT", 2 * routine):
        add("coagulation", SOON, "ส่ง coagulogram (PT/INR, aPTT, fibrinogen)",
            f"เกล็ดเลือดต่ำ · aPTT: {_age_text(seen.get('PTT'))}", "Levy 2003")
    respiratory_trigger = (pillars.has("tachypnea") or bedside.dyspnea is True
                           or pillars.status_of("organ_respiratory") is Status.PRESENT)
    if respiratory_trigger and (stale("pH", w["blood_gas_hours"]) or stale("PaCO2", w["blood_gas_hours"])):
        add("blood_gas", SOON, "ส่ง arterial blood gas", f"หายใจเร็วหรือหอบ · pH: {_age_text(seen.get('pH'))}",
            "SIRS (PaCO₂); SOFA หายใจ")

    # ---- source of infection (SSC 2026 Rec 19)
    if bedside.cxr_abnormal is None:
        add("cxr", SOON, "ส่ง Chest X-ray และตรวจหาแหล่งติดเชื้อ (ปอด ปัสสาวะ ช่องท้อง ผิวหนัง สายสวน)",
            "ยังไม่ได้บันทึกผล Chest X-ray", "SSC 2026 Rec 19")
    elif bedside.cxr_abnormal is True:
        add("source", SOON, "เก็บ sputum culture และตรวจหาแหล่งติดเชื้ออื่นร่วม", "Chest X-ray ผิดปกติ",
            "SSC 2026 Rec 7, 19")

    return tuple(sorted(items, key=lambda item: URGENCY_ORDER[item.urgency]))
