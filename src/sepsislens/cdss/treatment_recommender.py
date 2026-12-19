"""Treatment protocol generator grounded in the Surviving Sepsis Campaign 2026 guideline.

Prescott HC, Antonelli M, et al. Intensive Care Med 2026;52:863-936
(doi:10.1007/s00134-026-08361-1), co-published in Crit Care Med 2026;54:725-812.
Every step quotes its recommendation number and strength. No drug, dose or volume is
suggested beyond what the guideline states; antimicrobial choice is left to the
clinician and the hospital antibiogram.

Three pathways, chosen from what the system can observe:
  shock      hypoperfusion (MAP <65, SBP <90 or lactate >=4) with a positive screen
  probable   positive screen and the clinician has ticked "suspected infection"
  possible   positive screen, infection not yet judged by a clinician
No pathway is offered without a positive screen: the monitor then says to keep watching.

The system cannot know the likelihood of infection. Ticking "suspected infection"
at the bedside is the clinician's statement, and it moves the patient from the
"possible" (antimicrobials within 3 h after rapid investigation, Rec 18) to the
"probable" pathway (antimicrobials ideally within 1 h, Rec 17).

V3 (red-team audit): the fluid step depends on what has been given. Without a record of
fluids the step reappeared every hour the pressure dipped. Now:
  nothing recorded            "at least 30 mL/kg within 3 h" with the weight-based volume
  part of 30 mL/kg recorded   how much was given and what is left
  30 mL/kg reached            no repeat; further fluid only if dynamic measures show
                              responsiveness (Rec 49), vasopressor if still hypotensive (Rec 11, 53)
  fluid-overload risk         heart failure, ESRD on dialysis, pulmonary oedema, or P/F (S/F)
                              in the SOFA respiratory >= 3 band: no volume is printed; the
                              volume is the doctor's, guided by dynamic measures (Rec 10, 49)
  MAP disagrees with SBP/DBP  confirm the pressure before starting resuscitation
The "ICU admission within 6 h" step (Rec 15) is not shown: this monitor runs in the ICU.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from sepsislens import DISCLAIMER_TH
from sepsislens.domain.alert_policy import Tier
from sepsislens.domain.assessment import ClinicalAssessment
from sepsislens.domain import sofa as sofa_rules
from sepsislens.domain.bedside import FLAG_LABEL_TH, INFECTION_SOURCE_TH
from sepsislens.domain.thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds

GUIDELINE = "Surviving Sepsis Campaign 2026 (Intensive Care Med 2026;52:863-936)"
STRONG, CONDITIONAL, GOOD_PRACTICE = "strong", "conditional", "good practice"
STRENGTH_TH = {STRONG: "แนะนำ (strong)", CONDITIONAL: "เสนอแนะ (conditional)", GOOD_PRACTICE: "แนวปฏิบัติที่ดี"}
FLUID_ML_PER_KG = 30
OBESITY_BMI = 30.0
FLUID_WINDOW_HOURS = 3                 # Rec 10: "within the first 3 h"


@dataclass(frozen=True)
class TreatmentStep:
    code: str
    title_th: str
    detail_th: str
    source: str
    strength: str
    done_hour: int | None = None       # already recorded as done (care events)

    def to_dict(self) -> dict:
        return dict(code=self.code, title_th=self.title_th, detail_th=self.detail_th, source=self.source,
                    strength=self.strength, strength_th=STRENGTH_TH[self.strength], done_hour=self.done_hour)


@dataclass(frozen=True)
class FluidPlan:
    weight_kg: Optional[float]
    volume_ml: Optional[int]
    note_th: str


@dataclass(frozen=True)
class TreatmentPlan:
    pathway: str                     # none | possible | probable | shock
    headline_th: str
    steps: tuple
    fluid: Optional[FluidPlan] = None
    map_target_th: str = ""
    guideline: str = GUIDELINE
    disclaimer_th: str = DISCLAIMER_TH

    @property
    def applicable(self) -> bool:
        return self.pathway != "none"

    def to_dict(self) -> dict:
        return dict(pathway=self.pathway, headline_th=self.headline_th,
                    steps=[s.to_dict() for s in self.steps], map_target_th=self.map_target_th,
                    fluid=None if self.fluid is None else dict(weight_kg=self.fluid.weight_kg,
                                                               volume_ml=self.fluid.volume_ml,
                                                               note_th=self.fluid.note_th),
                    guideline=self.guideline, disclaimer_th=self.disclaimer_th)


def fluid_plan(weight_kg: Optional[float], height_cm: Optional[float] = None) -> FluidPlan:
    """30 mL/kg on actual body weight (Rec 10). No volume is printed without a weight."""
    if weight_kg is None:
        return FluidPlan(None, None, "ยังไม่ได้บันทึกน้ำหนัก: กรอกน้ำหนักเพื่อคำนวณปริมาตร 30 mL/kg")
    volume = int(round(FLUID_ML_PER_KG * weight_kg / 50.0) * 50)
    note = f"{FLUID_ML_PER_KG} mL/kg × {weight_kg:g} kg (น้ำหนักจริง) ≈ {volume:,} mL"
    if height_cm:
        bmi = weight_kg / (height_cm / 100.0) ** 2
        if bmi > OBESITY_BMI:
            note += (f" · BMI {bmi:.0f} มากกว่า 30: แนวทางให้คำนวณจาก adjusted หรือ ideal body weight "
                     "(SSC 2026 Rec 10, Table 4: adjusted = ideal + 0.4 × (น้ำหนักจริง − ideal), ideal ตามสูตร Devine) "
                     "ปริมาตรจริงจึงควรน้อยกว่านี้")
    else:
        note += " · หาก BMI >30 ให้ใช้ adjusted หรือ ideal body weight (SSC 2026 Table 4)"
    return FluidPlan(weight_kg, volume, note)


def fluid_overload_risks(assessment: ClinicalAssessment) -> list[str]:
    """Reasons to individualise the fluid volume: ticked risks and severe hypoxaemia.

    Severe hypoxaemia = P/F or S/F in the SOFA respiratory >= 3 band (P/F < 200, S/F < 214;
    Vincent 1996, Pandharipande 2009), before the cap that needs respiratory support. The lowest
    value of the last 24 h counts (`domain.oxygenation`): a patient that hypoxaemic today is still
    at risk from a large bolus when the latest pair looks better or cannot be computed.
    """
    risks = [FLAG_LABEL_TH[name] for name in assessment.bedside.fluid_overload_risks]
    respiratory = assessment.sofa.organs["respiratory"]
    if respiratory.uncapped is not None and respiratory.uncapped >= 3:
        risks.append(f"ออกซิเจนต่ำมาก ({respiratory.basis}, ช่วง SOFA หายใจ ≥3)")
        return risks
    pf, sf = assessment.worst_pf, assessment.worst_sf
    if pf is not None and pf.ratio < sofa_rules.PF_CUTS[2]:
        risks.append(f"ออกซิเจนต่ำมากใน 24 ชม. ({pf.text_th})")
    elif sf is not None and sf.ratio < sofa_rules.SF_CUTS[2]:
        risks.append(f"ออกซิเจนต่ำมากใน 24 ชม. ({sf.text_th})")
    return risks


def map_target(age: Optional[float], t: ClinicalThresholds = DEFAULT_THRESHOLDS) -> tuple[str, str]:
    if age is not None and age >= t.older_adult_age:
        return (f"MAP {t.map_target_older_low:.0f}–{t.map_target:.0f} mmHg (อายุ ≥{t.older_adult_age:.0f} ปี)",
                "SSC 2026 Rec 14")
    return f"MAP {t.map_target:.0f} mmHg (ช่วงยอมรับ ±5)", "SSC 2026 Rec 13"


def antibiogram_note(antibiogram: Optional[dict], source: Optional[str]) -> str:
    """The hospital's own empirical guidance for this infection source, quoted (never generated)."""
    guidance = {k: str(v).strip() for k, v in ((antibiogram or {}).get("sources") or {}).items() if str(v or "").strip()}
    if not guidance:
        return "ยังไม่ได้ตั้งค่าแนวทางยาของโรงพยาบาล (configs/antibiogram.yaml)"
    if source is None:
        return "ระบุแหล่งติดเชื้อที่สงสัย เพื่อดูแนวทางยาของโรงพยาบาล"
    text = guidance.get(source)
    version = str((antibiogram or {}).get("version") or "").strip()
    label = INFECTION_SOURCE_TH.get(source, source)
    if not text:
        return f"แนวทางของโรงพยาบาลยังไม่มีหัวข้อแหล่ง{label}"
    return f"แนวทางของโรงพยาบาล{f' ({version})' if version else ''} สำหรับแหล่ง{label}: {text}"


def recommend_treatment(assessment: ClinicalAssessment, age: Optional[float] = None,
                        thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS,
                        antibiogram: Optional[dict] = None) -> TreatmentPlan:
    tier, bedside, pillars = assessment.tier, assessment.bedside, assessment.pillars
    if not tier.screen_positive:
        watch = tier.tier is not Tier.NORMAL
        return TreatmentPlan("none", "ยังไม่มีผลคัดกรอง sepsis เป็นบวก: เฝ้าระวังและประเมินซ้ำ" if watch
                             else "ยังไม่มีข้อบ่งชี้เริ่มแนวทาง sepsis", ())
    if age is None:
        age = assessment.value("Age")
    target_text, target_source = map_target(age, thresholds)
    lactate = assessment.picture.get("Lactate")
    steps: list[TreatmentStep] = []

    def step(code, title, detail, source, strength):
        steps.append(TreatmentStep(code, title, detail, source, strength))

    step("emergency", "Sepsis เป็นภาวะฉุกเฉิน เริ่มรักษาและ resuscitate ทันที",
         "แจ้งแพทย์เวร/แพทย์เจ้าของไข้ และเปิดเส้นให้พร้อม", "SSC 2026 Rec 9", GOOD_PRACTICE)
    step("cultures", "เก็บ hemoculture ก่อนเริ่มยาปฏิชีวนะ",
         "เก็บให้เร็วที่สุด แต่ต้องไม่ทำให้การให้ยาล่าช้า", "SSC 2026 Rec 7", STRONG)
    lactate_text = "ยังไม่มีผล" if lactate is None else f"ล่าสุด {lactate.value:.1f} mmol/L"
    step("lactate", "วัด lactate", f"{lactate_text} · ถ้าสูงให้ตรวจซ้ำเพื่อติดตามการ resuscitate",
         "SSC 2026 Rec 8, 51", CONDITIONAL)

    shock = tier.tier is Tier.CRITICAL
    if shock:
        pathway = "shock"
        headline = "สงสัย septic shock: ให้ยาปฏิชีวนะทันที (ภายใน 1 ชม.) พร้อม resuscitate"
        step("antimicrobial", "ให้ยาปฏิชีวนะทันที เป้าหมายภายใน 1 ชั่วโมงนับจากเวลาที่สงสัย",
             "ใช้กับ septic shock ที่เป็นไปได้ น่าจะเป็น หรือยืนยันแล้ว · เลือกยาตามแหล่งติดเชื้อและ antibiogram ของโรงพยาบาล",
             "SSC 2026 Rec 16", STRONG)
    elif bedside.suspected_infection is True:
        pathway = "probable"
        headline = "น่าจะเป็น sepsis (ไม่มี shock): ให้ยาปฏิชีวนะทันที เป้าหมายภายใน 1 ชม."
        step("antimicrobial", "ให้ยาปฏิชีวนะทันที เป้าหมายภายใน 1 ชั่วโมงนับจากเวลาที่สงสัย",
             "ใช้กับ sepsis ที่น่าจะเป็นหรือยืนยันแล้วโดยไม่มี shock · เลือกยาตามแหล่งติดเชื้อและ antibiogram",
             "SSC 2026 Rec 17", STRONG)
    else:
        pathway = "possible"
        headline = "อาจเป็น sepsis (ไม่มี shock): ตรวจหาสาเหตุอย่างรวดเร็ว และให้ยาปฏิชีวนะภายใน 3 ชม. หากยังสงสัยการติดเชื้อ"
        step("assess_infection", "ประเมินอย่างรวดเร็วว่าสาเหตุเป็นการติดเชื้อหรือไม่",
             "ซักประวัติ ตรวจร่างกาย และส่งตรวจตามรายการ workup · เมื่อแพทย์สงสัยการติดเชื้อให้ติ๊ก “แพทย์สงสัยการติดเชื้อ”",
             "SSC 2026 Rec 19", GOOD_PRACTICE)
        step("antimicrobial", "ถ้ายังสงสัยการติดเชื้อ ให้ยาปฏิชีวนะภายใน 3 ชั่วโมงนับจากเวลาที่เริ่มสงสัย",
             "ถ้าโอกาสติดเชื้อต่ำและไม่มี shock ให้ชะลอยาปฏิชีวนะและเฝ้าติดตามใกล้ชิด (Rec 20)",
             "SSC 2026 Rec 18, 20", CONDITIONAL)

    fluid = None
    unconfirmed = pillars.hypotension_unconfirmed and not pillars.has("lactate_high")
    hypotension = pillars.has("hypotension") and not unconfirmed
    care = assessment.care
    since = care.time_zero
    given = care.fluid_ml(since=since)
    earlier = care.fluid_before(since)
    before_note = f" · ก่อน time zero อีก {earlier:,.0f} mL (ไม่นับรวม ให้แพทย์พิจารณา)" if earlier else ""
    risks = fluid_overload_risks(assessment)
    if unconfirmed:
        step("confirm_bp", "ยืนยันค่าความดันก่อนเริ่ม resuscitation",
             "MAP ต่ำแต่ขัดกับ SBP/DBP ของชั่วโมงเดียวกัน: ตรวจตำแหน่ง zero และ waveform ของ arterial line "
             "หรือวัดความดันซ้ำ ก่อนตัดสินว่ามีภาวะความดันต่ำ", "ตรวจความสอดคล้องของข้อมูล (นโยบายโครงการ)", GOOD_PRACTICE)
    elif tier.hypoperfusion:
        fluid = fluid_plan(bedside.weight_kg, bedside.height_cm)
        target = fluid.volume_ml
        if risks and not (target is not None and given >= target):
            step("fluid_individual", "ประเมินก่อนให้สารน้ำ: ผู้ป่วยมีความเสี่ยงน้ำเกิน",
                 f"{', '.join(risks)} · คำแนะนำ 30 mL/kg เป็นแบบมีเงื่อนไข: ให้แพทย์กำหนดปริมาตรเป็นรายบุคคล "
                 f"และประเมินการตอบสนองด้วย dynamic measures ก่อนและหลังให้แต่ละครั้ง · ให้แล้ว {given:,.0f} mL{before_note}",
                 "SSC 2026 Rec 10, 49", CONDITIONAL)
        elif given <= 0 and (assessment.resuscitation_start is None
                             or assessment.hour <= assessment.resuscitation_start + FLUID_WINDOW_HOURS):
            start = assessment.resuscitation_start
            window = "" if start is None else f" (นับจาก ICU ชม.ที่ {start})"
            step("fluid", f"ให้ IV crystalloid อย่างน้อย 30 mL/kg ภายใน 3 ชั่วโมงแรก{window}",
                 f"{fluid.note_th} · ใช้ balanced crystalloid (Rec 44) · บันทึกปริมาตรที่ให้ เพื่อไม่ให้ระบบแนะนำซ้ำ{before_note}",
                 "SSC 2026 Rec 10, 43, 44", CONDITIONAL)
        elif given <= 0:
            # The first 3-hour window has passed with nothing recorded: never print a fresh bolus.
            step("fluid_unrecorded", "ยังไม่มีบันทึกสารน้ำ: บันทึกปริมาตรที่ให้ไปแล้ว",
                 f"แนะนำ 30 mL/kg ตั้งแต่ ICU ชม.ที่ {assessment.resuscitation_start} และเลยช่วง 3 ชม.แรกแล้ว · "
                 "ถ้ายังไม่ได้ให้ ให้แพทย์ประเมินการตอบสนองต่อสารน้ำ (dynamic measures) ก่อนให้ และพิจารณา vasopressor",
                 "SSC 2026 Rec 10, 11, 49", CONDITIONAL)
        elif target is None or given < target:
            first = care.fluid_first_hour(since=since)
            left = "" if target is None else f" จากเป้า {target:,} mL (เหลือ {target - given:,.0f} mL)"
            step("fluid_continue", "ให้สารน้ำต่อให้ครบ 30 mL/kg",
                 f"ให้แล้ว {given:,.0f} mL{left}{before_note} · เป้าคือภายใน 3 ชม. นับจาก ICU ชม.ที่ {first} · "
                 "ประเมินการตอบสนองระหว่างให้", "SSC 2026 Rec 10", CONDITIONAL)
        else:
            title = ("ให้สารน้ำครบ 30 mL/kg แล้ว แต่ความดันยังต่ำ: ไม่ต้องให้ 30 mL/kg ซ้ำ" if hypotension
                     else "ให้สารน้ำครบ 30 mL/kg แล้ว")
            step("fluid_done", title,
                 f"ให้แล้ว {given:,.0f} mL · ให้สารน้ำเพิ่มเฉพาะเมื่อประเมินด้วย dynamic measures แล้วว่าตอบสนอง",
                 "SSC 2026 Rec 49", CONDITIONAL)
        step("reassess", "ประเมินการตอบสนองต่อสารน้ำ",
             "ใช้ dynamic measures (passive leg raise, stroke volume/pulse pressure variation) "
             "ร่วมกับ capillary refill time และ lactate ซ้ำ", "SSC 2026 Rec 49, 51, 52", CONDITIONAL)
    elif lactate is not None and lactate.value > thresholds.lactate_elevated:
        caution = f" · มีความเสี่ยงน้ำเกิน ({', '.join(risks)}): ประเมินการตอบสนองก่อน" if risks else ""
        step("fluid_consider", "พิจารณาให้สารน้ำอย่างระมัดระวัง" if risks else "พิจารณาให้สารน้ำ หากไม่มีข้อห้าม",
             f"lactate {lactate.value:.1f} mmol/L อยู่ในช่วง 2–4: แนวทางให้พิจารณา fluid resuscitation "
             f"เพื่อป้องกันการเข้าสู่ภาวะ hypoperfusion{caution}", "SSC 2026 Rec 10 (rationale), 49", CONDITIONAL)
    fluids_reached = fluid is not None and fluid.volume_ml is not None and given >= fluid.volume_ml
    if hypotension and bedside.on_vasopressor is True:
        step("vasopressor", f"ปรับ vasopressor ให้ได้เป้าหมาย {target_text}",
             "norepinephrine เป็นยาตัวแรก (Rec 53) · ถ้าต้องใช้ขนาดสูงขึ้นเรื่อย ๆ ให้ปรึกษาแพทย์เวชบำบัดวิกฤต",
             f"SSC 2026 Rec 53; {target_source}", STRONG)
    elif hypotension and (fluids_reached or risks or any(s.code == "fluid_unrecorded" for s in steps)):
        step("vasopressor", f"ความดันยังต่ำ: เริ่ม norepinephrine ได้เลย · เป้าหมาย {target_text}",
             "norepinephrine เป็นยาตัวแรก (Rec 53) · เริ่มทาง peripheral line ได้ ไม่ต้องรอ central line (Rec 12) · "
             + ("ให้สารน้ำครบ 30 mL/kg แล้ว" if fluids_reached else "มีความเสี่ยงน้ำเกิน จึงไม่ควรรอให้สารน้ำครบก่อน"
                if risks else "ความดันต่ำต่อเนื่องเกิน 3 ชม.แรกของการ resuscitate"),
             f"SSC 2026 Rec 11, 12, 53; {target_source}", STRONG)
    elif hypotension:
        step("vasopressor", f"ถ้าความดันยังต่ำหลังให้สารน้ำ เริ่ม norepinephrine · เป้าหมาย {target_text}",
             "norepinephrine เป็นยาตัวแรก (Rec 53) · เริ่มทาง peripheral line ได้ ไม่ต้องรอ central line (Rec 12) · "
             "ถ้า shock ไม่คงที่ อาจให้ vasopressor พร้อมสารน้ำตั้งแต่ต้น (Rec 11 remark)",
             f"SSC 2026 Rec 11, 12, 53; {target_source}", STRONG)
    if shock or pathway == "probable":
        step("source_control", "หาและควบคุมแหล่งติดเชื้อ",
             "ถ้ามีแหล่งติดเชื้อที่ต้องระบาย/ผ่าตัด ให้ทำโดยเร็ว เป้าหมายภายใน 6 ชั่วโมง", "SSC 2026 Rec 24",
             CONDITIONAL)
    note = antibiogram_note(antibiogram, bedside.infection_source)
    steps = [replace(s, detail_th=f"{s.detail_th} · {note}") if s.code == "antimicrobial" else s for s in steps]
    # Steps already recorded as done say so instead of asking again.
    done = {"cultures": care.first("culture"), "antimicrobial": care.first("antibiotic")}
    steps = [replace(s, title_th=f"ทำแล้ว (ICU ชม.ที่ {done[s.code].hour}): {s.title_th}", done_hour=done[s.code].hour)
             if done.get(s.code) else s for s in steps]
    return TreatmentPlan(pathway, headline, tuple(steps), fluid, target_text if hypotension else "")
