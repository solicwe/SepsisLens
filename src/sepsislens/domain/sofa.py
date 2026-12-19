"""Partial SOFA: each organ is scored only from data that is actually present.

Vincent JL, et al. Intensive Care Med 1996;22:707-10 (score table).
Singer M, et al. JAMA 2016;315:801-10 (Sepsis-3: infection plus an acute SOFA rise >= 2).

What this module can and cannot say:
  * It reports a per-organ score, or "unknown" when the inputs are missing.
  * The sum of known organs is a LOWER BOUND of the true SOFA score.
  * Sepsis-3 needs the change from the patient's baseline. The baseline is not in the
    data, so "known sum >= 2" is a screening flag, not a Sepsis-3 diagnosis.
  * Respiratory 3-4 require respiratory support and cardiovascular 2-4 require
    vasopressor doses. Without that information the score is capped and says so.

When PaO2 is absent the respiratory organ uses the SpO2/FiO2 surrogate
(Pandharipande PP, et al. Crit Care Med 2009;37:1317-21): S/F < 512, 357, 214, 89
correspond to P/F < 400, 300, 200, 100. It is valid only for SpO2 <= 98 %.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from .bedside import EMPTY, BedsideAssessment
from .thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds
from .variables import clean_number

ORGANS = ("respiratory", "coagulation", "liver", "cardiovascular", "cns", "renal")
ORGAN_LABEL_TH = {
    "respiratory": "หายใจ", "coagulation": "การแข็งตัวของเลือด", "liver": "ตับ",
    "cardiovascular": "ไหลเวียนเลือด", "cns": "ระบบประสาท", "renal": "ไต",
}

PF_CUTS = (400.0, 300.0, 200.0, 100.0)
SF_CUTS = (512.0, 357.0, 214.0, 89.0)
PLATELET_CUTS = (150.0, 100.0, 50.0, 20.0)          # ×10³/µL, score when "< cut"
BILIRUBIN_CUTS = (1.2, 2.0, 6.0, 12.0)              # mg/dL, score when ">= cut"
CREATININE_CUTS = (1.2, 2.0, 3.5, 5.0)              # mg/dL, score when ">= cut"
SOFA_MAP = 70.0                                     # mmHg, cardiovascular 1 when "< 70"
# Vincent 1996 cardiovascular rows (µg/kg/min, given for at least 1 h):
#   2  dopamine <= 5 or dobutamine (any dose)
#   3  dopamine > 5 or epinephrine <= 0.1 or norepinephrine <= 0.1
#   4  dopamine > 15 or epinephrine > 0.1 or norepinephrine > 0.1
DOPAMINE_CUTS = (5.0, 15.0)
CATECHOLAMINE_CUT = 0.1


@dataclass(frozen=True)
class OrganScore:
    organ: str
    score: Optional[int]          # None = cannot be scored from available data
    basis: str = ""               # the values used, in Thai
    note: str = ""                # caveat (capped, lower bound, surrogate)
    is_lower_bound: bool = False
    uncapped: Optional[int] = None  # score the ratio alone would give before a cap (respiratory)

    def to_dict(self) -> dict:
        return dict(organ=self.organ, score=self.score, basis=self.basis, note=self.note,
                    is_lower_bound=self.is_lower_bound, uncapped=self.uncapped)


@dataclass(frozen=True)
class SofaResult:
    organs: dict

    @property
    def known(self) -> tuple[str, ...]:
        return tuple(o for o in ORGANS if self.organs[o].score is not None)

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(o for o in ORGANS if self.organs[o].score is None)

    @property
    def total_known(self) -> int:
        return sum(self.organs[o].score for o in self.known)

    @property
    def is_complete(self) -> bool:
        return not self.missing and not any(s.is_lower_bound for s in self.organs.values())

    @property
    def at_least_two(self) -> bool:
        """Known organs already sum to >= 2 (true SOFA can only be higher)."""
        return self.total_known >= 2

    @property
    def dysfunctional_organs(self) -> tuple[str, ...]:
        return tuple(o for o in self.known if self.organs[o].score >= 2)

    def to_dict(self) -> dict:
        return dict(organs={o: s.to_dict() for o, s in self.organs.items()},
                    total_known=self.total_known, known=list(self.known),
                    missing=list(self.missing), is_complete=self.is_complete,
                    at_least_two=self.at_least_two)


def _descending(value: float, cuts) -> int:
    """Score rises as the value falls below each cut."""
    return sum(1 for cut in cuts if value < cut)


def _ascending(value: float, cuts) -> int:
    """Score rises as the value reaches each cut."""
    return sum(1 for cut in cuts if value >= cut)


def _respiratory(v, bedside: BedsideAssessment, t: ClinicalThresholds) -> OrganScore:
    fio2 = v("FiO2")
    if fio2 is None:
        return OrganScore("respiratory", None, note="ไม่มีค่า FiO₂")
    if not 0.21 <= fio2 <= 1.0:
        return OrganScore("respiratory", None, note=f"FiO₂ {fio2:g} อยู่นอกช่วง 0.21–1.0")
    pao2, spo2 = v("PaO2"), v("O2Sat")
    if pao2 is not None:
        ratio, raw = pao2 / fio2, _descending(pao2 / fio2, PF_CUTS)
        basis, note = f"PaO₂/FiO₂ {ratio:.0f}", ""
    elif spo2 is not None and spo2 <= t.sf_max_spo2:
        ratio, raw = spo2 / fio2, _descending(spo2 / fio2, SF_CUTS)
        basis, note = f"SpO₂/FiO₂ {ratio:.0f}", "ใช้ SpO₂/FiO₂ แทน PaO₂/FiO₂"
    elif spo2 is not None:
        return OrganScore("respiratory", None,
                          note=f"SpO₂ {spo2:.0f}% สูงกว่า {t.sf_max_spo2:.0f}% จึงใช้ SpO₂/FiO₂ ไม่ได้ ต้องใช้ PaO₂")
    else:
        return OrganScore("respiratory", None, note="ไม่มีค่า PaO₂ หรือ SpO₂")
    if raw >= 3 and bedside.on_respiratory_support is not True:
        extra = "คะแนน 3–4 ต้องมีการช่วยหายใจ ซึ่งยังไม่ได้บันทึก จึงจำกัดที่ 2"
        return OrganScore("respiratory", 2, basis, f"{note} · {extra}".strip(" ·"), is_lower_bound=True,
                          uncapped=raw)
    return OrganScore("respiratory", raw, basis, note, uncapped=raw)


def _vasopressor_score(drug: Optional[str], dose: Optional[float]) -> Optional[int]:
    """Vincent 1996 cardiovascular score from one drug and dose; None when the table has no row."""
    if drug == "dobutamine":
        return 2
    if dose is None:
        return None
    if drug == "dopamine":
        return 4 if dose > DOPAMINE_CUTS[1] else 3 if dose > DOPAMINE_CUTS[0] else 2
    if drug in ("norepinephrine", "epinephrine"):
        return 4 if dose > CATECHOLAMINE_CUT else 3
    return None


def _cardiovascular(v, bedside: BedsideAssessment) -> OrganScore:
    mean = v("MAP")
    if bedside.on_vasopressor is True:
        drug, dose = bedside.vasopressor_drug, bedside.vasopressor_dose
        score = _vasopressor_score(drug, dose)
        if score is not None:
            dose_text = "" if dose is None else f" {dose:g} µg/kg/นาที"
            return OrganScore("cardiovascular", score, f"{drug}{dose_text}")
        if drug in ("vasopressin", "phenylephrine", "other"):
            note = "ยานี้ไม่อยู่ในตาราง SOFA จึงนับอย่างน้อย 2"
        else:
            note = "ไม่ทราบชนิด/ขนาดยา จึงนับอย่างน้อย 2"
        return OrganScore("cardiovascular", 2, "ได้รับ vasopressor", note, is_lower_bound=True)
    if mean is None:
        return OrganScore("cardiovascular", None, note="ไม่มีค่า MAP")
    score = 1 if mean < SOFA_MAP else 0
    note = "" if bedside.on_vasopressor is False else "ยังไม่ได้บันทึกการใช้ vasopressor"
    return OrganScore("cardiovascular", score, f"MAP {mean:.0f} mmHg", note,
                      is_lower_bound=bedside.on_vasopressor is None)


def _cns(v, bedside: BedsideAssessment) -> OrganScore:
    gcs = bedside.gcs if bedside.gcs is not None else v("GCS")
    if gcs is not None:
        score = 0 if gcs >= 15 else 1 if gcs >= 13 else 2 if gcs >= 10 else 3 if gcs >= 6 else 4
        return OrganScore("cns", score, f"GCS {gcs:.0f}")
    if bedside.altered_mental_status is True:
        return OrganScore("cns", 1, "ซึมลง/สับสน", "ยังไม่ได้บันทึก GCS จึงนับอย่างน้อย 1",
                          is_lower_bound=True)
    if bedside.altered_mental_status is False:
        return OrganScore("cns", 0, "รู้สึกตัวดี")
    return OrganScore("cns", None, note="ยังไม่ได้ประเมินระดับความรู้สึกตัว")


URINE_DAY_CUTS = ((200.0, 4), (500.0, 3))            # mL/day, Vincent 1996 renal rows


def _renal(creatinine: Optional[float], bedside: BedsideAssessment) -> OrganScore:
    """Creatinine row, and the urine row when a full 24-hour volume was recorded."""
    urine_score, urine_text = None, ""
    if bedside.urine_ml is not None and bedside.urine_hours == 24:
        urine_score = next((score for cut, score in URINE_DAY_CUTS if bedside.urine_ml < cut), 0)
        urine_text = f"ปัสสาวะ {bedside.urine_ml:.0f} mL/24 ชม."
    if creatinine is None and urine_score is None:
        return OrganScore("renal", None, note="ไม่มีค่า creatinine หรือปัสสาวะ 24 ชม.")
    creatinine_score = None if creatinine is None else _ascending(creatinine, CREATININE_CUTS)
    basis = " · ".join(t for t in ("" if creatinine is None else f"Creatinine {creatinine:.2f} mg/dL", urine_text) if t)
    score = max(s for s in (creatinine_score, urine_score) if s is not None)
    note = "" if urine_score is not None else "ใช้ปริมาณปัสสาวะได้เมื่อบันทึกครบ 24 ชม."
    return OrganScore("renal", score, basis, note)


def evaluate(values: Mapping, bedside: BedsideAssessment = EMPTY,
             thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS) -> SofaResult:
    def v(name):
        return clean_number(values.get(name))

    platelets, bilirubin, creatinine = v("Platelets"), v("Bilirubin_total"), v("Creatinine")
    organs = {
        "respiratory": _respiratory(v, bedside, thresholds),
        "coagulation": OrganScore("coagulation", None, note="ไม่มีค่าเกล็ดเลือด") if platelets is None
        else OrganScore("coagulation", _descending(platelets, PLATELET_CUTS),
                        f"เกล็ดเลือด {platelets:.0f} ×10³/µL"),
        "liver": OrganScore("liver", None, note="ไม่มีค่า bilirubin") if bilirubin is None
        else OrganScore("liver", _ascending(bilirubin, BILIRUBIN_CUTS),
                        f"Bilirubin {bilirubin:.1f} mg/dL"),
        "cardiovascular": _cardiovascular(v, bedside),
        "cns": _cns(v, bedside),
        "renal": _renal(creatinine, bedside),
    }
    return SofaResult(organs)
