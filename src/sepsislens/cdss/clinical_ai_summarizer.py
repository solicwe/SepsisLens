"""Three-line shift-handover summary for doctors and nurses.

Default path is deterministic: each line is assembled from `facts`, and every number
in a fact is copied from the patient's stored values, so the summary cannot
hallucinate.

Optional path: a `NarrativeProvider` (for example Gemini, see `llm_gemini.py`) may
rewrite the same facts as prose. Its output is accepted only if every number it
contains also appears in the facts it cites and it cites every fact. Anything else
is discarded and the deterministic lines are shown with the reason.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Optional, Protocol, Sequence

from sepsislens import DISCLAIMER_TH
from sepsislens.domain.assessment import ClinicalAssessment
from sepsislens.domain.variables import CATALOGUE

from .treatment_recommender import TreatmentPlan
from .workup_recommender import NOW, WorkupItem

KEY_VALUES = ("HR", "MAP", "SBP", "Resp", "Temp", "O2Sat", "WBC", "Lactate", "Creatinine")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class NarrativeProvider(Protocol):
    def describe(self, facts: Mapping[str, str]) -> Sequence[Mapping]:
        """Return paragraphs: [{'text': str, 'evidence': [fact ids]}]. May raise."""


class NarrativeRejected(ValueError):
    """The provider's text failed a guardrail; the message is safe to show."""


@dataclass(frozen=True)
class ClinicalSummary:
    lines: tuple                 # situation, findings, action
    facts: Mapping
    source: str                  # "rule" or "llm"
    note_th: str = ""
    disclaimer_th: str = DISCLAIMER_TH

    def to_dict(self) -> dict:
        return dict(lines=list(self.lines), facts=dict(self.facts), source=self.source,
                    note_th=self.note_th, disclaimer_th=self.disclaimer_th)


def _score_text(score: Optional[float], threshold: float, p_calibrated: Optional[float]) -> str:
    if score is None:
        return "ยังไม่มีคะแนน AI"
    relation = "ถึงเกณฑ์" if score >= threshold else "ต่ำกว่าเกณฑ์"
    if p_calibrated is not None:
        return f"AI ความเสี่ยง {p_calibrated * 100:.1f}% ({relation})"
    return f"AI คะแนนดิบ {score:.3f} ({relation} {threshold:.3f})"


def build_facts(assessment: ClinicalAssessment, *, bed: str, score: Optional[float], threshold: float,
                p_calibrated: Optional[float] = None, first_alert_hour: Optional[int] = None,
                explanation_headline: str = "", workup: Sequence[WorkupItem] = (),
                treatment: Optional[TreatmentPlan] = None, data_status_th: str = "", silent: bool = False) -> dict:
    sirs, qsofa, sofa = assessment.sirs, assessment.qsofa, assessment.sofa

    def bounded(lower, upper, top):
        return f"{lower}/{top}" if lower == upper else f"{lower}–{upper}/{top} (ข้อมูลไม่ครบ)"

    values = []
    for name in KEY_VALUES:
        reading = assessment.picture.get(name)
        if reading is not None:
            variable = CATALOGUE[name]
            age = "" if reading.age_hours == 0 else f" ({reading.age_hours} ชม.ก่อน)"
            values.append(f"{name} {variable.format(reading.value)}{age}")
    facts = {
        "situation": f"เตียง {bed} · ICU ชม.ที่ {assessment.hour} · {assessment.tier.label_th} · "
                     + ("โหมดเงียบ: ไม่แสดงคะแนน AI" if silent else _score_text(score, threshold, p_calibrated)),
        "scores": f"SIRS {bounded(sirs.score_lower, sirs.score_upper, 4)} · "
                  f"qSOFA {bounded(qsofa.score_lower, qsofa.score_upper, 3)} · "
                  f"SOFA ที่ทราบ {sofa.total_known} จาก {len(sofa.known)} ระบบ",
        "values": "ค่าล่าสุด: " + (" · ".join(values) if values else "ยังไม่มีค่าที่ใช้ได้"),
    }
    if first_alert_hour is not None:
        facts["alert"] = f"AI แจ้งเตือนครั้งแรก ICU ชม.ที่ {first_alert_hour}"
    if assessment.tier.reasons:
        facts["reasons"] = "เหตุที่ขึ้นระดับนี้: " + " · ".join(assessment.tier.reasons[:4])
    if explanation_headline:
        facts["explanation"] = explanation_headline
    urgent = [item.text_th for item in workup if item.urgency == NOW][:3]
    if urgent:
        facts["workup"] = "ส่งตรวจด่วน: " + " · ".join(urgent)
    if treatment is not None and treatment.applicable:
        facts["treatment"] = "แนวทาง SSC 2026: " + treatment.headline_th
    if data_status_th:
        facts["data"] = "สถานะข้อมูล: " + data_status_th
    return facts


def rule_lines(facts: Mapping[str, str]) -> tuple:
    findings = " · ".join(facts[k] for k in ("scores", "values") if k in facts)
    action = " · ".join(facts[k] for k in ("workup", "treatment") if k in facts)
    if not action:
        action = facts.get("data") or "ยังไม่มีข้อเสนอเร่งด่วน: เฝ้าระวังตามรอบ"
    elif "data" in facts:
        action += " · " + facts["data"]
    return facts["situation"], findings, action


def validate_narrative(paragraphs, facts: Mapping[str, str]) -> tuple:
    """Guardrail for provider text. Returns the paragraph texts or raises NarrativeRejected."""
    if not isinstance(paragraphs, (list, tuple)) or not 1 <= len(paragraphs) <= 3:
        raise NarrativeRejected("รูปแบบสรุปจาก LLM ไม่ถูกต้อง")
    covered, texts = set(), []
    for paragraph in paragraphs:
        text = paragraph.get("text") if isinstance(paragraph, Mapping) else None
        evidence = paragraph.get("evidence") if isinstance(paragraph, Mapping) else None
        if (not isinstance(text, str) or not text.strip() or len(text) > 1400
                or not isinstance(evidence, (list, tuple)) or not evidence
                or not all(isinstance(e, str) and e in facts for e in evidence)):
            raise NarrativeRejected("สรุปจาก LLM ไม่อ้างอิงข้อเท็จจริงที่ให้ไว้")
        allowed = set(_NUMBER.findall(" ".join(facts[e] for e in evidence)))
        extra = set(_NUMBER.findall(text)) - allowed
        if extra:
            raise NarrativeRejected("สรุปจาก LLM มีตัวเลขที่ไม่ตรงกับข้อมูลผู้ป่วย จึงไม่นำมาแสดง")
        covered.update(evidence)
        texts.append(text.strip())
    if covered != set(facts):
        raise NarrativeRejected("สรุปจาก LLM ไม่ครอบคลุมข้อเท็จจริงทั้งหมด")
    return tuple(texts)


def summarize(facts: Mapping[str, str], provider: Optional[NarrativeProvider] = None) -> ClinicalSummary:
    if provider is None:
        return ClinicalSummary(rule_lines(facts), facts, "rule")
    try:
        return ClinicalSummary(validate_narrative(provider.describe(dict(facts)), facts), facts, "llm",
                               "สรุปโดย LLM จากข้อเท็จจริงของระบบ โปรดตรวจกับข้อมูลต้นทาง")
    except NarrativeRejected as exc:
        note = str(exc)
    except Exception:
        # Provider errors may contain credentials or patient data: never surface them.
        note = "เรียก LLM ไม่สำเร็จ จึงแสดงสรุปตามกฎ"
    return ClinicalSummary(rule_lines(facts), facts, "rule", note)
