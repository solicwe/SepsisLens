"""View-model: everything the monitor shows, computed by pure functions.

The Streamlit layer only draws what these functions return, so the rules that matter
for safety (what counts as stale, what "end of stream" means, what the risk number is
called) are unit-tested without a browser.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from sepsislens.cdss import clinical_ai_summarizer as summarizer
from sepsislens.cdss.treatment_recommender import TreatmentPlan, fluid_overload_risks, recommend_treatment
from sepsislens.cdss.workup_recommender import WorkupItem, recommend_workup
from sepsislens.domain import care as care_rules
from sepsislens.domain.alert_policy import ACK_REASON_TH, TIER_LABEL_TH, Tier
from sepsislens.domain.assessment import ClinicalAssessment
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.pillars import Finding, Status
from sepsislens.domain.variables import CATALOGUE, VALIDITY_HOURS, Pillar
from sepsislens.ml.explainability import ClinicalExplanation

CURRENT, WAITING, GAP, ENDED = "current", "waiting", "gap", "ended"
VITAL_TILES = ("HR", "MAP", "SBP", "Resp", "O2Sat", "Temp")
SPARK_HOURS = 24
DEFAULT_KEY_LABS = ("Lactate", "WBC", "Creatinine", "Bilirubin_total", "Platelets")
PILLAR_TITLE_TH = {Pillar.SYMPTOMS: "1 · อาการและระดับความรู้สึกตัว", Pillar.EXAM: "2 · ตรวจร่างกายและสัญญาณชีพ",
                   Pillar.LABS: "3 · ผลแล็บและการทำงานของอวัยวะ"}
SIM_STATUS_TH = {"ready": "พร้อมเริ่ม", "running": "กำลังรับข้อมูล", "paused": "หยุดชั่วคราว", "completed": "สิ้นสุดข้อมูลทุกเตียง",
                 "live": "ข้อมูลสด"}


def _lab_name(name: str) -> str:
    """Short clinical name for a canonical variable (Bilirubin_total -> Bilirubin)."""
    return {"Bilirubin_total": "Bilirubin", "Bilirubin_direct": "Direct bilirubin"}.get(name, name)


# ------------------------------------------------------------------ data freshness
@dataclass(frozen=True)
class DataStatus:
    code: str                      # current | waiting | gap | ended
    label_th: str
    stale_labs: tuple = ()         # key labs older than the limit: ((name, age_hours), ...)
    missing_labs: tuple = ()       # key labs never measured
    available: int = 0             # monitored variables with a still-valid value
    expected: int = 0

    @property
    def is_live(self) -> bool:
        return self.code == CURRENT

    @property
    def lab_note_th(self) -> str:
        notes = []
        if self.stale_labs:
            notes.append("ผลแล็บค้างเกินกำหนด: " + ", ".join(f"{_lab_name(n)} ({a} ชม.)" for n, a in self.stale_labs))
        if self.missing_labs:
            notes.append("ยังไม่มีผล: " + ", ".join(_lab_name(n) for n in self.missing_labs))
        return " · ".join(notes)

    @property
    def text_th(self) -> str:
        return " · ".join(part for part in (self.label_th, self.lab_note_th) if part)


def data_status(bed: Mapping, sim_status: str, assessment: Optional[ClinicalAssessment] = None,
                freshness: Optional[Mapping] = None) -> DataStatus:
    """What the freshness badge says. A stale score is never presented as current."""
    current, revealed = bed.get("current_icu_hour"), bed.get("revealed_icu_hour")
    if current is None:
        return DataStatus(WAITING, "รอข้อมูลชั่วโมงแรก")
    if bed.get("stream_ended") and (revealed > current or sim_status == "completed"):
        code, label = ENDED, f"สิ้นสุดข้อมูล (End of Stream) · ข้อมูลล่าสุด ICU ชม.ที่ {current}"
    elif revealed > current:
        code, label = GAP, f"ไม่มีข้อมูลใหม่ {revealed - current} ชม. · ข้อมูลล่าสุด ICU ชม.ที่ {current}"
    else:
        code, label = CURRENT, "ข้อมูลเป็นปัจจุบัน"
    if assessment is None:
        return DataStatus(code, label)
    freshness = freshness or {}
    limit = int(freshness.get("lab_stale_hours", 24))
    key_labs = tuple(freshness.get("key_labs", DEFAULT_KEY_LABS))
    stale, missing = [], []
    for name in key_labs:
        reading = assessment.last_seen.get(name)
        if reading is None:
            missing.append(name)
        elif reading.age_hours > limit:
            stale.append((name, reading.age_hours))
    monitored = [n for n in VALIDITY_HOURS if n in CATALOGUE and n in (*VITAL_TILES, *key_labs)]
    return DataStatus(code, label, tuple(stale), tuple(missing),
                      sum(1 for n in monitored if n in assessment.picture), len(monitored))


# ------------------------------------------------------------------ risk number
@dataclass(frozen=True)
class RiskReadout:
    value_text: str                # "3.9%" or "0.412"
    caption_th: str                # what the number is
    relation_th: str               # "ถึงเกณฑ์แจ้งเตือน" / "ต่ำกว่าเกณฑ์"
    above: bool
    fraction: float                # 0..1 position on the gauge
    threshold_fraction: float
    calibrated: bool
    relative_th: str = ""          # "≈2.2 เท่าของค่าเฉลี่ย ICU ในชุดข้อมูล"


def risk_readout(score: Optional[float], probability: Optional[float], threshold: float,
                 threshold_probability: Optional[float] = None, base_rate: Optional[float] = None) -> Optional[RiskReadout]:
    """The AI number and its honest caption.

    With a calibrator the screen shows the calibrated hourly probability; without one it
    shows the raw score and says it is not a probability.
    """
    if score is None:
        return None
    above = score >= threshold
    relation = "ถึงเกณฑ์แจ้งเตือน" if above else "ต่ำกว่าเกณฑ์แจ้งเตือน"
    if probability is not None and threshold_probability:
        top = max(4 * threshold_probability, probability * 1.15, 1e-6)
        relative = ""
        if base_rate:
            relative = f"≈{probability / base_rate:.1f} เท่าของอัตราเฉลี่ยในชุดข้อมูลที่ใช้ปรับเทียบ"
        return RiskReadout(f"{probability * 100:.1f}%", "ความน่าจะเป็นที่ปรับเทียบแล้ว (ต่อชั่วโมง)", relation, above,
                           min(probability / top, 1.0), min(threshold_probability / top, 1.0), True, relative)
    top = max(min(1.0, 1.6 * threshold), score)
    return RiskReadout(f"{score:.3f}", "คะแนนดิบของโมเดล (ยังไม่ใช่ความน่าจะเป็น)", relation, above,
                       min(score / top, 1.0), min(threshold / top, 1.0), False)


# ------------------------------------------------------------------ ward strip
@dataclass(frozen=True)
class BedTile:
    bed: str
    patient_id: str
    tier: Tier
    tier_label_th: str
    status: DataStatus
    risk_text: str
    alert_pending: bool
    vacant: bool = False


def ward_tiles(snapshot: Mapping, threshold_probability: Optional[float] = None) -> list[BedTile]:
    """Bed strip tiles. In silent mode the AI number and AI alerts are not shown."""
    sim_status = snapshot["state"]["status"]
    silent = bool(snapshot.get("silent"))
    tiles = []
    for bed in snapshot["beds"]:
        tier = Tier[bed.get("tier", "NORMAL")]
        readout = risk_readout(bed["latest_score"], bed.get("latest_probability"), bed["threshold"], threshold_probability)
        risk_text = "" if silent else (readout.value_text if readout else "—")
        tiles.append(BedTile(bed["bed"], bed["patient_id"], tier, TIER_LABEL_TH[tier],
                             data_status(bed, sim_status), risk_text,
                             (not silent and bed["alert_status"] == "active")
                             or (bed.get("sirs_alert") or {}).get("state") == "active"))
    for slot in snapshot.get("vacant_beds", []):
        tiles.append(BedTile(slot["bed"], "", Tier.NORMAL, "เตียงว่าง", DataStatus(WAITING, "เตียงว่าง"), "", False, True))
    return sorted(tiles, key=lambda t: t.bed)


def ward_counts(tiles: Sequence[BedTile]) -> dict:
    occupied = [t for t in tiles if not t.vacant]
    return dict(beds=len(tiles), patients=len(occupied),
                critical=sum(t.tier is Tier.CRITICAL for t in occupied),
                warning=sum(t.tier is Tier.WARNING for t in occupied),
                watch=sum(t.tier is Tier.WATCH for t in occupied),
                pending=sum(t.alert_pending for t in occupied))


# ------------------------------------------------------------------ vital sign tiles
@dataclass(frozen=True)
class VitalTile:
    name: str
    label: str
    unit: str
    value_text: str
    age_hours: Optional[int]
    expired: bool                  # last value is older than its validity window
    abnormal: bool
    spark: tuple                   # last 24 revealed hours, None where not measured
    secondary: str = ""


def _abnormal(name: str, assessment: ClinicalAssessment) -> bool:
    codes = {"HR": ("tachycardia",), "Resp": ("tachypnea",), "Temp": ("temperature",),
             "MAP": ("hypotension", "borderline_pressure"), "SBP": ("hypotension", "borderline_pressure")}
    return any(assessment.pillars.has(code) for code in codes.get(name, ()))


def vital_tiles(history: pd.DataFrame, assessment: ClinicalAssessment) -> list[VitalTile]:
    hours = history["ICULOS"].to_numpy()
    window = history[hours > assessment.hour - SPARK_HOURS]
    tiles = []
    for name in VITAL_TILES:
        variable = CATALOGUE[name]
        seen, valid = assessment.last_seen.get(name), assessment.picture.get(name)
        series = tuple(None if np.isnan(v) else float(v) for v in window[name].to_numpy(dtype=float))
        secondary = ""
        if name == "SBP":
            dbp = assessment.picture.get("DBP")
            secondary = f"/{dbp.value:.0f}" if dbp else ""
        tiles.append(VitalTile(
            name, {"O2Sat": "SpO₂", "Resp": "RR"}.get(name, name), variable.unit,
            variable.format(seen.value) if seen else "—",
            None if seen is None else seen.age_hours, seen is not None and valid is None,
            valid is not None and _abnormal(name, assessment), series, secondary))
    return tiles


# ------------------------------------------------------------------ alert state wording
def alert_stamp(bed: Mapping) -> str:
    """One line on the AI alert of this admission: when, which episode, and what happened to it."""
    if bed.get("silent") or bed.get("alert_hour") is None:
        return ""
    count = bed.get("alert_count") or 1
    text = f"AI แจ้งเตือน ICU ชม.ที่ {bed['alert_hour']}" + (f" (ครั้งที่ {count})" if count > 1 else "")
    state = bed.get("alert_status")
    if state == "active":
        return text + " · รอรับทราบ"
    if state == "expired":
        return text + f" · หมดอายุโดยไม่มีผู้รับทราบ (ชม.ที่ {bed.get('alert_expired_hour')})"
    reason = ACK_REASON_TH.get(bed.get("alert_ack_reason") or "legacy", "")
    snooze = bed.get("alert_snooze_until")
    return text + f" · รับทราบแล้ว: {reason}" + (f" · พักเตือนซ้ำถึง ชม.ที่ {snooze}" if snooze else "")


# ------------------------------------------------------------------ the single next action
@dataclass(frozen=True)
class NextAction:
    text_th: str
    detail_th: str
    source: str
    urgency: str                   # overdue | now | soon


_STEP_PRIORITY = ("confirm_bp", "antimicrobial", "fluid", "fluid_continue", "fluid_individual", "fluid_unrecorded",
                  "vasopressor", "cultures")


def next_action(treatment: Optional[TreatmentPlan], bundle: Optional[care_rules.Bundle], workup: Sequence,
                tier: Tier) -> Optional[NextAction]:
    """The one thing to do next, for the big box at the top of the right column."""
    if bundle is not None:
        item = bundle.next_action
        if item is not None and item.status == care_rules.OVERDUE:
            return NextAction(item.label_th, f"{item.status_th} · {item.detail_th}", item.source, "overdue")
    if treatment is not None and treatment.applicable:
        steps = {s.code: s for s in treatment.steps if s.done_hour is None}
        for code in _STEP_PRIORITY:
            if code in steps:
                step = steps[code]
                return NextAction(step.title_th, step.detail_th, step.source, "now")
    if bundle is not None and bundle.next_action is not None:
        item = bundle.next_action
        return NextAction(item.label_th, f"{item.status_th} · {item.detail_th}", item.source, "soon")
    urgent = [w for w in workup if getattr(w, "urgency", "") == "now"]
    if urgent and tier is not Tier.NORMAL:
        return NextAction(urgent[0].text_th, urgent[0].reason_th, urgent[0].source, "now")
    return None


# ------------------------------------------------------------------ the selected patient
@dataclass(frozen=True)
class PatientScreen:
    bed: Mapping
    status: DataStatus
    assessment: Optional[ClinicalAssessment]
    bedside: BedsideAssessment
    risk: Optional[RiskReadout]
    vitals: tuple = ()
    pillars: Mapping = field(default_factory=dict)      # Pillar -> tuple[Finding]
    workup: tuple = ()
    treatment: Optional[TreatmentPlan] = None
    explanation: Optional[ClinicalExplanation] = None
    explanation_error: str = ""
    summary: Optional[summarizer.ClinicalSummary] = None
    age: Optional[float] = None
    sex_th: str = ""
    bundle: Optional[care_rules.Bundle] = None
    next_action: Optional[NextAction] = None
    silent: bool = False

    @property
    def tier(self) -> Tier:
        return self.assessment.tier.tier if self.assessment else Tier.NORMAL

    @property
    def advice_is_current(self) -> bool:
        """Workup and treatment advice is only offered on live data."""
        return self.status.code == CURRENT


def _ordered_findings(findings: Sequence[Finding]) -> tuple:
    rank = {Status.PRESENT: 0, Status.UNKNOWN: 1, Status.ABSENT: 2}
    return tuple(sorted(findings, key=lambda f: rank[f.status]))


def patient_screen(view: Mapping, sim_status: str, *, freshness: Optional[Mapping] = None,
                   workup_windows: Optional[Mapping] = None, thresholds=None,
                   explanation: Optional[ClinicalExplanation] = None, explanation_error: str = "",
                   threshold_probability: Optional[float] = None, base_rate: Optional[float] = None,
                   narrative_provider=None, antibiogram: Optional[Mapping] = None) -> PatientScreen:
    """Assemble the whole right-hand side of the monitor for one bed."""
    bed, assessment, history = view["bed"], view.get("assessment"), view.get("history")
    silent = bool(bed.get("silent"))
    status = data_status(bed, sim_status, assessment, freshness)
    risk = None if silent else risk_readout(bed["latest_score"], bed.get("latest_probability"), bed["threshold"],
                                            threshold_probability, base_rate)
    if silent:
        explanation, explanation_error = None, "โหมดเงียบ: ไม่แสดงคะแนนและเหตุผลของ AI"
    if assessment is None or history is None:
        return PatientScreen(bed, status, None, view.get("bedside") or BedsideAssessment(), risk, silent=silent)
    kwargs = {} if thresholds is None else {"thresholds": thresholds}
    workup = recommend_workup(assessment, workup_windows, **kwargs)
    age = assessment.value("Age")
    treatment = recommend_treatment(assessment, age, antibiogram=dict(antibiogram or {}), **kwargs)
    gender = assessment.value("Gender")
    lactate = assessment.last_seen.get("Lactate")
    pillars = assessment.pillars
    bundle = care_rules.bundle(
        assessment.care, hour=assessment.hour, pathway=treatment.pathway,
        hypoperfusion=pillars.hypoperfusion_confirmed,
        hypotension=pillars.has("hypotension") and not pillars.hypotension_unconfirmed,
        lactate_hour=None if lactate is None else lactate.hour, weight_kg=assessment.bedside.weight_kg,
        fluid_caution=tuple(fluid_overload_risks(assessment)), on_vasopressor=assessment.bedside.on_vasopressor)
    live = status.code == CURRENT
    action = next_action(treatment, bundle, workup, assessment.tier.tier) if live else None
    facts = summarizer.build_facts(
        assessment, bed=bed["bed"], score=None if silent else bed["latest_score"], threshold=bed["threshold"],
        p_calibrated=None if silent else bed.get("latest_probability"),
        first_alert_hour=None if silent else bed.get("first_alert_hour"),
        explanation_headline=explanation.headline_th if explanation else "",
        workup=workup if status.code == CURRENT else (), treatment=treatment if status.code == CURRENT else None,
        data_status_th=status.text_th, silent=silent)
    return PatientScreen(
        bed, status, assessment, view.get("bedside") or assessment.bedside, risk,
        tuple(vital_tiles(history, assessment)),
        {pillar: _ordered_findings(assessment.pillars.of(pillar)) for pillar in PILLAR_TITLE_TH},
        workup, treatment, explanation, explanation_error,
        summarizer.summarize(facts, narrative_provider), age,
        "" if gender is None else ("ชาย" if gender == 1 else "หญิง"),
        bundle if bundle.time_zero is not None else None, action, silent)


# ------------------------------------------------------------------ wall display
@dataclass(frozen=True)
class WallCard:
    bed: str
    patient_id: str
    tier: Tier
    tier_label_th: str
    risk_text: str
    action_th: str
    action_urgency: str
    clock_th: str
    status: DataStatus


def wall_card(screen: PatientScreen) -> WallCard:
    """Large-type summary of one bed for the wall display (read from 1.5 m or more)."""
    bed = screen.bed
    action = screen.next_action
    if not screen.advice_is_current:
        action_text, urgency = screen.status.label_th, "soon"
    elif action is None:
        action_text, urgency = "", "soon"
    else:
        action_text, urgency = action.text_th, action.urgency
    clock = ""
    if screen.bundle is not None:
        overdue = len(screen.bundle.overdue)
        clock = f"Sepsis +{screen.bundle.elapsed} ชม." + (f" · เลยกำหนด {overdue}" if overdue else "")
    label = screen.assessment.tier.label_th if screen.assessment else "รอข้อมูล"
    return WallCard(bed["bed"], bed["patient_id"], screen.tier, label,
                    "" if screen.risk is None else screen.risk.value_text, action_text, urgency, clock, screen.status)


# ------------------------------------------------------------------ timeline series
def timeline_frames(bed: Mapping, history: Optional[pd.DataFrame], labs: Sequence[str] = ("Lactate", "WBC", "Creatinine")
                    ) -> dict:
    """Series for the clinical timeline. Only revealed hours are present in `bed`."""
    scores = pd.DataFrame(bed.get("trend") or [], columns=["iculos", "score_raw", "p_calibrated"])
    screens = pd.DataFrame(bed.get("assessment_trend") or [],
                           columns=["iculos", "sirs_lower", "sirs_upper", "sirs_decision", "qsofa_lower",
                                    "qsofa_upper", "sofa_known", "tier"])
    events = []
    if history is not None:
        for name in labs:
            if name in history.columns:
                measured = history.loc[history[name].notna(), ["ICULOS", name]]
                events += [dict(iculos=int(h), lab=name, value=float(v)) for h, v in measured.to_numpy()]
    return dict(scores=scores, screens=screens, labs=pd.DataFrame(events, columns=["iculos", "lab", "value"]))
