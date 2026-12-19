"""Clinical Explanation Translator: exact TreeSHAP -> what a doctor at the bedside can use.

Input is the attribution dict from `BaseSepsisPredictor.explain_latest` (raw log-odds
per feature). Output separates four things that a raw SHAP table mixes together:

  drivers     measured physiology that pushed the score up or down, in Thai, with the
              patient's actual value and how old it is
  unmeasured  features the model leaned on although they were never measured for this
              patient (the model saw a population median). They are reported as
              "ยังไม่ได้วัด", never as a finding about the patient.
  context     admission context (ICU hour, unit, age, sex). It can move the score but
              a clinician cannot act on it, so it never appears in the headline.
  stale       measured drivers whose value is older than its validity window: the model still
              uses them, but they are not a reason "now" and never reach the headline (V3)
  by_system   net contribution grouped by organ system

V3 (red-team audit): in a third of first alerts the single largest push came from admission
context, which the headline never named, so the doctor was shown the second-best reason.
When context leads, the headline now says so first, in plain Thai.

Wording rule: a value is called high/low/fast only when it crosses a published
criterion in `domain.thresholds`. Otherwise the plain number is shown. SHAP describes
the model, not the cause of illness; the notice says so on every explanation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Optional

from sepsislens.domain import sofa as sofa_rules
from sepsislens.domain.thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds
from sepsislens.domain.variables import (CATALOGUE, NON_ACTIONABLE_FEATURES, SYSTEM_LABEL_TH, VALIDITY_HOURS,
                                        System)

NOTICE_TH = ("คำอธิบายนี้บอกว่าโมเดลให้น้ำหนักกับข้อมูลใด (TreeSHAP) "
             "ไม่ใช่การยืนยันสาเหตุของโรค โปรดประเมินร่วมกับอาการผู้ป่วย")

_ENGINEERED = re.compile(r"^(?P<base>[A-Za-z0-9_]+?)_(?P<kind>delta(?P<hours>\d+)h|mean\d+h|min\d+h|max\d+h|std\d+h|change)$")
_DERIVED = {
    "ShockIndex": ("Shock index (HR/SBP)", ("HR", "SBP"), System.VITALS, 2),
    "PulsePressure": ("Pulse pressure", ("SBP", "DBP"), System.VITALS, 0),
    "SF_ratio": ("SpO₂/FiO₂", ("O2Sat", "FiO2"), System.RESPIRATORY, 0),
    "BUN_Creatinine": ("BUN/Creatinine", ("BUN", "Creatinine"), System.RENAL, 1),
    "SIRS_count": ("จำนวนข้อ SIRS ที่เข้าเกณฑ์", ("HR", "Temp", "Resp", "WBC"), System.VITALS, 0),
    "qSOFA_partial": ("qSOFA (หายใจ + SBP)", ("Resp", "SBP"), System.VITALS, 0),
    "Hypotension": ("ความดันโลหิตต่ำ", ("MAP", "SBP"), System.VITALS, 0),
    "SOFA_coagulation": ("SOFA การแข็งตัวของเลือด", ("Platelets",), System.COAGULATION, 0),
    "SOFA_liver": ("SOFA ตับ", ("Bilirubin_total",), System.HEPATIC, 0),
    "SOFA_renal": ("SOFA ไต", ("Creatinine",), System.RENAL, 0),
    "SOFA_cardiovascular": ("SOFA ไหลเวียนเลือด", ("MAP",), System.VITALS, 0),
    "SOFA_respiratory": ("SOFA หายใจ", ("O2Sat", "FiO2"), System.RESPIRATORY, 0),
    "SOFA_partial": ("SOFA รวมเท่าที่ทราบ", ("Platelets", "Bilirubin_total", "Creatinine", "MAP"), System.PERFUSION, 0),
}
_KIND_TH = {"mean": "ค่าเฉลี่ย", "min": "ค่าต่ำสุด", "max": "ค่าสูงสุด", "std": "ความแปรปรวน"}


@dataclass(frozen=True)
class Driver:
    feature: str
    label_th: str
    system: System
    phrase_th: str                 # ready to show: "ชีพจรเร็ว 112 /นาที"
    contribution: float            # log-odds; positive raises the score
    measured: bool
    age_hours: Optional[int] = None
    actionable: bool = True

    @property
    def raises_risk(self) -> bool:
        return self.contribution > 0

    def to_dict(self) -> dict:
        return dict(feature=self.feature, label_th=self.label_th, system=self.system.value,
                    phrase_th=self.phrase_th, contribution=self.contribution, measured=self.measured,
                    age_hours=self.age_hours, actionable=self.actionable)


@dataclass(frozen=True)
class ClinicalExplanation:
    iculos: int
    headline_th: str
    raising: tuple                 # measured, actionable drivers that raise the score
    lowering: tuple                # measured, actionable drivers that lower it
    unmeasured: tuple              # the model used a median: not a patient finding
    context: tuple                 # non-actionable admission context
    by_system: Mapping = field(default_factory=dict)
    notice_th: str = NOTICE_TH
    stale: tuple = ()              # measured, but older than the validity window
    context_leads: bool = False    # the largest single push is admission context

    def to_dict(self) -> dict:
        return dict(iculos=self.iculos, headline_th=self.headline_th,
                    raising=[d.to_dict() for d in self.raising], lowering=[d.to_dict() for d in self.lowering],
                    unmeasured=[d.to_dict() for d in self.unmeasured], context=[d.to_dict() for d in self.context],
                    stale=[d.to_dict() for d in self.stale], context_leads=self.context_leads,
                    by_system=dict(self.by_system), notice_th=self.notice_th)


def qualify(name: str, value: float, t: ClinicalThresholds = DEFAULT_THRESHOLDS) -> str:
    """Thai qualifier when the value crosses a published criterion, otherwise ''."""
    rules = {
        "HR": lambda v: "เร็ว" if v > t.sirs_hr else "",
        "Resp": lambda v: "เร็ว" if v > t.sirs_rr else "",
        "Temp": lambda v: "สูง (ไข้)" if v > t.sirs_temp_high else "ต่ำ" if v < t.sirs_temp_low else "",
        "MAP": lambda v: "ต่ำ" if v < t.hypotension_map else "ปริ่ม" if v < t.borderline_map else "",
        "SBP": lambda v: "ต่ำ" if v < t.hypotension_sbp else "ปริ่ม" if v <= t.borderline_sbp else "",
        "WBC": lambda v: "สูง" if v > t.sirs_wbc_high else "ต่ำ" if v < t.sirs_wbc_low else "",
        "PaCO2": lambda v: "ต่ำ" if v < t.sirs_paco2 else "",
        "Lactate": lambda v: "สูงมาก" if v >= t.lactate_high else "สูง" if v > t.lactate_elevated else "",
        "Creatinine": lambda v: "สูง" if v >= sofa_rules.CREATININE_CUTS[0] else "",
        "Bilirubin_total": lambda v: "สูง" if v >= sofa_rules.BILIRUBIN_CUTS[0] else "",
        "Platelets": lambda v: "ต่ำ" if v < sofa_rules.PLATELET_CUTS[0] else "",
        "PTT": lambda v: "ยาว" if v > t.aptt_prolonged else "",
    }
    rule = rules.get(name)
    return rule(value) if rule else ""


def _raw_phrase(name: str, value: float) -> str:
    variable = CATALOGUE[name]
    qualifier = qualify(name, value)
    label = {"HR": "ชีพจร", "Resp": "หายใจ", "Temp": "อุณหภูมิ", "WBC": "WBC", "MAP": "MAP", "SBP": "SBP"}.get(
        name, variable.label_th)
    unit = f" {variable.unit}" if variable.unit and variable.unit != "fraction" else ""
    return f"{label}{qualifier} {variable.format(value)}{unit}".replace("  ", " ")


def _describe(feature: str, value: float) -> tuple[str, System, tuple, str]:
    """(label, system, base variables, phrase) for a raw, derived or trend feature."""
    if feature in CATALOGUE:
        variable = CATALOGUE[feature]
        return variable.label_th, variable.system, (feature,), _raw_phrase(feature, value)
    if feature in _DERIVED:
        label, bases, system, decimals = _DERIVED[feature]
        return label, system, bases, f"{label} {value:.{decimals}f}"
    match = _ENGINEERED.match(feature)
    if match and match.group("base") in CATALOGUE:
        variable = CATALOGUE[match.group("base")]
        kind, unit = match.group("kind"), f" {variable.unit}" if variable.unit else ""
        if kind.startswith("delta"):
            phrase = f"{variable.label_th}เปลี่ยน {value:+.{variable.decimals}f}{unit} ใน {match.group('hours')} ชม."
        elif kind == "change":
            phrase = f"{variable.label_th}เปลี่ยน {value:+.{max(variable.decimals, 1)}f}{unit} จากผลครั้งก่อน"
        else:
            hours = re.search(r"\d+", kind).group()
            stat = _KIND_TH[re.match(r"[a-z]+", kind).group()]
            phrase = f"{stat}{variable.label_th} {hours} ชม. {value:.{max(variable.decimals, 1)}f}{unit}"
        return f"{variable.label_th} ({kind})", variable.system, (variable.name,), phrase
    return feature, System.ADMINISTRATIVE, (), f"{feature} {value:g}"


def _join_th(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " ร่วมกับ " + items[-1] if len(items) == 2 else \
        ", ".join(items[:-1]) + " และ " + items[-1]


def translate(explanation: Mapping, top_n: int = 3, min_abs_contribution: float = 0.01) -> ClinicalExplanation:
    """Turn a TreeSHAP attribution into a clinical explanation. Never invents a value."""
    ages: Mapping = explanation.get("hours_since_measured") or {}
    raising, lowering, unmeasured, context, stale = [], [], [], [], []
    by_system: dict[str, float] = {}
    for item in explanation["attributions"]:
        feature, value, contribution = item["feature"], float(item["value"]), float(item["contribution"])
        if abs(contribution) < min_abs_contribution:
            continue
        label, system, bases, phrase = _describe(feature, value)
        actionable = not any(base in NON_ACTIONABLE_FEATURES for base in bases) and bool(bases)
        if not actionable:
            context.append(Driver(feature, label, system, phrase, contribution, True, None, False))
            continue
        base_ages = [ages.get(base) for base in bases]
        measured = any(age is not None for age in base_ages) and not (value != value)     # NaN value = not measured
        if not measured:
            names = _join_th([CATALOGUE[b].label_th for b in bases if ages.get(b) is None] or [label])
            unmeasured.append(Driver(feature, label, system, f"ยังไม่ได้วัด {names}", contribution, False))
            continue
        age = min(a for a in base_ages if a is not None)
        if age > 0:
            phrase = f"{phrase} (วัดเมื่อ {age} ชม.ก่อน)"
        driver = Driver(feature, label, system, phrase, contribution, True, age)
        limits = [VALIDITY_HOURS[b] for b in bases if b in VALIDITY_HOURS]
        if limits and age > max(limits):
            stale.append(driver)
            continue
        (raising if contribution > 0 else lowering).append(driver)
        key = SYSTEM_LABEL_TH[system]
        by_system[key] = by_system.get(key, 0.0) + contribution
    raising.sort(key=lambda d: -d.contribution)
    lowering.sort(key=lambda d: d.contribution)
    context.sort(key=lambda d: -abs(d.contribution))
    stale.sort(key=lambda d: -abs(d.contribution))
    # One line per missing measurement: several features can share the same unmeasured input.
    merged: dict[str, Driver] = {}
    for driver in unmeasured:
        if driver.phrase_th in merged:
            previous = merged[driver.phrase_th]
            driver = Driver(previous.feature, previous.label_th, previous.system, previous.phrase_th,
                            previous.contribution + driver.contribution, False)
        merged[driver.phrase_th] = driver
    unmeasured = sorted(merged.values(), key=lambda d: -abs(d.contribution))

    # Headline: the strongest driver of each underlying measurement, so one fever is not listed twice.
    top, used = [], set()
    for driver in raising:
        bases = frozenset(_describe(driver.feature, 0.0)[2])
        if bases & used:
            continue
        used |= bases
        top.append(driver.phrase_th)
        if len(top) == top_n:
            break
    strongest_context = max((d.contribution for d in context), default=0.0)
    strongest_measured = max((d.contribution for d in raising), default=0.0)
    context_leads = strongest_context > 0 and strongest_context > strongest_measured
    if top:
        headline = "คะแนนความเสี่ยงสูงขึ้นจาก " + _join_th(top)
        if context_leads:
            lead = max(context, key=lambda d: d.contribution)
            headline = (f"ปัจจัยที่ดันคะแนนมากที่สุดคือบริบทการรับไว้ ({lead.label_th}) ซึ่งไม่ใช่อาการของผู้ป่วย · "
                        + headline.replace("คะแนนความเสี่ยงสูงขึ้นจาก", "ค่าที่วัดได้ที่ดันคะแนนขึ้น:"))
    elif context and context[0].contribution > 0:
        headline = ("คะแนนขณะนี้ไม่ได้มาจากความผิดปกติของสัญญาณชีพหรือผลแล็บที่วัดได้ "
                    f"ปัจจัยหลักเป็นบริบทการรับไว้ ({context[0].label_th})")
    else:
        headline = "ยังไม่พบสัญญาณชีพหรือผลแล็บที่วัดได้ซึ่งดันคะแนนความเสี่ยงขึ้นอย่างมีนัยสำคัญ"
    if unmeasured:
        headline += f" · มีข้อมูลสำคัญที่ยังไม่ได้วัด {len(unmeasured)} รายการ"
    if any(d.contribution > 0 for d in stale):
        headline += f" · โมเดลยังใช้ค่าเก่าเกินช่วงใช้งาน {sum(d.contribution > 0 for d in stale)} รายการ (ไม่นับเป็นเหตุผล)"
    return ClinicalExplanation(
        iculos=int(explanation["iculos"]), headline_th=headline, raising=tuple(raising),
        lowering=tuple(lowering), unmeasured=tuple(unmeasured), context=tuple(context),
        by_system=dict(sorted(by_system.items(), key=lambda kv: -abs(kv[1]))),
        stale=tuple(stale), context_leads=context_leads)
