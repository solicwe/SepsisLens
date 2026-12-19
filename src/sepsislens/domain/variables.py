"""Canonical clinical variable catalogue: the vocabulary every layer shares.

Names of the 40 model inputs are the PhysioNet/CinC Challenge 2019 column names,
kept verbatim so the frozen model sees the feature order it was trained on.
Extended variables (GCS, PaO2, urine output, weight, bands) are optional: datasets
that have them fill them, datasets that lack them leave them missing.

Plausibility bounds are the OUTLIER_LOW / OUTLIER_HIGH columns of the published
MIMIC-Extract table (Wang et al., ACM CHIL 2020, arXiv:1907.08322; identical in
Harutyunyan et al., Sci Data 2019). A value outside them is physically impossible
and is rejected at ingestion. Variables the table does not cover have no bounds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional


class Pillar(str, Enum):
    """The three assessment pillars described by the consulting intensivist."""

    SYMPTOMS = "symptoms"        # Pillar 1: symptoms and neurological status
    EXAM = "exam_vitals"         # Pillar 2: physical examination and vital signs
    LABS = "labs_organ"          # Pillar 3: laboratory and organ dysfunction markers
    CONTEXT = "context"          # demographics and administrative context


class System(str, Enum):
    VITALS = "vitals"
    RESPIRATORY = "respiratory"
    ACID_BASE = "acid_base"
    RENAL = "renal"
    HEPATIC = "hepatic"
    COAGULATION = "coagulation"
    HEMATOLOGY = "hematology"
    PERFUSION = "perfusion"
    METABOLIC = "metabolic"
    CARDIAC = "cardiac"
    NEUROLOGICAL = "neurological"
    DEMOGRAPHIC = "demographic"
    ADMINISTRATIVE = "administrative"


SYSTEM_LABEL_TH = {
    System.VITALS: "สัญญาณชีพ",
    System.RESPIRATORY: "ระบบหายใจ",
    System.ACID_BASE: "สมดุลกรด-ด่าง",
    System.RENAL: "ไต",
    System.HEPATIC: "ตับ",
    System.COAGULATION: "การแข็งตัวของเลือด",
    System.HEMATOLOGY: "เม็ดเลือด",
    System.PERFUSION: "การกำซาบเนื้อเยื่อ",
    System.METABOLIC: "เมตาบอลิก/เกลือแร่",
    System.CARDIAC: "หัวใจ",
    System.NEUROLOGICAL: "ระบบประสาท",
    System.DEMOGRAPHIC: "ข้อมูลพื้นฐาน",
    System.ADMINISTRATIVE: "ข้อมูลการรับไว้",
}


@dataclass(frozen=True)
class Variable:
    name: str
    pillar: Pillar
    system: System
    unit: str
    label_th: str
    label_en: str
    low: Optional[float] = None      # reject below (physically impossible)
    high: Optional[float] = None     # reject above (physically impossible)
    decimals: int = 0

    def is_plausible(self, value: float) -> bool:
        if value is None or not math.isfinite(value):
            return False
        if self.low is not None and value < self.low:
            return False
        if self.high is not None and value > self.high:
            return False
        return True

    def format(self, value: Optional[float]) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "—"
        return f"{value:.{self.decimals}f}"


def _v(name, pillar, system, unit, th, en, low=None, high=None, decimals=0) -> Variable:
    return Variable(name, pillar, system, unit, th, en, low, high, decimals)


E, L, C = Pillar.EXAM, Pillar.LABS, Pillar.CONTEXT

# Order matters: this is the exact 40-feature order of the frozen model.
MODEL_VARIABLES: tuple[Variable, ...] = (
    _v("HR", E, System.VITALS, "/min", "ชีพจร", "Heart rate", 0, 390),
    _v("O2Sat", E, System.RESPIRATORY, "%", "SpO₂", "Pulse oximetry", 0, 150),
    _v("Temp", E, System.VITALS, "°C", "อุณหภูมิ", "Temperature", 14.2, 47, 1),
    _v("SBP", E, System.VITALS, "mmHg", "ความดันซิสโตลิก", "Systolic BP", 0, 375),
    _v("MAP", E, System.VITALS, "mmHg", "ความดันเฉลี่ย (MAP)", "Mean arterial pressure", 0, 375),
    _v("DBP", E, System.VITALS, "mmHg", "ความดันไดแอสโตลิก", "Diastolic BP", 0, 375),
    _v("Resp", E, System.RESPIRATORY, "/min", "อัตราการหายใจ", "Respiratory rate", 0, 330),
    _v("EtCO2", E, System.RESPIRATORY, "mmHg", "EtCO₂", "End-tidal CO2"),
    _v("BaseExcess", L, System.ACID_BASE, "mmol/L", "Base excess", "Base excess", decimals=1),
    _v("HCO3", L, System.ACID_BASE, "mmol/L", "ไบคาร์บอเนต", "Bicarbonate", 0, 66, 1),
    _v("FiO2", L, System.RESPIRATORY, "fraction", "FiO₂", "Fraction of inspired oxygen", 0.2, 1.1, 2),
    _v("pH", L, System.ACID_BASE, "", "pH", "Arterial pH", 6.3, 10, 2),
    _v("PaCO2", L, System.RESPIRATORY, "mmHg", "PaCO₂", "Arterial pCO2", 0, 220),
    _v("SaO2", L, System.RESPIRATORY, "%", "SaO₂", "Arterial O2 saturation", 0, 150),
    _v("AST", L, System.HEPATIC, "IU/L", "AST", "Aspartate aminotransferase", 0, 22000),
    _v("BUN", L, System.RENAL, "mg/dL", "BUN", "Blood urea nitrogen", 0, 275),
    _v("Alkalinephos", L, System.HEPATIC, "IU/L", "Alkaline phosphatase", "Alkaline phosphatase", 0, 4000),
    _v("Calcium", L, System.METABOLIC, "mg/dL", "แคลเซียม", "Calcium", decimals=1),
    _v("Chloride", L, System.METABOLIC, "mmol/L", "คลอไรด์", "Chloride", 0, 200),
    _v("Creatinine", L, System.RENAL, "mg/dL", "Creatinine", "Creatinine", 0, 66, 2),
    _v("Bilirubin_direct", L, System.HEPATIC, "mg/dL", "Direct bilirubin", "Direct bilirubin", decimals=1),
    _v("Glucose", L, System.METABOLIC, "mg/dL", "น้ำตาลในเลือด", "Glucose", 0, 2200),
    _v("Lactate", L, System.PERFUSION, "mmol/L", "Lactate", "Lactate", 0, 33, 1),
    _v("Magnesium", L, System.METABOLIC, "mmol/dL", "แมกนีเซียม", "Magnesium", 0, 22, 1),
    _v("Phosphate", L, System.METABOLIC, "mg/dL", "ฟอสเฟต", "Phosphate", 0, 22, 1),
    _v("Potassium", L, System.METABOLIC, "mmol/L", "โพแทสเซียม", "Potassium", 0, 15, 1),
    _v("Bilirubin_total", L, System.HEPATIC, "mg/dL", "Total bilirubin", "Total bilirubin", 0, 66, 1),
    _v("TroponinI", L, System.CARDIAC, "ng/mL", "Troponin I", "Troponin I", 0, 575, 2),
    _v("Hct", L, System.HEMATOLOGY, "%", "Hematocrit", "Hematocrit", 0, 100, 1),
    _v("Hgb", L, System.HEMATOLOGY, "g/dL", "Hemoglobin", "Hemoglobin", 0, 30, 1),
    _v("PTT", L, System.COAGULATION, "s", "aPTT", "Partial thromboplastin time", 0, 150, 1),
    _v("WBC", L, System.HEMATOLOGY, "×10³/µL", "เม็ดเลือดขาว (WBC)", "White blood cell count", 0, 1100, 1),
    _v("Fibrinogen", L, System.COAGULATION, "mg/dL", "Fibrinogen", "Fibrinogen"),
    _v("Platelets", L, System.COAGULATION, "×10³/µL", "เกล็ดเลือด", "Platelets", 0, 2200),
    _v("Age", C, System.DEMOGRAPHIC, "ปี", "อายุ", "Age", 0, 130),
    _v("Gender", C, System.DEMOGRAPHIC, "", "เพศ (0=หญิง, 1=ชาย)", "Gender (0 female, 1 male)", 0, 1),
    _v("Unit1", C, System.ADMINISTRATIVE, "", "รับไว้ที่ MICU", "MICU indicator", 0, 1),
    _v("Unit2", C, System.ADMINISTRATIVE, "", "รับไว้ที่ SICU", "SICU indicator", 0, 1),
    _v("HospAdmTime", C, System.ADMINISTRATIVE, "ชม.", "เวลารับเข้า รพ. เทียบกับ ICU", "Hours between hospital and ICU admission"),
    _v("ICULOS", C, System.ADMINISTRATIVE, "ชม.", "ชั่วโมงใน ICU", "ICU length of stay (hours)", 1, None),
)

# Optional variables richer datasets (MIMIC-IV, eICU, Thai hospital data) can supply.
EXTENDED_VARIABLES: tuple[Variable, ...] = (
    _v("GCS", Pillar.SYMPTOMS, System.NEUROLOGICAL, "", "Glasgow Coma Scale", "Glasgow Coma Scale", 3, 15),
    _v("PaO2", L, System.RESPIRATORY, "mmHg", "PaO₂", "Arterial pO2", 0, 800),
    _v("Bands", L, System.HEMATOLOGY, "%", "Band form", "Immature neutrophils", 0, 100),
    _v("UrineOutput", L, System.RENAL, "mL/kg/h", "ปัสสาวะ", "Urine output", 0, 50, 2),
    _v("Weight", C, System.DEMOGRAPHIC, "kg", "น้ำหนัก", "Body weight", 1, 500, 1),
    _v("Height", C, System.DEMOGRAPHIC, "cm", "ส่วนสูง", "Height", 30, 260),
)

MODEL_FEATURES: tuple[str, ...] = tuple(v.name for v in MODEL_VARIABLES)
EXTENDED_FEATURES: tuple[str, ...] = tuple(v.name for v in EXTENDED_VARIABLES)
CATALOGUE: Mapping[str, Variable] = {v.name: v for v in MODEL_VARIABLES + EXTENDED_VARIABLES}

VITAL_SIGNS: tuple[str, ...] = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2")
STATIC_FEATURES: tuple[str, ...] = ("Age", "Gender", "Unit1", "Unit2", "HospAdmTime")
LAB_FEATURES: tuple[str, ...] = tuple(
    v.name for v in MODEL_VARIABLES if v.pillar is Pillar.LABS
)
# Features that describe where and when the patient was admitted, not physiology.
# They may drive the model but are never shown as a clinical reason.
NON_ACTIONABLE_FEATURES: frozenset[str] = frozenset(
    {"Unit1", "Unit2", "HospAdmTime", "ICULOS", "Gender", "Age"}
)

# How long a measurement still describes the patient (hours). Sample-and-hold with a
# per-variable age limit follows Hug & Szolovits (AMIA 2009) and Hyland et al. (Nat Med
# 2020, HiRID). The four tiers are a project mapping chosen to cover at least the 90th
# percentile of real measurement gaps in PhysioNet 2019; they are not a published table.
_VALIDITY_TIERS: Mapping[int, tuple[str, ...]] = {
    4: ("HR", "O2Sat", "SBP", "MAP", "DBP", "Resp"),
    8: ("Temp", "EtCO2", "FiO2", "GCS", "UrineOutput"),
    24: ("BaseExcess", "HCO3", "pH", "PaCO2", "SaO2", "PaO2", "Lactate", "BUN", "Calcium",
         "Chloride", "Creatinine", "Glucose", "Magnesium", "Phosphate", "Potassium",
         "Hct", "Hgb", "WBC", "Bands", "Platelets"),
    48: ("AST", "Alkalinephos", "Bilirubin_direct", "Bilirubin_total", "TroponinI", "PTT",
         "Fibrinogen"),
}
VALIDITY_HOURS: Mapping[str, int] = {
    name: hours for hours, names in _VALIDITY_TIERS.items() for name in names
}

PLAUSIBILITY_CITATION = (
    "Wang S, et al. MIMIC-Extract. ACM CHIL 2020 (arXiv:1907.08322), variable_ranges.csv "
    "OUTLIER_LOW/OUTLIER_HIGH"
)


def clean_number(value) -> Optional[float]:
    """Return a finite float, or None for missing. Reject booleans and non-numbers."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a clinical measurement")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not a number: {value!r}") from exc
    if math.isnan(number):
        return None
    if math.isinf(number):
        raise ValueError("infinite measurement")
    return number
