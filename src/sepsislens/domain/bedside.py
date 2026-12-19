"""Bedside findings a nurse or doctor enters by hand.

PhysioNet 2019 has no mental status, urine output, imaging or infection-source
columns, so Pillar 1 (symptoms) would be empty without these. Each flag is
three-valued: True (present), False (assessed and absent), None (not assessed).

Numbers nurses actually chart (V3, after the red-team audit):
  * GCS as eye / verbal / motor; the total is computed from them
  * urine output in mL over a number of hours; with a weight it gives mL/kg/h and
    decides oliguria by the Levy 2003 criterion (< 0.5 mL/kg/h for >= 2 h)
  * vasopressor drug and dose (µg/kg/min), so SOFA cardiovascular follows Vincent 1996
  * capillary refill time in seconds
  * suspected infection source
  * fluid-overload risks (heart failure, end-stage renal disease on dialysis, pulmonary
    oedema) that change how the fluid step is worded
A measured number wins over a tick box: urine volume decides oliguria when it can.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Mapping, Optional

from .variables import CATALOGUE, clean_number

FLAG_LABEL_TH = {
    "altered_mental_status": "ซึมลง / สับสน (GCS ลดลง)",
    "dyspnea": "หอบเหนื่อย",
    "clinical_worsening": "อาการทรุดลงกว่าเดิม",
    "oliguria": "ปัสสาวะออกน้อย (<0.5 mL/kg/ชม. นาน ≥2 ชม.)",
    "cxr_abnormal": "ผล Chest X-ray ผิดปกติ",
    "suspected_infection": "แพทย์สงสัยการติดเชื้อ",
    "mottled_skin": "ผิวลาย / CRT ยาว",
    "on_respiratory_support": "ใช้เครื่องช่วยหายใจ / HFNC",
    "on_vasopressor": "ได้รับ vasopressor",
    "heart_failure": "หัวใจล้มเหลว",
    "esrd_dialysis": "ไตวายระยะสุดท้าย / ฟอกไต",
    "pulmonary_oedema": "น้ำท่วมปอด",
}
FLUID_RISK_FLAGS = ("heart_failure", "esrd_dialysis", "pulmonary_oedema")

VASOPRESSOR_TH = {
    "norepinephrine": "Norepinephrine", "epinephrine": "Epinephrine", "dopamine": "Dopamine",
    "dobutamine": "Dobutamine", "vasopressin": "Vasopressin", "phenylephrine": "Phenylephrine",
    "other": "อื่น ๆ",
}
INFECTION_SOURCE_TH = {
    "lung": "ปอด", "urinary": "ทางเดินปัสสาวะ", "abdominal": "ช่องท้อง", "skin_soft_tissue": "ผิวหนัง/เนื้อเยื่อ",
    "catheter": "สายสวน/สายน้ำเกลือ", "cns": "ระบบประสาท", "other": "อื่น ๆ", "unknown": "ยังไม่ทราบ",
}
_RANGES = {                      # physically possible entry ranges (reject outside)
    "gcs_eye": (1, 4), "gcs_verbal": (1, 5), "gcs_motor": (1, 6),
    "urine_ml": (0, 20000), "urine_hours": (1, 24), "crt_seconds": (0, 30),
    "vasopressor_dose": (0, 50),
}


@dataclass(frozen=True)
class BedsideAssessment:
    altered_mental_status: Optional[bool] = None
    dyspnea: Optional[bool] = None
    clinical_worsening: Optional[bool] = None
    oliguria: Optional[bool] = None
    cxr_abnormal: Optional[bool] = None
    suspected_infection: Optional[bool] = None
    mottled_skin: Optional[bool] = None
    on_respiratory_support: Optional[bool] = None
    on_vasopressor: Optional[bool] = None
    gcs: Optional[float] = None
    weight_kg: Optional[float] = None
    height_cm: Optional[float] = None
    # V3 additions (all optional; older stored entries simply lack them)
    heart_failure: Optional[bool] = None
    esrd_dialysis: Optional[bool] = None
    pulmonary_oedema: Optional[bool] = None
    gcs_eye: Optional[float] = None
    gcs_verbal: Optional[float] = None
    gcs_motor: Optional[float] = None
    urine_ml: Optional[float] = None
    urine_hours: Optional[float] = None
    crt_seconds: Optional[float] = None
    vasopressor_drug: Optional[str] = None
    vasopressor_dose: Optional[float] = None       # µg/kg/min
    infection_source: Optional[str] = None

    def __post_init__(self):
        for name in FLAG_LABEL_TH:
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be True, False or None")
        for name, variable in (("gcs", "GCS"), ("weight_kg", "Weight"), ("height_cm", "Height")):
            value = clean_number(getattr(self, name))
            if value is not None and not CATALOGUE[variable].is_plausible(value):
                raise ValueError(f"{name}={value} is outside the plausible range")
            object.__setattr__(self, name, value)
        for name, (low, high) in _RANGES.items():
            value = clean_number(getattr(self, name))
            if value is not None and not low <= value <= high:
                raise ValueError(f"{name}={value} is outside {low}-{high}")
            object.__setattr__(self, name, value)
        for name in ("gcs_eye", "gcs_verbal", "gcs_motor"):
            value = getattr(self, name)
            if value is not None and value != int(value):
                raise ValueError(f"{name} must be a whole number")
        components = (self.gcs_eye, self.gcs_verbal, self.gcs_motor)
        if all(c is not None for c in components):
            total = float(sum(components))
            if self.gcs is not None and self.gcs != total:
                raise ValueError(f"GCS total {self.gcs:g} does not equal E+V+M = {total:g}")
            object.__setattr__(self, "gcs", total)
        if (self.urine_ml is None) != (self.urine_hours is None):
            raise ValueError("Urine output needs both the volume (mL) and the period (hours)")
        if self.vasopressor_drug is not None:
            if self.vasopressor_drug not in VASOPRESSOR_TH:
                raise ValueError(f"Unknown vasopressor {self.vasopressor_drug!r}")
            if self.on_vasopressor is False:
                raise ValueError("A vasopressor drug was entered but 'on vasopressor' is False")
            object.__setattr__(self, "on_vasopressor", True)
        elif self.vasopressor_dose is not None:
            raise ValueError("A vasopressor dose needs the drug name")
        if self.infection_source is not None and self.infection_source not in INFECTION_SOURCE_TH:
            raise ValueError(f"Unknown infection source {self.infection_source!r}")

    @classmethod
    def from_mapping(cls, data: Optional[Mapping]) -> "BedsideAssessment":
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown bedside fields: {sorted(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict:
        return asdict(self)

    def replace(self, **changes) -> "BedsideAssessment":
        return BedsideAssessment(**{**self.to_dict(), **changes})

    @property
    def positive_flags(self) -> tuple[str, ...]:
        return tuple(name for name in FLAG_LABEL_TH if self.flag(name) is True)

    @property
    def mentation_altered(self) -> Optional[bool]:
        """Altered mentation from GCS when recorded, otherwise from the tick box."""
        if self.gcs is not None:
            return self.gcs < 15
        return self.altered_mental_status

    # ---- urine output
    @property
    def urine_rate(self) -> Optional[float]:
        """mL/kg/h, when volume, period and weight are all recorded."""
        if self.urine_ml is None or self.urine_hours is None or self.weight_kg is None:
            return None
        return self.urine_ml / self.weight_kg / self.urine_hours

    def oliguria_status(self, limit_ml_kg_h: float = 0.5) -> Optional[bool]:
        """Levy 2003: < 0.5 mL/kg/h for at least 2 h. A measured rate wins over the tick box."""
        rate = self.urine_rate
        if rate is not None:
            if rate >= limit_ml_kg_h:
                return False
            if self.urine_hours >= 2:
                return True
        return self.oliguria

    def flag(self, name: str) -> Optional[bool]:
        """The value of a tick-box finding, with measured numbers taking precedence."""
        if name == "oliguria":
            return self.oliguria_status()
        return getattr(self, name)

    @property
    def fluid_overload_risks(self) -> tuple[str, ...]:
        return tuple(name for name in FLUID_RISK_FLAGS if getattr(self, name) is True)

    @property
    def is_empty(self) -> bool:
        return all(getattr(self, f.name) is None for f in fields(self))


EMPTY = BedsideAssessment()
