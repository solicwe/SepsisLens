"""Clinical cut-offs used by the scoring rules, each tied to its source.

Defaults are the published values. A hospital can override a number in
`configs/clinical_thresholds.yaml`; the rule and its citation stay the same.
"""
from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class ClinicalThresholds:
    # SIRS — Bone RC, et al. Chest 1992;101:1644-55.
    sirs_temp_high: float = 38.0      # °C, criterion is "> 38"
    sirs_temp_low: float = 36.0       # °C, criterion is "< 36"
    sirs_hr: float = 90.0             # /min, "> 90"
    sirs_rr: float = 20.0             # /min, "> 20"
    sirs_paco2: float = 32.0          # mmHg, "< 32"
    sirs_wbc_high: float = 12.0       # ×10³/µL, "> 12"
    sirs_wbc_low: float = 4.0         # ×10³/µL, "< 4"
    sirs_bands: float = 10.0          # %, "> 10"
    sirs_required: int = 2

    # qSOFA — Seymour CW, et al. JAMA 2016;315:762-74.
    qsofa_rr: float = 22.0            # /min, ">= 22"
    qsofa_sbp: float = 100.0          # mmHg, "<= 100"
    qsofa_gcs: float = 15.0           # altered mentation is GCS "< 15"
    qsofa_required: int = 2

    # Sepsis-induced hypoperfusion — SSC 2026, rationale of Recommendation 10.
    hypotension_map: float = 65.0     # mmHg, "< 65"
    hypotension_sbp: float = 90.0     # mmHg, "< 90"
    lactate_elevated: float = 2.0     # mmol/L, "> 2" (Sepsis-3 septic shock threshold)
    lactate_high: float = 4.0         # mmol/L, ">= 4" (historical resuscitation threshold)

    # Borderline pressure ("ความดันปริ่ม"): above the hypotension line but inside the
    # qSOFA / SOFA bands. qSOFA SBP <= 100; SOFA cardiovascular MAP < 70 (Vincent 1996).
    borderline_sbp: float = 100.0
    borderline_map: float = 70.0

    # Expanded diagnostic criteria — Levy MM, et al. Intensive Care Med 2003;29:530-8.
    aptt_prolonged: float = 60.0      # s, "> 60"
    oliguria_ml_kg_h: float = 0.5     # mL/kg/h, "< 0.5"

    # SSC 2026 Recommendation 14: adults >= 65 years, initial MAP range 60-65 mmHg.
    older_adult_age: float = 65.0
    map_target: float = 65.0
    map_target_older_low: float = 60.0

    # Capillary refill time — ANDROMEDA-SHOCK, Hernández G, et al. JAMA 2019;321:654-64
    # (abnormal CRT > 3 s; SSC 2026 Rec 52 uses CRT as an adjunct to guide resuscitation).
    crt_prolonged_s: float = 3.0

    # SpO2/FiO2 surrogate is only defined where the curve is not flat.
    # Pandharipande PP, et al. Crit Care Med 2009;37:1317-21 (SpO2 <= 98 %).
    sf_max_spo2: float = 98.0

    @classmethod
    def from_mapping(cls, values: dict) -> "ClinicalThresholds":
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown clinical threshold keys: {sorted(unknown)}")
        return cls(**values)


DEFAULT_THRESHOLDS = ClinicalThresholds()

SOURCES = {
    "sirs": "SIRS — Bone et al., Chest 1992",
    "qsofa": "qSOFA — Seymour et al., JAMA 2016",
    "sofa": "SOFA — Vincent et al., Intensive Care Med 1996; Sepsis-3, Singer et al., JAMA 2016",
    "sf_ratio": "SpO₂/FiO₂ surrogate — Pandharipande et al., Crit Care Med 2009",
    "hypoperfusion": "SSC 2026, Recommendation 10 (rationale)",
    "criteria_2001": "International Sepsis Definitions Conference — Levy et al., Intensive Care Med 2003",
    "bedside": "บันทึกข้างเตียงโดยแพทย์/พยาบาล",
    "crt": "CRT > 3 วินาที — ANDROMEDA-SHOCK, Hernández et al., JAMA 2019; SSC 2026 Rec 52",
    "bp_consistency": "MAP ต้องอยู่ระหว่าง DBP และ SBP; ค่าประมาณ MAP ≈ DBP + (SBP − DBP)/3",
}
