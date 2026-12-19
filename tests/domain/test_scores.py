"""SIRS, qSOFA and SOFA scoring against the published criteria."""
import math

import pytest

from sepsislens.domain import qsofa, sirs, sofa
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.thresholds import ClinicalThresholds

NAN = float("nan")


# ---------------------------------------------------------------- SIRS (Bone 1992)
@pytest.mark.parametrize("field,value,component,expected", [
    ("Temp", 38.1, "temperature", True), ("Temp", 38.0, "temperature", False),
    ("Temp", 35.9, "temperature", True), ("Temp", 36.0, "temperature", False),
    ("HR", 91, "heart_rate", True), ("HR", 90, "heart_rate", False),
    ("Resp", 21, "respiration", True),
    ("PaCO2", 31, "respiration", True),
    ("WBC", 12.1, "leukocytes", True), ("WBC", 3.9, "leukocytes", True),
    ("Bands", 11, "leukocytes", True),
])
def test_sirs_single_criterion_boundaries(field, value, component, expected):
    result = sirs.evaluate({field: value})
    if expected:
        assert result.components[component] is True
    else:
        assert result.components[component] is False


def test_sirs_negative_needs_every_alternative_known():
    # Normal WBC with unmeasured bands cannot rule the leukocyte criterion out.
    result = sirs.evaluate({"WBC": 8.0})
    assert result.components["leukocytes"] is None
    assert sirs.evaluate({"WBC": 8.0, "Bands": 2}).components["leukocytes"] is False
    # Normal respiratory rate with unmeasured PaCO2 is unknown too.
    assert sirs.evaluate({"Resp": 16}).components["respiration"] is None


def test_sirs_met_with_two_criteria_even_when_others_missing():
    result = sirs.evaluate({"Temp": 38.6, "HR": 112})
    assert (result.score_lower, result.score_upper, result.decision) == (2, 4, "MET")
    assert result.total is None and not result.complete


def test_sirs_unknown_when_missing_data_could_change_the_answer():
    result = sirs.evaluate({"Temp": 38.6, "HR": 80})
    assert result.decision == "UNKNOWN"
    assert result.score_lower == 1 and result.score_upper == 3


def test_sirs_not_met_only_when_upper_bound_is_below_two():
    result = sirs.evaluate({"Temp": 37.0, "HR": 80, "Resp": 16, "PaCO2": 40, "WBC": 8, "Bands": 1})
    assert result.decision == "NOT_MET" and result.total == 0 and result.complete


def test_sirs_treats_nan_as_missing_and_rejects_impossible_values():
    result = sirs.evaluate({"Temp": NAN, "HR": -5, "Bands": 140})
    assert result.values["Temp"] is None
    assert set(result.invalid_fields) == {"HR", "Bands"}
    assert result.components["heart_rate"] is None


def test_sirs_rejects_booleans_and_text():
    with pytest.raises(ValueError):
        sirs.evaluate({"HR": True})
    with pytest.raises(ValueError):
        sirs.evaluate({"HR": "fast"})


def test_sirs_thresholds_are_configurable():
    strict = ClinicalThresholds(sirs_hr=100)
    assert sirs.evaluate({"HR": 95}, strict).components["heart_rate"] is False


def test_sirs_result_is_json_ready():
    data = sirs.evaluate({"Temp": 39, "HR": 120, "Resp": 24, "WBC": 15}).to_dict()
    assert data["decision"] == "MET" and data["total"] == 4
    assert all(not isinstance(v, float) or math.isfinite(v) for v in data["values"].values() if v is not None)


# ---------------------------------------------------------------- qSOFA (Seymour 2016)
def test_qsofa_boundaries():
    result = qsofa.evaluate({"Resp": 22, "SBP": 100}, BedsideAssessment(altered_mental_status=False))
    assert result.components == {"respiratory_rate": True, "systolic_bp": True, "mentation": False}
    assert result.total == 2 and result.decision == "MET"
    low = qsofa.evaluate({"Resp": 21, "SBP": 101}, BedsideAssessment(altered_mental_status=False))
    assert low.total == 0 and low.decision == "NOT_MET"


def test_qsofa_mentation_unknown_keeps_decision_open():
    result = qsofa.evaluate({"Resp": 24, "SBP": 120})
    assert result.score_lower == 1 and result.score_upper == 2 and result.decision == "UNKNOWN"


def test_qsofa_uses_gcs_over_tick_box():
    assert qsofa.evaluate({}, BedsideAssessment(gcs=14)).components["mentation"] is True
    assert qsofa.evaluate({"GCS": 15}).components["mentation"] is False
    # A recorded GCS of 15 wins over a stale "confused" tick.
    assert qsofa.evaluate({}, BedsideAssessment(gcs=15, altered_mental_status=True)).components["mentation"] is False


# ---------------------------------------------------------------- SOFA (Vincent 1996)
@pytest.mark.parametrize("platelets,score", [(150, 0), (149, 1), (99, 2), (49, 3), (19, 4)])
def test_sofa_coagulation(platelets, score):
    assert sofa.evaluate({"Platelets": platelets}).organs["coagulation"].score == score


@pytest.mark.parametrize("bilirubin,score", [(1.1, 0), (1.2, 1), (2.0, 2), (6.0, 3), (12.0, 4)])
def test_sofa_liver(bilirubin, score):
    assert sofa.evaluate({"Bilirubin_total": bilirubin}).organs["liver"].score == score


@pytest.mark.parametrize("creatinine,score", [(1.1, 0), (1.2, 1), (2.0, 2), (3.5, 3), (5.0, 4)])
def test_sofa_renal(creatinine, score):
    assert sofa.evaluate({"Creatinine": creatinine}).organs["renal"].score == score


@pytest.mark.parametrize("gcs,score", [(15, 0), (14, 1), (13, 1), (12, 2), (10, 2), (9, 3), (6, 3), (5, 4)])
def test_sofa_cns_from_gcs(gcs, score):
    assert sofa.evaluate({}, BedsideAssessment(gcs=gcs)).organs["cns"].score == score


def test_sofa_cns_tick_without_gcs_is_a_lower_bound():
    organ = sofa.evaluate({}, BedsideAssessment(altered_mental_status=True)).organs["cns"]
    assert organ.score == 1 and organ.is_lower_bound
    assert sofa.evaluate({}).organs["cns"].score is None


def test_sofa_respiratory_prefers_pao2():
    organ = sofa.evaluate({"PaO2": 120, "FiO2": 0.5, "O2Sat": 99}).organs["respiratory"]
    assert organ.score == 2 and "PaO₂/FiO₂ 240" in organ.basis


@pytest.mark.parametrize("spo2,fio2,score", [
    (96, 0.21, 1),     # S/F 457: below 512
    (95, 0.30, 2),     # S/F 317: below 357
    (98, 0.21, 1),     # S/F 467
])
def test_sofa_respiratory_spo2_surrogate(spo2, fio2, score):
    organ = sofa.evaluate({"O2Sat": spo2, "FiO2": fio2}).organs["respiratory"]
    assert organ.score == score and "SpO₂/FiO₂" in organ.basis


def test_sofa_respiratory_surrogate_invalid_above_98_percent():
    organ = sofa.evaluate({"O2Sat": 100, "FiO2": 0.4}).organs["respiratory"]
    assert organ.score is None and "ใช้ SpO₂/FiO₂ ไม่ได้" in organ.note


def test_sofa_respiratory_three_and_four_need_support():
    values = {"O2Sat": 90, "FiO2": 1.0}            # S/F 90: raw score 3
    capped = sofa.evaluate(values).organs["respiratory"]
    assert capped.score == 2 and capped.is_lower_bound
    supported = sofa.evaluate(values, BedsideAssessment(on_respiratory_support=True)).organs["respiratory"]
    assert supported.score == 3 and not supported.is_lower_bound


def test_sofa_respiratory_unknown_without_valid_fio2():
    assert sofa.evaluate({"O2Sat": 92}).organs["respiratory"].score is None
    assert sofa.evaluate({"O2Sat": 92, "FiO2": 40}).organs["respiratory"].score is None


def test_sofa_cardiovascular():
    assert sofa.evaluate({"MAP": 69}).organs["cardiovascular"].score == 1
    assert sofa.evaluate({"MAP": 70}).organs["cardiovascular"].score == 0
    pressor = sofa.evaluate({"MAP": 80}, BedsideAssessment(on_vasopressor=True)).organs["cardiovascular"]
    assert pressor.score == 2 and pressor.is_lower_bound


def test_sofa_total_is_a_lower_bound_over_known_organs():
    result = sofa.evaluate({"Platelets": 90, "Creatinine": 2.4})
    assert result.total_known == 4 and result.at_least_two and not result.is_complete
    assert set(result.missing) == {"respiratory", "liver", "cardiovascular", "cns"}
    assert set(result.dysfunctional_organs) == {"coagulation", "renal"}


def test_sofa_missing_everything_scores_nothing():
    result = sofa.evaluate({})
    assert result.total_known == 0 and not result.at_least_two and len(result.missing) == 6
