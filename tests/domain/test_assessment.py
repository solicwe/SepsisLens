"""Clinical picture, three pillars, alert tiers and the composed assessment."""
import pytest

from sepsislens.domain.alert_policy import AlertPolicy, Tier
from sepsislens.domain.assessment import assess_patient
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.picture import build_picture, last_measured
from sepsislens.domain.pillars import Status
from sepsislens.domain.variables import (CATALOGUE, MODEL_FEATURES, NON_ACTIONABLE_FEATURES,
                                         VALIDITY_HOURS, Pillar)

NAN = float("nan")


def row(hour, **values):
    return dict(ICULOS=hour, **values)


# ---------------------------------------------------------------- catalogue
def test_catalogue_covers_forty_model_features_in_frozen_order():
    assert len(MODEL_FEATURES) == 40
    assert MODEL_FEATURES[:8] == ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2")
    assert MODEL_FEATURES[-6:] == ("Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS")


def test_every_clinical_model_feature_has_a_validity_window():
    clinical = [n for n in MODEL_FEATURES if CATALOGUE[n].pillar is not Pillar.CONTEXT]
    assert set(clinical) <= set(VALIDITY_HOURS)
    assert NON_ACTIONABLE_FEATURES <= set(MODEL_FEATURES)


def test_plausibility_bounds():
    assert CATALOGUE["HR"].is_plausible(120) and not CATALOGUE["HR"].is_plausible(400)
    assert not CATALOGUE["Temp"].is_plausible(10) and not CATALOGUE["Lactate"].is_plausible(NAN)


# ---------------------------------------------------------------- picture (causality + staleness)
def test_picture_never_reads_the_future():
    rows = [row(1, HR=80), row(2, HR=90), row(3, HR=150)]
    assert build_picture(rows, 2)["HR"].value == 90
    assert build_picture(rows, 2)["HR"].age_hours == 0


def test_picture_expires_stale_values_but_last_measured_keeps_them():
    rows = [row(1, HR=80, WBC=15.0), row(2, HR=NAN)]
    at_10 = build_picture(rows, 10)
    assert "HR" not in at_10                    # vitals expire after 4 h
    assert at_10["WBC"].age_hours == 9          # routine labs last 24 h
    assert "WBC" not in build_picture(rows, 26)
    assert last_measured(rows, 26)["WBC"].age_hours == 25


def test_picture_skips_nan_and_takes_latest_value():
    rows = [row(1, Lactate=3.1), row(2, Lactate=NAN), row(3, Lactate=1.4)]
    assert build_picture(rows, 2)["Lactate"].value == 3.1
    assert build_picture(rows, 3)["Lactate"].value == 1.4


# ---------------------------------------------------------------- bedside
def test_bedside_validation():
    with pytest.raises(ValueError):
        BedsideAssessment(dyspnea="yes")
    with pytest.raises(ValueError):
        BedsideAssessment(gcs=2)
    with pytest.raises(ValueError):
        BedsideAssessment.from_mapping({"smell": True})
    assert BedsideAssessment().is_empty
    assert BedsideAssessment(dyspnea=True, oliguria=False).positive_flags == ("dyspnea",)


# ---------------------------------------------------------------- pillars
def test_pillar_one_is_unknown_until_someone_assesses_the_patient():
    result = assess_patient([row(1, HR=80)], 1)
    symptoms = result.pillars.of(Pillar.SYMPTOMS)
    assert {f.code for f in symptoms} == {"altered_mentation", "dyspnea", "clinical_worsening"}
    assert all(f.status is Status.UNKNOWN for f in symptoms)


def test_borderline_pressure_is_distinct_from_hypotension():
    borderline = assess_patient([row(1, MAP=66, SBP=96)], 1).pillars
    assert borderline.has("borderline_pressure") and not borderline.has("hypotension")
    low = assess_patient([row(1, MAP=62, SBP=96)], 1).pillars
    assert low.has("hypotension") and not low.has("borderline_pressure")
    normal = assess_patient([row(1, MAP=85, SBP=125)], 1).pillars
    assert normal.status_of("hypotension") is Status.ABSENT
    assert normal.status_of("borderline_pressure") is Status.ABSENT
    assert assess_patient([row(1, HR=80)], 1).pillars.status_of("hypotension") is Status.UNKNOWN


def test_lactate_findings_and_hypoperfusion():
    mid = assess_patient([row(1, Lactate=2.6)], 1).pillars
    assert mid.has("lactate_elevated") and not mid.has("lactate_high") and not mid.hypoperfusion
    high = assess_patient([row(1, Lactate=4.0)], 1).pillars
    assert high.has("lactate_high") and high.hypoperfusion
    assert assess_patient([row(1, HR=80)], 1).pillars.status_of("lactate_elevated") is Status.UNKNOWN


def test_organ_findings_come_from_sofa():
    pillars = assess_patient([row(1, Creatinine=2.4, Platelets=200, Bilirubin_total=0.8)], 1).pillars
    assert pillars.has("organ_renal")
    assert pillars.status_of("organ_coagulation") is Status.ABSENT
    assert pillars.status_of("organ_respiratory") is Status.UNKNOWN


def test_findings_carry_source_and_age():
    result = assess_patient([row(1, WBC=16.2), row(5, HR=80)], 5)
    finding = next(f for f in result.pillars.findings if f.code == "leukocytes")
    assert finding.status is Status.PRESENT and finding.age_hours == 4 and "Bone" in finding.source


# ---------------------------------------------------------------- tiers
def test_tier_normal_without_any_signal():
    stable = [row(1, HR=78, Temp=36.9, Resp=14, PaCO2=40, WBC=8, Bands=1, MAP=88, SBP=124)]
    assert assess_patient(stable, 1, ai_above_threshold=False).tier.tier is Tier.NORMAL


def test_tier_watch_on_sirs_or_bedside_symptom():
    assert assess_patient([row(1, HR=118, Temp=38.7)], 1).tier.tier is Tier.WATCH
    ticked = assess_patient([row(1, HR=80)], 1, bedside=BedsideAssessment(dyspnea=True))
    assert ticked.tier.tier is Tier.WATCH and "หอบเหนื่อย" in ticked.tier.reasons


def test_tier_warning_on_ai_threshold_or_pending_alert():
    assert assess_patient([row(1, HR=80)], 1, ai_above_threshold=True).tier.tier is Tier.WARNING
    assert assess_patient([row(1, HR=80)], 1, ai_above_threshold=False,
                          ai_alert_active=True).tier.tier is Tier.WARNING


def test_tier_warning_when_infection_suspected_with_known_sofa_two():
    result = assess_patient([row(1, Creatinine=2.5)], 1, bedside=BedsideAssessment(suspected_infection=True))
    assert result.tier.tier is Tier.WARNING and result.tier.sepsis3_screen


def test_tier_critical_needs_hypoperfusion_and_a_positive_screen():
    shock = [row(1, MAP=58, SBP=84, HR=124, Temp=38.9, Lactate=4.6)]
    result = assess_patient(shock, 1, ai_above_threshold=True)
    assert result.tier.tier is Tier.CRITICAL
    assert any("ความดันโลหิตต่ำ" in reason for reason in result.tier.reasons)
    # Hypotension alone (for example a sedated post-operative patient) is not called septic shock.
    alone = assess_patient([row(1, MAP=58, SBP=84)], 1, ai_above_threshold=False)
    assert alone.tier.tier is Tier.WATCH and alone.tier.hypoperfusion and not alone.tier.screen_positive


def test_policy_switches_change_tiering():
    relaxed = AlertPolicy(watch_on_sirs=False)
    assert assess_patient([row(1, HR=118, Temp=38.7)], 1, policy=relaxed).tier.tier is Tier.NORMAL
    eager = AlertPolicy(critical_requires_screen=False)
    assert assess_patient([row(1, MAP=58)], 1, policy=eager).tier.tier is Tier.CRITICAL
    with pytest.raises(ValueError):
        AlertPolicy.from_mapping({"watch_on_sirs": "yes"})
    with pytest.raises(ValueError):
        AlertPolicy.from_mapping({"nonsense": True})


def test_bedside_tick_changes_scores_but_callers_keep_ai_score_separate():
    rows = [row(1, Resp=24, SBP=118)]
    before = assess_patient(rows, 1)
    after = assess_patient(rows, 1, bedside=BedsideAssessment(altered_mental_status=True))
    assert before.qsofa.decision == "UNKNOWN" and after.qsofa.decision == "MET"
    assert after.sofa.organs["cns"].score == 1
    assert after.tier.tier is Tier.WATCH


def test_assessment_serialises_to_plain_json_types():
    import json
    data = assess_patient([row(1, HR=118, Temp=38.7, MAP=60, Lactate=4.2)], 1,
                          ai_above_threshold=True).to_dict()
    assert json.loads(json.dumps(data))["tier"]["tier"] == "CRITICAL"
