"""Treatment advice that depends on care already given (red-team audit 2026-11-12, finding B3)."""
from sepsislens.cdss.treatment_recommender import recommend_treatment
from sepsislens.domain.assessment import assess_patient
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.care import CareEvent, CareState
from sepsislens.ui import viewmodel as vm

SHOCK = [dict(ICULOS=1, MAP=55, SBP=84, DBP=42, HR=124, Temp=38.7, Resp=26, O2Sat=96, FiO2=0.21, Lactate=4.6, Age=55)]
INFECTED = BedsideAssessment(suspected_infection=True, weight_kg=70)


def plan_for(care=CareState(), bedside=INFECTED, rows=SHOCK):
    return recommend_treatment(assess_patient(rows, 1, bedside=bedside, care=care))


def codes(plan):
    return [s.code for s in plan.steps]


def test_nothing_given_shows_the_weight_based_bolus_once():
    plan = plan_for()
    assert "fluid" in codes(plan) and plan.fluid.volume_ml == 2100


def test_part_given_shows_what_is_left_not_a_new_bolus():
    plan = plan_for(CareState.of([CareEvent("time_zero", 1), CareEvent("fluid", 1, 1000.0)]))
    step = next(s for s in plan.steps if s.code == "fluid_continue")
    assert "fluid" not in codes(plan) and "1,000" in step.detail_th and "1,100" in step.detail_th


def test_after_30_ml_per_kg_no_repeat_and_the_vasopressor_is_now():
    """The audit saw 2,100 mL re-issued 8 times in 14 h for one hypotensive patient."""
    plan = plan_for(CareState.of([CareEvent("time_zero", 1), CareEvent("fluid", 1, 2100.0)]))
    assert "fluid" not in codes(plan) and "fluid_continue" not in codes(plan)
    done = next(s for s in plan.steps if s.code == "fluid_done")
    assert "ไม่ต้องให้ 30 mL/kg ซ้ำ" in done.title_th
    vaso = next(s for s in plan.steps if s.code == "vasopressor")
    assert vaso.title_th.startswith("ความดันยังต่ำ: เริ่ม norepinephrine ได้เลย")


def test_fluid_overload_risk_or_severe_hypoxaemia_removes_the_volume():
    for bedside, rows in ((INFECTED.replace(esrd_dialysis=True), SHOCK),
                          (INFECTED.replace(heart_failure=True), SHOCK),
                          (INFECTED, [dict(SHOCK[0], O2Sat=92, FiO2=0.6)])):     # S/F 153: SOFA respiratory band 3
        plan = plan_for(bedside=bedside, rows=rows)
        step = next(s for s in plan.steps if s.code == "fluid_individual")
        assert "2,100" not in step.detail_th and "fluid" not in codes(plan)
        assert "vasopressor" in codes(plan)


def test_discordant_map_asks_to_confirm_before_any_fluid():
    rows = [dict(SHOCK[0], MAP=51, SBP=135, DBP=39, Lactate=1.5)]
    plan = plan_for(rows=rows)
    assert "confirm_bp" in codes(plan) and not {"fluid", "vasopressor"} & set(codes(plan))


def test_recorded_cultures_and_antibiotics_are_shown_as_done():
    plan = plan_for(CareState.of([CareEvent("time_zero", 1), CareEvent("culture", 1), CareEvent("antibiotic", 1)]))
    done = {s.code: s.done_hour for s in plan.steps}
    assert done["cultures"] == 1 and done["antimicrobial"] == 1


def test_next_action_prefers_an_overdue_bundle_item_then_the_treatment_order():
    a = assess_patient(SHOCK, 1, bedside=INFECTED, care=CareState.of([CareEvent("time_zero", 1)]))
    plan = recommend_treatment(a)
    action = vm.next_action(plan, None, (), a.tier.tier)
    assert action.urgency == "now" and "ยาปฏิชีวนะ" in action.text_th
    from sepsislens.domain.care import bundle
    late = bundle(CareState.of([CareEvent("time_zero", 1)]), hour=4, pathway="shock", hypoperfusion=True,
                  hypotension=True, lactate_hour=None, weight_kg=70)
    assert vm.next_action(plan, late, (), a.tier.tier).urgency == "overdue"


def test_after_the_first_3_hours_with_nothing_recorded_no_fresh_bolus_is_printed():
    """Replay case: with no fluid recorded the old screen printed 2,100 mL at 8 different hours."""
    early = recommend_treatment(assess_patient(SHOCK, 1, bedside=INFECTED, resuscitation_start=1))
    assert "fluid" in codes(early)
    rows = [dict(SHOCK[0], ICULOS=h) for h in range(1, 6)]
    late = recommend_treatment(assess_patient(rows, 5, bedside=INFECTED, resuscitation_start=1))
    step = next(s for s in late.steps if s.code == "fluid_unrecorded")
    assert "2,100" not in step.detail_th and "fluid" not in codes(late)
    assert next(s for s in late.steps if s.code == "vasopressor").title_th.startswith("ความดันยังต่ำ: เริ่ม")


def test_severe_hypoxaemia_in_the_last_24_hours_still_counts_after_fio2_leaves_its_window():
    rows = [dict(SHOCK[0], ICULOS=1, O2Sat=92, FiO2=0.6)] + [dict(SHOCK[0], ICULOS=h, FiO2=None, O2Sat=93)
                                                             for h in range(2, 12)]
    a = assess_patient(rows, 11, bedside=INFECTED)
    assert "FiO2" not in a.picture                                  # 10 h old: outside the 8 h display window
    plan = recommend_treatment(a)
    step = next(s for s in plan.steps if s.code == "fluid_individual")
    assert "ใน 24 ชม." in step.detail_th and "2,100" not in step.detail_th


def test_antibiogram_guidance_is_quoted_from_the_hospital_file_only():
    from sepsislens.cdss.treatment_recommender import antibiogram_note
    assert "ยังไม่ได้ตั้งค่า" in antibiogram_note({}, "lung")
    table = {"version": "ABG 2026", "sources": {"lung": "ตามแนวทาง CAP/HAP ของ รพ. หน้า 4", "urinary": ""}}
    assert antibiogram_note(table, None).startswith("ระบุแหล่งติดเชื้อ")
    assert antibiogram_note(table, "lung") == "แนวทางของโรงพยาบาล (ABG 2026) สำหรับแหล่งปอด: ตามแนวทาง CAP/HAP ของ รพ. หน้า 4"
    assert "ยังไม่มีหัวข้อ" in antibiogram_note(table, "urinary")
    plan = recommend_treatment(assess_patient(SHOCK, 1, bedside=INFECTED.replace(infection_source="lung")),
                               antibiogram=table)
    assert "CAP/HAP" in next(s for s in plan.steps if s.code == "antimicrobial").detail_th
