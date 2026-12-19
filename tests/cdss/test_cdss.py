"""Workup and treatment rule triggers, and the zero-hallucination summary guardrail."""
import io
import json

import pytest

from sepsislens.cdss import clinical_ai_summarizer as summarizer
from sepsislens.cdss.llm_gemini import GeminiProvider, GeminiResponseError
from sepsislens.cdss.treatment_recommender import fluid_plan, map_target, recommend_treatment
from sepsislens.cdss.workup_recommender import NOW, SOON, recommend_workup
from sepsislens.domain.assessment import assess_patient
from sepsislens.domain.bedside import BedsideAssessment

NAN = float("nan")


def row(hour, **values):
    return dict(ICULOS=hour, **values)


STABLE = [row(1, HR=78, Temp=36.9, Resp=14, PaCO2=40, WBC=8, Bands=1, MAP=88, SBP=124, Age=50)]
EARLY = [row(1, HR=112, Temp=38.6, Resp=24, MAP=66, SBP=98, Age=50)]
SHOCK = [row(1, HR=128, Temp=39.1, Resp=28, MAP=58, SBP=82, Lactate=4.6, WBC=17.5, Platelets=92, Age=71)]


def codes(items):
    return [item.code for item in items]


# ---------------------------------------------------------------- workup
def test_no_workup_for_a_patient_with_no_signal():
    assert recommend_workup(assess_patient(STABLE, 1, ai_above_threshold=False)) == ()


def test_lactate_is_urgent_when_never_measured():
    items = recommend_workup(assess_patient(EARLY, 1, ai_above_threshold=True))
    lactate = next(i for i in items if i.code == "lactate")
    assert lactate.urgency == NOW and "SSC 2026 Rec 8" in lactate.source
    assert items[0].urgency == NOW and [i.urgency for i in items] == sorted(
        (i.urgency for i in items), key=["now", "soon", "routine"].index)


def test_elevated_lactate_repeat_becomes_urgent_after_the_window():
    rows = [row(1, HR=112, Temp=38.6, Lactate=3.4)]
    fresh = recommend_workup(assess_patient(rows + [row(2, HR=110, Temp=38.5)], 2))
    assert next(i for i in fresh if i.code == "lactate_repeat").urgency == SOON
    due = recommend_workup(assess_patient(rows + [row(5, HR=110, Temp=38.5)], 5))
    item = next(i for i in due if i.code == "lactate_repeat")
    assert item.urgency == NOW and "3.4" in item.reason_th and "4 ชม.ก่อน" in item.reason_th
    custom = recommend_workup(assess_patient(rows + [row(5, HR=110, Temp=38.5)], 5), {"lactate_repeat_hours": 8})
    assert next(i for i in custom if i.code == "lactate_repeat").urgency == SOON


def test_blood_cultures_only_from_warning_tier_or_suspected_infection():
    watch = assess_patient(EARLY, 1, ai_above_threshold=False)
    assert "blood_culture" not in codes(recommend_workup(watch))
    warning = assess_patient(EARLY, 1, ai_above_threshold=True)
    assert "blood_culture" in codes(recommend_workup(warning))
    infected = assess_patient(EARLY, 1, bedside=BedsideAssessment(suspected_infection=True))
    assert "blood_culture" in codes(recommend_workup(infected))


def test_missing_labs_and_bedside_gaps_are_requested_and_filled_ones_are_not():
    items = codes(recommend_workup(assess_patient(EARLY, 1, ai_above_threshold=True)))
    assert {"cbc", "renal", "liver", "platelets", "cxr", "assess_mentation", "assess_urine", "blood_gas"} <= set(items)
    complete = [row(1, HR=112, Temp=38.6, Resp=24, MAP=66, SBP=98, WBC=15, Creatinine=1.0, BUN=14,
                    Bilirubin_total=0.8, Platelets=210, pH=7.38, PaCO2=36, Lactate=1.2)]
    bedside = BedsideAssessment(altered_mental_status=False, oliguria=False, cxr_abnormal=False)
    assert codes(recommend_workup(assess_patient(complete, 1, ai_above_threshold=True, bedside=bedside))) == [
        "blood_culture"]


def test_low_platelets_trigger_coagulogram_and_abnormal_cxr_triggers_source_cultures():
    rows = [row(1, HR=112, Temp=38.6, Platelets=88, WBC=14, Creatinine=1, BUN=12, Bilirubin_total=1, Lactate=1)]
    items = codes(recommend_workup(assess_patient(rows, 1, bedside=BedsideAssessment(cxr_abnormal=True))))
    assert "coagulation" in items and "source" in items and "cxr" not in items


def test_hypoperfusion_asks_for_capillary_refill():
    assert "assess_crt" in codes(recommend_workup(assess_patient(SHOCK, 1, ai_above_threshold=True)))


# ---------------------------------------------------------------- treatment
def test_no_treatment_pathway_without_a_positive_screen():
    stable = recommend_treatment(assess_patient(STABLE, 1, ai_above_threshold=False))
    assert stable.pathway == "none" and not stable.applicable and stable.steps == ()
    # Bedside symptom only (tier WATCH) is still not a positive sepsis screen.
    watch = recommend_treatment(assess_patient(STABLE, 1, bedside=BedsideAssessment(dyspnea=True)))
    assert watch.pathway == "none" and "เฝ้าระวัง" in watch.headline_th
    # Hypotension without any screen: no septic-shock protocol.
    alone = recommend_treatment(assess_patient([row(1, MAP=58, SBP=84)], 1, ai_above_threshold=False))
    assert alone.pathway == "none"


def test_possible_sepsis_pathway_uses_the_three_hour_recommendation():
    plan = recommend_treatment(assess_patient(EARLY, 1, ai_above_threshold=True))
    assert plan.pathway == "possible" and "3 ชม." in plan.headline_th
    step = next(s for s in plan.steps if s.code == "antimicrobial")
    assert "Rec 18" in step.source and step.strength == "conditional"
    assert "assess_infection" in [s.code for s in plan.steps] and plan.fluid is None
    assert "fluid" not in [s.code for s in plan.steps] and "vasopressor" not in [s.code for s in plan.steps]


def test_probable_sepsis_pathway_when_clinician_suspects_infection():
    plan = recommend_treatment(assess_patient(EARLY, 1, ai_above_threshold=True,
                                              bedside=BedsideAssessment(suspected_infection=True)))
    assert plan.pathway == "probable"
    step = next(s for s in plan.steps if s.code == "antimicrobial")
    assert "Rec 17" in step.source and step.strength == "strong" and "1 ชั่วโมง" in step.title_th
    assert "source_control" in [s.code for s in plan.steps]


def test_shock_pathway_has_the_full_resuscitation_sequence():
    plan = recommend_treatment(assess_patient(SHOCK, 1, ai_above_threshold=True,
                                              bedside=BedsideAssessment(weight_kg=62)))
    assert plan.pathway == "shock"
    order = [s.code for s in plan.steps]
    # "ICU admission within 6 h" (Rec 15) is not offered on an ICU monitor (red-team audit 2026-11-12)
    assert order == ["emergency", "cultures", "lactate", "antimicrobial", "fluid", "reassess", "vasopressor",
                     "source_control"]
    assert "Rec 16" in next(s for s in plan.steps if s.code == "antimicrobial").source
    assert plan.fluid.volume_ml == 1850 and "30 mL/kg × 62 kg" in plan.fluid.note_th
    assert "1,850 mL" in next(s for s in plan.steps if s.code == "fluid").detail_th
    assert "norepinephrine" in next(s for s in plan.steps if s.code == "vasopressor").title_th
    assert plan.map_target_th.startswith("MAP 60–65") and plan.disclaimer_th.startswith("ระบบสนับสนุน")
    assert all(s.source.startswith("SSC 2026") for s in plan.steps)


def test_fluid_volume_is_never_printed_without_a_weight():
    plan = recommend_treatment(assess_patient(SHOCK, 1, ai_above_threshold=True))
    assert plan.fluid.volume_ml is None and "ยังไม่ได้บันทึกน้ำหนัก" in plan.fluid.note_th
    detail = next(s for s in plan.steps if s.code == "fluid").detail_th
    assert " mL ≈" not in detail and "กรอกน้ำหนัก" in detail


def test_fluid_plan_obesity_note_and_map_target_by_age():
    assert fluid_plan(None).volume_ml is None
    assert fluid_plan(70).volume_ml == 2100 and "หาก BMI >30" in fluid_plan(70).note_th
    obese = fluid_plan(110, 165)
    assert obese.volume_ml == 3300 and "BMI 40" in obese.note_th and "ควรน้อยกว่านี้" in obese.note_th
    assert "BMI" not in fluid_plan(60, 170).note_th
    assert map_target(40) == ("MAP 65 mmHg (ช่วงยอมรับ ±5)", "SSC 2026 Rec 13")
    assert map_target(65)[1] == "SSC 2026 Rec 14" and map_target(None)[1] == "SSC 2026 Rec 13"


def test_intermediate_lactate_without_hypotension_only_suggests_considering_fluid():
    rows = [row(1, HR=112, Temp=38.6, MAP=78, SBP=112, Lactate=2.8)]
    plan = recommend_treatment(assess_patient(rows, 1, ai_above_threshold=True))
    assert "fluid_consider" in [s.code for s in plan.steps] and plan.fluid is None
    assert "2.8" in next(s for s in plan.steps if s.code == "fluid_consider").detail_th


# ---------------------------------------------------------------- summary
def shock_facts():
    assessment = assess_patient(SHOCK, 1, ai_above_threshold=True, ai_alert_active=True)
    return summarizer.build_facts(
        assessment, bed="03", score=0.71, threshold=0.629, p_calibrated=0.084, first_alert_hour=1,
        explanation_headline="คะแนนความเสี่ยงสูงขึ้นจาก ชีพจรเร็ว 128 /min",
        workup=recommend_workup(assessment), treatment=recommend_treatment(assessment),
        data_status_th="ข้อมูลเป็นปัจจุบัน")


def test_rule_summary_has_three_lines_built_only_from_patient_values():
    facts = shock_facts()
    summary = summarizer.summarize(facts)
    assert summary.source == "rule" and len(summary.lines) == 3
    situation, findings, action = summary.lines
    assert "เตียง 03" in situation and "วิกฤต" in situation and "8.4%" in situation
    assert "SIRS 4/4" in findings and "qSOFA 2–3/3 (ข้อมูลไม่ครบ)" in findings and "HR 128" in findings and "MAP 58" in findings and "Lactate 4.6" in findings
    assert "ส่งตรวจด่วน" in action and "SSC 2026" in action and summary.disclaimer_th
    assert "Creatinine" not in findings                     # never measured: not mentioned as a value


def test_summary_states_uncalibrated_score_plainly():
    facts = summarizer.build_facts(assess_patient(EARLY, 1, ai_above_threshold=False), bed="01",
                                   score=0.21, threshold=0.629)
    assert "คะแนนดิบ 0.210 (ต่ำกว่าเกณฑ์ 0.629)" in facts["situation"] and "%" not in facts["situation"]
    waiting = summarizer.build_facts(assess_patient(EARLY, 1), bed="01", score=None, threshold=0.6)
    assert "ยังไม่มีคะแนน AI" in waiting["situation"]


class FakeProvider:
    def __init__(self, paragraphs=None, error=None):
        self.paragraphs, self.error = paragraphs, error

    def describe(self, facts):
        if self.error:
            raise self.error
        return self.paragraphs(facts) if callable(self.paragraphs) else self.paragraphs


def test_llm_narrative_is_accepted_when_it_only_restates_facts():
    facts = shock_facts()
    provider = FakeProvider(lambda f: [{"text": " ".join(f.values()), "evidence": list(f)}])
    summary = summarizer.summarize(facts, provider)
    assert summary.source == "llm" and "LLM" in summary.note_th


@pytest.mark.parametrize("paragraphs,reason", [
    (lambda f: [{"text": "ผู้ป่วยมี lactate 9.9 mmol/L", "evidence": list(f)}], "ตัวเลขที่ไม่ตรง"),
    (lambda f: [{"text": f["situation"], "evidence": ["situation"]}], "ไม่ครอบคลุม"),
    (lambda f: [{"text": "ผู้ป่วยอาการคงที่", "evidence": ["made_up_fact"]}], "ไม่อ้างอิง"),
    (lambda f: [], "รูปแบบ"),
    (lambda f: "free text", "รูปแบบ"),
])
def test_llm_narrative_with_invented_content_is_discarded(paragraphs, reason):
    facts = shock_facts()
    summary = summarizer.summarize(facts, FakeProvider(paragraphs))
    assert summary.source == "rule" and reason in summary.note_th
    assert summary.lines == summarizer.rule_lines(facts)


def test_provider_errors_never_leak_into_the_summary():
    summary = summarizer.summarize(shock_facts(), FakeProvider(error=RuntimeError("key=AIzaSECRET patient p000009")))
    assert summary.source == "rule" and "SECRET" not in summary.note_th and "p000009" not in summary.note_th


# ---------------------------------------------------------------- Gemini adapter (no network)
class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def gemini_with(body):
    captured = {}

    def transport(request, timeout, context):
        captured["request"] = request
        return FakeResponse(json.dumps(body).encode())
    return GeminiProvider("test-key", transport=transport), captured


def test_gemini_adapter_sends_only_facts_and_parses_paragraphs():
    answer = {"paragraphs": [{"text": "เตียง 03", "evidence": ["situation"]}]}
    provider, captured = gemini_with({"candidates": [{"finishReason": "STOP", "content": {"parts": [
        {"text": json.dumps(answer, ensure_ascii=False)}]}}]})
    assert provider.describe({"situation": "เตียง 03"}) == answer["paragraphs"]
    request = captured["request"]
    sent = json.loads(request.data)
    assert request.get_header("X-goog-api-key") == "test-key" and "test-key" not in request.full_url
    assert json.loads(sent["contents"][0]["parts"][0]["text"]) == {"situation": "เตียง 03"}


def test_gemini_adapter_rejects_bad_responses_and_bad_model_names():
    for body in ({"candidates": []}, {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}]},
                 {"candidates": [{"content": {"parts": [{"text": "not json"}]}}]}):
        provider, _ = gemini_with(body)
        with pytest.raises(GeminiResponseError):
            provider.describe({"a": "b"})
    with pytest.raises(ValueError):
        GeminiProvider("k", model="../evil")
    with pytest.raises(ValueError):
        GeminiProvider("")
