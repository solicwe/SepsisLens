"""Domain rules added after the red-team audit (docs/RED_TEAM_AUDIT.md, 2026-11-12)."""
import pytest

from sepsislens.domain import care as care_rules, sofa as sofa_rules
from sepsislens.domain.alert_policy import AlertPolicy, Tier
from sepsislens.domain.assessment import assess_patient
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.care import Bundle, CareEvent, CareState, bundle

SEPTIC = dict(HR=118, Temp=38.6, Resp=26, O2Sat=96, FiO2=0.21, Age=60)


# ---------------------------------------------------------------- bedside numbers
def test_gcs_total_is_the_sum_of_eye_verbal_motor_and_must_agree():
    assert BedsideAssessment(gcs_eye=3, gcs_verbal=4, gcs_motor=6).gcs == 13
    assert BedsideAssessment(gcs=13, gcs_eye=3, gcs_verbal=4, gcs_motor=6).gcs == 13
    with pytest.raises(ValueError, match="does not equal"):
        BedsideAssessment(gcs=15, gcs_eye=3, gcs_verbal=4, gcs_motor=6)
    with pytest.raises(ValueError):
        BedsideAssessment(gcs_eye=5)
    assert BedsideAssessment(gcs_eye=3).gcs is None                  # incomplete components give no total


def test_measured_urine_output_decides_oliguria_over_the_tick_box():
    low = BedsideAssessment(urine_ml=50, urine_hours=2, weight_kg=70)        # 0.36 mL/kg/h for 2 h
    assert low.urine_rate == pytest.approx(50 / 70 / 2) and low.oliguria_status() is True
    fine = BedsideAssessment(urine_ml=200, urine_hours=2, weight_kg=70, oliguria=True)
    assert fine.oliguria_status() is False                                   # the number wins
    short = BedsideAssessment(urine_ml=20, urine_hours=1, weight_kg=70)
    assert short.oliguria_status() is None                                   # < 2 h cannot meet Levy 2003
    assert BedsideAssessment(urine_ml=50, urine_hours=2).urine_rate is None  # no weight, no rate
    with pytest.raises(ValueError, match="both"):
        BedsideAssessment(urine_ml=50)


def test_vasopressor_drug_implies_on_vasopressor_and_is_validated():
    assert BedsideAssessment(vasopressor_drug="norepinephrine", vasopressor_dose=0.05).on_vasopressor is True
    with pytest.raises(ValueError, match="needs the drug"):
        BedsideAssessment(vasopressor_dose=0.1)
    with pytest.raises(ValueError, match="Unknown vasopressor"):
        BedsideAssessment(vasopressor_drug="adrenaline-ish")
    with pytest.raises(ValueError, match="is False"):
        BedsideAssessment(vasopressor_drug="dopamine", on_vasopressor=False)


def test_stored_v2_bedside_payloads_still_load():
    old = {"suspected_infection": True, "gcs": 14.0, "weight_kg": 60.0, "height_cm": None, "oliguria": None}
    entry = BedsideAssessment.from_mapping(old)
    assert entry.gcs == 14 and entry.gcs_eye is None and entry.fluid_overload_risks == ()


# ---------------------------------------------------------------- SOFA with recorded doses and urine
@pytest.mark.parametrize("drug, dose, score", [
    ("norepinephrine", 0.05, 3), ("norepinephrine", 0.2, 4), ("epinephrine", 0.1, 3), ("epinephrine", 0.11, 4),
    ("dopamine", 4, 2), ("dopamine", 10, 3), ("dopamine", 16, 4), ("dobutamine", None, 2)])
def test_sofa_cardiovascular_follows_the_vincent_1996_dose_rows(drug, dose, score):
    organ = sofa_rules.evaluate({"MAP": 70}, BedsideAssessment(vasopressor_drug=drug, vasopressor_dose=dose))
    assert organ.organs["cardiovascular"].score == score and not organ.organs["cardiovascular"].is_lower_bound


def test_sofa_cardiovascular_without_a_table_row_stays_a_lower_bound():
    organ = sofa_rules.evaluate({}, BedsideAssessment(vasopressor_drug="vasopressin")).organs["cardiovascular"]
    assert organ.score == 2 and organ.is_lower_bound and "ไม่อยู่ในตาราง" in organ.note


def test_sofa_renal_uses_a_full_24_hour_urine_volume():
    renal = lambda values, **bedside: sofa_rules.evaluate(values, BedsideAssessment(**bedside)).organs["renal"]  # noqa: E731
    assert renal({}, urine_ml=150, urine_hours=24).score == 4
    assert renal({}, urine_ml=400, urine_hours=24).score == 3
    assert renal({"Creatinine": 2.5}, urine_ml=600, urine_hours=24).score == 2
    assert renal({}, urine_ml=150, urine_hours=12).score is None          # not a 24-hour volume


# ---------------------------------------------------------------- blood-pressure plausibility
def test_map_outside_dbp_sbp_is_not_used():
    a = assess_patient([dict(ICULOS=1, MAP=30, SBP=135, DBP=39, **SEPTIC)], 1)
    assert a.pillars.has("bp_implausible") and not a.pillars.has("hypotension")
    assert a.tier.tier is not Tier.CRITICAL


def test_discordant_map_asks_for_confirmation_instead_of_septic_shock():
    """Inconsistent blood pressure: MAP 51 with 135/39."""
    a = assess_patient([dict(ICULOS=1, MAP=51, SBP=135, DBP=39, **SEPTIC)], 1,
                       bedside=BedsideAssessment(suspected_infection=True))
    assert a.pillars.has("map_discordant") and a.pillars.hypotension_unconfirmed
    assert a.tier.tier is Tier.WARNING and "ยืนยันค่าความดัน" in a.tier.reasons[0]
    off = assess_patient([dict(ICULOS=1, MAP=51, SBP=135, DBP=39, **SEPTIC)], 1,
                         bedside=BedsideAssessment(suspected_infection=True),
                         policy=AlertPolicy(map_consistency_check=False))
    assert off.tier.tier is Tier.CRITICAL


def test_consistent_low_map_and_values_from_different_hours_are_not_second_guessed():
    low = assess_patient([dict(ICULOS=1, MAP=58, SBP=84, DBP=45, **SEPTIC)], 1,
                         bedside=BedsideAssessment(suspected_infection=True))
    assert low.tier.tier is Tier.CRITICAL and not low.pillars.has("map_discordant")
    rows = [dict(ICULOS=1, SBP=135, DBP=39, **SEPTIC), dict(ICULOS=2, MAP=51, **SEPTIC)]
    mixed = assess_patient(rows, 2, bedside=BedsideAssessment(suspected_infection=True))
    assert not mixed.pillars.has("map_discordant") and mixed.tier.tier is Tier.CRITICAL


def test_capillary_refill_over_three_seconds_is_a_finding():
    a = assess_patient([dict(ICULOS=1, **SEPTIC)], 1, bedside=BedsideAssessment(crt_seconds=4.5))
    assert a.pillars.has("crt_prolonged")
    assert not assess_patient([dict(ICULOS=1, **SEPTIC)], 1, bedside=BedsideAssessment(crt_seconds=2)).pillars.has("crt_prolonged")


# ---------------------------------------------------------------- tier hold and silent mode
def test_critical_is_held_after_the_pressure_recovers_and_marked_as_held():
    recovered = [dict(ICULOS=1, MAP=80, SBP=120, DBP=60, **SEPTIC)]
    a = assess_patient(recovered, 1, bedside=BedsideAssessment(suspected_infection=True), critical_recently=0)
    assert a.tier.tier is Tier.CRITICAL and a.tier.held and not a.tier.critical_met
    b = assess_patient(recovered, 1, bedside=BedsideAssessment(suspected_infection=True))
    assert b.tier.tier is not Tier.CRITICAL
    c = assess_patient(recovered, 1, bedside=BedsideAssessment(suspected_infection=True), critical_recently=0,
                       policy=AlertPolicy(critical_hold_hours=0))
    assert c.tier.tier is not Tier.CRITICAL


def test_silent_mode_keeps_the_ai_out_of_the_tier():
    calm = [dict(ICULOS=1, HR=80, Temp=37, Resp=14, MAP=85, SBP=125, DBP=65)]
    assert assess_patient(calm, 1, ai_above_threshold=True).tier.tier is Tier.WARNING
    assert assess_patient(calm, 1, ai_above_threshold=True, ai_alert_active=True,
                          policy=AlertPolicy(ai_in_tier=False)).tier.tier is Tier.NORMAL


def test_alert_policy_numbers_are_validated():
    assert AlertPolicy.from_mapping({"critical_hold_hours": 3, "map_consistency_check": False}).critical_hold_hours == 3
    with pytest.raises(ValueError, match="whole number"):
        AlertPolicy.from_mapping({"snooze_hours": True})
    with pytest.raises(ValueError, match="whole number"):
        AlertPolicy.from_mapping({"rearm_hours": 200})
    with pytest.raises(ValueError, match="true or false"):
        AlertPolicy.from_mapping({"ai_in_tier": 1})


# ---------------------------------------------------------------- care events and the bundle clock
def test_care_events_are_validated():
    with pytest.raises(ValueError):
        CareEvent("fluid", 3)                       # a fluid needs a volume
    with pytest.raises(ValueError):
        CareEvent("antibiotic", 3, 500.0)
    with pytest.raises(ValueError):
        CareEvent("party", 3)
    with pytest.raises(ValueError):
        CareEvent("culture", 0)


def _bundle(events, hour, **kw) -> Bundle:
    options = dict(pathway="shock", hypoperfusion=True, hypotension=True, lactate_hour=None, weight_kg=70)
    options.update(kw)
    return bundle(CareState.of(events), hour=hour, **options)


def item(b: Bundle, code):
    return next(i for i in b.items if i.code == code)


def test_no_bundle_before_time_zero():
    assert _bundle([CareEvent("fluid", 2, 500.0)], 3).items == ()


def test_antibiotic_clock_due_overdue_done_and_late():
    t0 = CareEvent("time_zero", 10)
    assert item(_bundle([t0], 10), "antibiotic").status == care_rules.DUE
    assert item(_bundle([t0], 12), "antibiotic").status == care_rules.OVERDUE
    assert item(_bundle([t0, CareEvent("antibiotic", 11)], 12), "antibiotic").status == care_rules.DONE
    assert item(_bundle([t0, CareEvent("antibiotic", 13)], 14), "antibiotic").status == care_rules.LATE
    assert item(_bundle([t0], 12, pathway="possible"), "antibiotic").status == care_rules.DUE   # 3-hour window


def test_fluid_progress_against_30_ml_per_kg():
    t0 = CareEvent("time_zero", 10)
    part = item(_bundle([t0, CareEvent("fluid", 10, 1000.0)], 11), "fluid")
    assert part.status == care_rules.DUE and "1,000 จาก 2,100" in part.detail_th
    assert item(_bundle([t0, CareEvent("fluid", 10, 1000.0)], 14), "fluid").status == care_rules.OVERDUE
    assert item(_bundle([t0, CareEvent("fluid", 10, 1000.0), CareEvent("fluid", 11, 1100.0)], 12),
                "fluid").status == care_rules.DONE
    risky = item(_bundle([t0], 14, fluid_caution=("หัวใจล้มเหลว",)), "fluid")
    assert risky.status == care_rules.INDIVIDUAL                 # never "overdue" for an individualised volume


def test_cultures_after_antibiotics_or_never_are_flagged():
    t0 = CareEvent("time_zero", 10)
    assert item(_bundle([t0, CareEvent("antibiotic", 10), CareEvent("culture", 11)], 12), "culture").status == care_rules.LATE
    assert item(_bundle([t0, CareEvent("antibiotic", 10)], 12), "culture").status == care_rules.OVERDUE


def test_measured_lactate_after_time_zero_counts_as_done():
    t0 = CareEvent("time_zero", 10)
    assert item(_bundle([t0], 12, lactate_hour=11), "lactate").status == care_rules.DONE
    assert item(_bundle([t0], 12, lactate_hour=8), "lactate").status == care_rules.DUE


def test_next_bundle_action_is_the_overdue_item_first():
    b = _bundle([CareEvent("time_zero", 10)], 12)
    assert b.next_action.code == "antibiotic" and b.next_action.status == care_rules.OVERDUE


# ---------------------------------------------------------------- 24-hour oxygenation
def test_worst_oxygenation_pairs_each_hour_with_the_fio2_valid_then():
    from sepsislens.domain.oxygenation import worst_oxygenation
    rows = [dict(ICULOS=1, FiO2=0.8, O2Sat=96), dict(ICULOS=4, O2Sat=94), dict(ICULOS=12, O2Sat=90),
            dict(ICULOS=20, FiO2=0.4, O2Sat=99, PaO2=70), dict(ICULOS=30, O2Sat=97)]
    pf, sf = worst_oxygenation(rows, 20)
    assert sf.hour == 4 and sf.ratio == pytest.approx(94 / 0.8)           # hour 12: FiO2 is 11 h old, not paired
    assert pf.ratio == pytest.approx(175) and pf.hour == 20               # SpO2 99 % is not used for S/F
    pf2, sf2 = worst_oxygenation(rows, 30)                                 # hours 1-4 left the 24 h look-back
    assert sf2 is None and pf2.hour == 20                                  # hour 30: FiO2 10 h old, not paired
    assert worst_oxygenation(rows, 3)[1].hour == 1                         # nothing after the asked hour


def test_wall_view_fits_twenty_beds_with_the_six_most_urgent_large():
    from sepsislens.ui import components as html, viewmodel as vm
    status = vm.DataStatus(vm.CURRENT, "ข้อมูลเป็นปัจจุบัน")
    cards = [vm.WallCard(f"{i:02d}", f"p{i}", Tier.CRITICAL if i in (3, 9) else Tier.WATCH if i < 6 else Tier.NORMAL,
                         "x", "1%", "act" if i == 3 else "", "now", "", status) for i in range(1, 21)]
    out = html.wall(cards)
    large, rest = out.split('<div class="sl-wall-rest">')
    assert large.count('class="sl-card') == 6 and rest.count('class="sl-mini"') == 14
    assert large.index(" 03</span>") < large.index(" 09</span>") < large.index(" 01</span>")


def test_fluid_before_time_zero_is_shown_but_not_counted():
    t0 = CareEvent("time_zero", 12)
    b = _bundle([CareEvent("fluid", 3, 1000.0), t0], 13)
    fluid = item(b, "fluid")
    assert "0 จาก 2,100" in fluid.detail_th and "ก่อน time zero อีก 1,000 mL" in fluid.detail_th
