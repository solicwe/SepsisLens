"""View-model rules (freshness, end of stream, risk wording), HTML safety and the Streamlit screen."""
import numpy as np
import pytest

from sepsislens.domain.alert_policy import Tier
from sepsislens.domain.assessment import assess_patient
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.variables import Pillar
from sepsislens.ui import charts, components, theme, viewmodel as vm
from tests.conftest import make_frame, needs_physionet


def bed(**overrides):
    data = dict(patient_id="p1", site="A", ward="ICU-1", bed="03", admission_id="adm", revealed_icu_hour=6,
                current_icu_hour=6, last_source_hour=40, stream_ended=False, latest_score=0.05,
                latest_probability=0.04, threshold=0.0367, calibration_status="platt_validation",
                alert_status="no alert", first_alert_hour=None, alert_id=None, sirs_alert=None, tier="NORMAL",
                trend=[dict(iculos=h, score_raw=0.01 * h, p_calibrated=0.008 * h) for h in range(1, 7)],
                assessment_trend=[dict(iculos=h, sirs_lower=h % 3, sirs_upper=min(4, h % 3 + 1), sirs_decision="UNKNOWN",
                                       qsofa_lower=0, qsofa_upper=1, sofa_known=0, tier="NORMAL") for h in range(1, 7)],
                model_id="m", model_fingerprint="f")
    data.update(overrides)
    return data


def view(history, hour, bed_overrides=None, bedside=BedsideAssessment(), **assess):
    assessment = assess_patient(history.to_dict("records"), hour, bedside=bedside, **assess)
    return dict(bed=bed(current_icu_hour=hour, revealed_icu_hour=hour, **(bed_overrides or {})),
                history=history[history.ICULOS <= hour], assessment=assessment, bedside=bedside)


SEPTIC = make_frame(6, HR=[88, 96, 104, 112, 120, 128.0], Temp=[37.0, 37.4, 38.2, 38.6, 38.9, 39.1],
                    MAP=[82, 78, 72, 68, 63, 58.0], SBP=[118, 112, 104, 98, 90, 84.0], Resp=[18, 20, 22, 24, 26, 28.0],
                    Lactate=[np.nan, np.nan, np.nan, 2.6, np.nan, 4.4], WBC=[np.nan, 15.2] + [np.nan] * 4,
                    Age=[72.0] * 6)


# ---------------------------------------------------------------- data freshness
def test_freshness_waiting_current_gap_and_end_of_stream():
    assert vm.data_status(bed(current_icu_hour=None, revealed_icu_hour=0), "ready").code == vm.WAITING
    assert vm.data_status(bed(), "running").label_th == "ข้อมูลเป็นปัจจุบัน"
    gap = vm.data_status(bed(revealed_icu_hour=9), "running")
    assert gap.code == vm.GAP and "ไม่มีข้อมูลใหม่ 3 ชม." in gap.label_th
    ended = vm.data_status(bed(revealed_icu_hour=9, stream_ended=True, last_source_hour=6), "running")
    assert ended.code == vm.ENDED and "สิ้นสุดข้อมูล (End of Stream)" in ended.label_th and "ชม.ที่ 6" in ended.label_th
    assert not ended.is_live


def test_last_hour_of_a_record_is_still_current_until_the_clock_moves_on():
    at_last_hour = bed(stream_ended=True, last_source_hour=6)
    assert vm.data_status(at_last_hour, "running").code == vm.CURRENT
    assert vm.data_status(at_last_hour, "completed").code == vm.ENDED      # the whole ward has finished


def test_freshness_reports_stale_and_missing_key_labs():
    history = make_frame(30, WBC=[12.0] + [np.nan] * 29, Lactate=[np.nan] * 28 + [1.8, np.nan])
    status = vm.data_status(bed(current_icu_hour=30, revealed_icu_hour=30), "running",
                            assess_patient(history.to_dict("records"), 30),
                            {"key_labs": ["Lactate", "WBC", "Creatinine"], "lab_stale_hours": 24})
    assert status.stale_labs == (("WBC", 29),) and status.missing_labs == ("Creatinine",)
    assert "ผลแล็บค้างเกินกำหนด: WBC (29 ชม.)" in status.text_th and "ยังไม่มีผล: Creatinine" in status.text_th
    assert status.expected == 9 and status.available == 7                   # 6 vitals + lactate still valid


# ---------------------------------------------------------------- risk number
def test_risk_readout_is_named_honestly():
    calibrated = vm.risk_readout(0.05, 0.04, 0.0367, threshold_probability=0.034, base_rate=0.018)
    assert calibrated.value_text == "4.0%" and calibrated.calibrated and calibrated.above
    assert "ปรับเทียบแล้ว" in calibrated.caption_th and "2.2 เท่า" in calibrated.relative_th
    assert 0 < calibrated.threshold_fraction < calibrated.fraction <= 1
    raw = vm.risk_readout(0.41, None, 0.629)
    assert raw.value_text == "0.410" and not raw.calibrated and "ยังไม่ใช่ความน่าจะเป็น" in raw.caption_th
    assert raw.relation_th == "ต่ำกว่าเกณฑ์แจ้งเตือน" and vm.risk_readout(None, None, 0.6) is None


# ---------------------------------------------------------------- ward strip
def test_ward_tiles_sort_mark_tiers_and_include_vacant_beds():
    snapshot = dict(state=dict(status="running", current_hour=9), beds=[
        bed(bed="02", patient_id="b", tier="CRITICAL", alert_status="active"),
        bed(bed="01", patient_id="a", tier="WATCH", revealed_icu_hour=9, stream_ended=True, last_source_hour=6)],
        vacant_beds=[dict(ward="ICU-1", bed="03")])
    tiles = vm.ward_tiles(snapshot, threshold_probability=0.034)
    assert [(t.bed, t.tier, t.vacant) for t in tiles] == [("01", Tier.WATCH, False), ("02", Tier.CRITICAL, False),
                                                           ("03", Tier.NORMAL, True)]
    assert tiles[0].status.code == vm.ENDED and tiles[1].risk_text == "4.0%" and tiles[1].alert_pending
    assert vm.ward_counts(tiles) == dict(beds=3, patients=2, critical=1, warning=0, watch=1, pending=1)
    assert components.bed_label(tiles[0]).startswith("‖ 01") and components.bed_label(tiles[2]) == "03\nว่าง"
    css = theme.bed_strip_css(tiles, "b")
    assert ".st-key-bedstrip .st-key-bed-02 button { background:#FF3B30" in css and "outline:2px solid #FFFFFF" in css
    assert ".st-key-bedstrip .st-key-bed-01 button { opacity:0.55" in css
    assert ".st-key-bedstrip .st-key-bed-03 button { border-style:dashed" in css


# ---------------------------------------------------------------- the selected patient
def test_patient_screen_assembles_vitals_pillars_advice_and_summary():
    screen = vm.patient_screen(view(SEPTIC, 6, {"latest_score": 0.2, "latest_probability": 0.15, "tier": "CRITICAL"},
                                    BedsideAssessment(weight_kg=60), ai_above_threshold=True), "running",
                               threshold_probability=0.034, base_rate=0.018)
    assert screen.tier is Tier.CRITICAL and screen.status.code == vm.CURRENT and screen.advice_is_current
    vitals = {t.name: t for t in screen.vitals}
    assert list(vitals) == ["HR", "MAP", "SBP", "Resp", "O2Sat", "Temp"]
    assert vitals["HR"].value_text == "128" and vitals["HR"].abnormal and vitals["MAP"].abnormal
    assert vitals["Temp"].value_text == "39.1" and len(vitals["HR"].spark) == 6 and not vitals["O2Sat"].abnormal
    assert set(screen.pillars) == {Pillar.SYMPTOMS, Pillar.EXAM, Pillar.LABS}
    assert screen.pillars[Pillar.EXAM][0].status.value == "present"          # present findings come first
    assert screen.treatment.pathway == "shock" and screen.treatment.fluid.volume_ml == 1800
    assert "MAP 60–65" in screen.treatment.map_target_th and screen.age == 72 and screen.sex_th == "ชาย"
    assert "lactate_repeat" in [w.code for w in screen.workup] or "lactate" in [w.code for w in screen.workup]
    assert len(screen.summary.lines) == 3 and "เตียง 03" in screen.summary.lines[0]


def test_expired_vital_is_shown_as_old_not_as_current():
    history = make_frame(12, HR=[110.0] + [np.nan] * 11)
    screen = vm.patient_screen(view(history, 12), "running")
    heart = next(t for t in screen.vitals if t.name == "HR")
    assert heart.value_text == "110" and heart.expired and heart.age_hours == 11 and not heart.abnormal
    assert "ค่าเก่า 11 ชม." in components.vitals(screen.vitals)


def test_advice_is_withheld_when_the_stream_has_ended():
    ended = dict(view(SEPTIC, 6, {"tier": "CRITICAL", "stream_ended": True, "last_source_hour": 6}, ai_above_threshold=True))
    ended["bed"]["revealed_icu_hour"] = 11
    screen = vm.patient_screen(ended, "running")
    assert screen.status.code == vm.ENDED and not screen.advice_is_current
    assert "ไม่แสดงคำแนะนำ" in components.workup(screen) and "ไม่แสดงคำแนะนำ" in components.treatment(screen.treatment, screen)
    assert "ส่งตรวจด่วน" not in " ".join(screen.summary.lines) and "สิ้นสุดข้อมูล" in screen.summary.lines[2]
    assert "ไม่ใช่ค่าปัจจุบัน" in components.banner(screen) and 'class="sl-fresh ended"' in components.freshness(screen.status)


def test_waiting_patient_renders_without_data():
    screen = vm.patient_screen(dict(bed=bed(current_icu_hour=None, revealed_icu_hour=0, latest_score=None,
                                            latest_probability=None, trend=[], assessment_trend=[]),
                                    history=None, assessment=None, bedside=BedsideAssessment()), "ready")
    assert screen.assessment is None and screen.risk is None and screen.tier is Tier.NORMAL
    assert "รอข้อมูล" in components.patient_header(screen) and "ยังไม่มีคะแนน AI" in components.banner(screen)
    assert "เริ่มรับข้อมูล" in components.summary(screen)


def test_html_builders_escape_untrusted_text():
    hostile = '<script>alert("x")</script>'
    screen = vm.patient_screen(view(SEPTIC, 6, {"patient_id": hostile, "site": hostile}, ai_above_threshold=True), "running")
    for markup in (components.patient_header(screen), components.banner(screen), components.pillars(screen),
                   components.scores(screen), components.workup(screen), components.treatment(screen.treatment, screen),
                   components.summary(screen), components.brand(hostile, hostile, hostile)):
        assert "<script>" not in markup
    assert "&lt;script&gt;" in components.patient_header(screen)


def test_sparkline_breaks_at_gaps_and_handles_sparse_data():
    assert "<polyline" not in components.sparkline([None, 80.0, None], "#fff")
    svg = components.sparkline([80.0, 90.0, None, 100.0, 110.0, None, 95.0], "#46E08A")
    assert svg.count("<polyline") == 2 and svg.count("<circle") == 1


def test_timeline_shows_only_revealed_hours_with_threshold_and_alert_marker():
    patient = bed(first_alert_hour=4)
    frames = vm.timeline_frames(patient, SEPTIC)
    assert frames["scores"].iculos.max() == 6 and frames["labs"].lab.tolist() == ["Lactate", "Lactate", "WBC"]
    figure = charts.timeline_figure(frames, patient, calibrated=True, threshold_value=3.4)
    assert max(max(trace.x) for trace in figure.data if len(trace.x)) == 6
    texts = [a.text for a in figure.layout.annotations]
    assert "เกณฑ์แจ้งเตือน" in texts and "AI เตือนครั้งแรก" in texts
    labels = [t for t in figure.data[-1].text if t]
    assert sorted(labels) == ["15.2", "4.4"]              # only the latest result of each test is written
    assert charts.lab_is_abnormal("Lactate", 2.6) and not charts.lab_is_abnormal("WBC", 8.0)
    empty = charts.timeline_figure(vm.timeline_frames(bed(trend=[], assessment_trend=[]), None), bed(),
                                   calibrated=False, threshold_value=0.629)
    assert empty.layout.height is None and empty.layout.autosize      # fills its container on the monitor
    fixed = charts.timeline_figure(frames, patient, calibrated=True, threshold_value=3.4, height=300)
    assert fixed.layout.height == 300


def test_freshness_badge_uses_clinical_lab_names():
    history = make_frame(3)
    status = vm.data_status(bed(current_icu_hour=3, revealed_icu_hour=3), "running",
                            assess_patient(history.to_dict("records"), 3), {"key_labs": ["Bilirubin_total", "WBC"]})
    assert status.lab_note_th == "ยังไม่มีผล: Bilirubin, WBC"


# ---------------------------------------------------------------- Streamlit screen
def button(at, key):
    return next(b for b in at.button if b.key == key)


def page_html(at):
    return " ".join(h.body for h in at.get("html"))


def new_app(tmp_path, project_root):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=180)
    at.session_state["sl-db"] = str(tmp_path / "ui.db")
    return at


@needs_physionet
def test_streamlit_monitor_end_to_end(tmp_path, project_root):
    at = new_app(tmp_path, project_root)
    at.run()
    assert not at.exception and not at.error
    beds = [b for b in at.button if (b.key or "").startswith("bed-")]
    assert len(beds) == 4 and all(b.label.startswith("○ 0") for b in beds)        # default: clean 4-bed ward
    page = page_html(at)
    assert "รอข้อมูลชั่วโมงแรก" in page and "Research Prototype" in page
    assert "ระบบสนับสนุนการตัดสินใจทางคลินิก แพทย์ผู้รักษาเป็นผู้ตัดสินใจขั้นสุดท้าย" in page
    assert [b.label for b in at.button][:4] == ["เริ่ม", "หยุด", "+1 ชม.", "เริ่มใหม่"]

    for _ in range(9):
        button(at, "sl-step").click().run()           # +1 h works while the ward is not running
    assert not at.exception and not at.error
    assert "ชั่วโมงที่</small><b>9<" in page_html(at)
    labels = {b.key: b.label for b in at.button if (b.key or "").startswith("bed-")}
    assert labels["bed-01"].startswith("◆ 01")        # p016905 is in the critical tier by hour 9
    page = page_html(at)
    assert "ข้อมูลเป็นปัจจุบัน" in page and "sl-vitals" in page and "sl-pillars" in page
    assert "วิกฤต: สงสัย Septic shock" in page and "SSC 2026 Rec 16" in page
    assert "สรุปตามกฎจากค่าของผู้ป่วย" in page and "SepsisLabel" not in page
    assert len(at.get("plotly_chart")) == 1

    # A bedside tick is stored, audited and shown, without touching the AI score or the clock.
    pills = next(w for w in at.get("button_group") if w.key.startswith("sl-flags-"))
    pills.set_value(["dyspnea"]).run()
    assert not at.exception and not at.error and "หอบเหนื่อย" in page_html(at)
    button(at, "bed-02").click().run()
    assert at.session_state["sl-selected"] == "p000438" and "ชั่วโมงที่</small><b>9<" in page_html(at)

    from sepsislens.infrastructure import database as db
    con = db.connect(tmp_path / "ui.db")
    try:
        assert db.verify_audit(con)["ok"]
        assert con.execute("SELECT COUNT(*) FROM audit_log WHERE action='bedside'").fetchone()[0] == 1
        assert con.execute("SELECT MAX(hour_idx) FROM observations").fetchone()[0] == 9
    finally:
        con.close()


@needs_physionet
def test_ward_setup_bed_count_model_and_restart(tmp_path, project_root):
    at = new_app(tmp_path, project_root)
    at.run()
    button(at, "sl-step").click().run()
    # 20-bed ward with the strict v2 operating point, chosen from the set-up menu.
    at.segmented_control(key="sl-beds-choice").set_value("20").run()
    at.radio(key="sl-model").set_value("xgb_clinical_v2_strict").run()
    assert "เริ่มหอผู้ป่วยใหม่ 20 เตียง" in [b.label for b in at.button]
    button(at, "sl-new-ward").click().run()
    assert not at.exception and not at.error
    beds = [b for b in at.button if (b.key or "").startswith("bed-")]
    assert len(beds) == 20 and "ชั่วโมงที่</small><b>0<" in page_html(at)
    assert "v2 คุมการเตือนผิดเข้ม" in page_html(at)
    # Custom count, then "restart" uses the set-up choices: every bed back to hour 1 with the same roster.
    at.segmented_control(key="sl-beds-choice").set_value("กำหนดเอง").run()
    at.number_input(key="sl-beds-custom").set_value(6).run()
    button(at, "sl-reset").click().run()
    beds = [b for b in at.button if (b.key or "").startswith("bed-")]
    assert len(beds) == 6 and at.session_state["sl-selected"] == "p016905"
    from sepsislens.infrastructure.simulator import session_info
    config, state = session_info(tmp_path / "ui.db")
    assert state == {"status": "ready", "current_hour": 0}
    assert [p["patient_id"] for p in config["patients"]] == ["p016905", "p000438", "p108381", "p000009",
                                                            "p000029", "p100004"]
    assert config["model_id"] == "xgb_clinical_v2_strict"


@needs_physionet
def test_controls_never_advance_the_clock(tmp_path, project_root):
    at = new_app(tmp_path, project_root)
    at.session_state["sl-speed"] = 0.5
    at.run()
    button(at, "sl-start").click().run()               # running: the hourly timer is armed
    hour = page_html(at).split("ชั่วโมงที่</small><b>")[1].split("<")[0]
    for key in ("bed-02", "bed-03", "bed-01", "bed-04"):
        button(at, key).click().run()                  # each click is a rerun; none may reveal an hour
    assert page_html(at).split("ชั่วโมงที่</small><b>")[1].split("<")[0] == hour
    button(at, "sl-pause").click().run()
    assert "หยุดชั่วคราว" in page_html(at)
