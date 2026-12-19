"""Screen rules added after the red-team audit (2026-11-12)."""
from sepsislens.domain.alert_policy import Tier
from sepsislens.ui import components as html, theme, viewmodel as vm


def bed(**overrides):
    base = dict(patient_id="p1", site="A", ward="ICU-1", bed="01", admission_id="a", revealed_icu_hour=5,
                current_icu_hour=5, stream_ended=False, latest_score=0.9, latest_probability=0.06, threshold=0.5,
                alert_status="active", alert_hour=3, alert_count=1, alert_ack_reason=None, alert_expired_hour=None,
                alert_snooze_until=None, sirs_alert=dict(id=2, state="active", raised_iculos=2), tier="WARNING",
                silent=False)
    base.update(overrides)
    return base


def test_bed_switch_css_hides_only_stale_workspace_elements():
    assert '.st-key-workspace [data-stale="true"]' in theme.SWITCH_CSS and "visibility:hidden" in theme.SWITCH_CSS
    assert "[data-stale=\"true\"] {{ opacity:1" not in theme.CSS and '[data-stale="true"] { opacity:1' in theme.CSS


def test_silent_ward_tiles_show_no_ai_number_and_only_sirs_pending():
    snapshot = dict(state=dict(status="running", current_hour=5), silent=True,
                    beds=[bed(silent=True), bed(bed="02", patient_id="p2", silent=True, sirs_alert=None)])
    tiles = vm.ward_tiles(snapshot, 0.03)
    assert [t.risk_text for t in tiles] == ["", ""]
    assert [t.alert_pending for t in tiles] == [True, False]          # SIRS still needs acknowledging


def test_alert_stamp_names_the_episode_and_its_outcome():
    assert vm.alert_stamp(bed()) == "AI แจ้งเตือน ICU ชม.ที่ 3 · รอรับทราบ"
    assert "หมดอายุโดยไม่มีผู้รับทราบ (ชม.ที่ 9)" in vm.alert_stamp(bed(alert_status="expired", alert_expired_hour=9))
    stamp = vm.alert_stamp(bed(alert_status="acknowledged", alert_ack_reason="not_sepsis", alert_snooze_until=15,
                               alert_count=2))
    assert "(ครั้งที่ 2)" in stamp and "ไม่ใช่ sepsis ตอนนี้" in stamp and "พักเตือนซ้ำถึง ชม.ที่ 15" in stamp
    assert vm.alert_stamp(bed(silent=True)) == ""


def test_wall_cards_are_ordered_by_severity_and_escaped():
    status = vm.DataStatus(vm.CURRENT, "ข้อมูลเป็นปัจจุบัน")
    cards = [vm.WallCard("01", "p1", Tier.WATCH, "เฝ้าระวัง", "1.0%", "", "soon", "", status),
             vm.WallCard("02", "p<2>", Tier.CRITICAL, "วิกฤต", "6.0%", "ให้ยาปฏิชีวนะ", "now", "Sepsis +2 ชม.", status)]
    out = html.wall(cards)
    assert out.index(" 02</span>") < out.index(" 01</span>") and "p&lt;2&gt;" in out
    assert "grid-template-columns:repeat(2" in out
