"""Live mode: HL7 v2 / FHIR inbox -> scored ICU hours (red-team finding D: no HIS integration)."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from sepsislens.adapters.datasets import hl7v2
from sepsislens.adapters.datasets.base_adapter import PatientRef
from sepsislens.adapters.datasets.thai_hospital_adapter import ThaiHospitalAdapter
from sepsislens.infrastructure import database as db, demo_feed
from sepsislens.infrastructure.config import load_yaml
from sepsislens.infrastructure.engine import AI, SepsisEngine
from sepsislens.infrastructure.live import LiveWard
from tests.conftest import make_frame
from tests.infrastructure.test_infrastructure import StubPredictor

ADMIT = datetime(2026, 11, 12, 1, 10)            # UTC


@pytest.fixture
def live_config(project_root):
    return load_yaml(project_root / "configs" / "datasets" / "live_inbox.yaml")


def adapter_for(inbox, config):
    return ThaiHospitalAdapter(dict(config, path=str(inbox / "*")))


def write_feed(inbox, config, now, frames, care=None):
    loinc = demo_feed.loinc_of(config["codes"])
    for index, (pid, frame) in enumerate(frames.items()):
        demo_feed.write_patient(inbox, pid, frame, ADMIT + timedelta(minutes=30 * index), now, loinc,
                                care=(care or {}).get(pid, ()))


def rxa(when, code, amount, unit, status):
    """RXA segment with RXA-3 time, RXA-5 code, RXA-6 amount, RXA-7 units, RXA-20 completion status."""
    fields = ["RXA", "0", "1", when, "", code, amount, unit] + [""] * 12 + [status]
    assert fields[20] == status
    return "|".join(fields)


def test_hl7_v2_results_administrations_and_cultures(tmp_path, live_config):
    message = "\r".join([
        r"MSH|^~\&|LIS|HOSP|SEPSISLENS|ICU|20261112093000+0700||ORU^R01|MSG001|P|2.5",
        "PID|1||AN6901^^^HOSP||ผู้ป่วย^ทดสอบ||19580101|M",
        "PV1|1|I|ICU^05^07" + "|" * 41 + "20261112081000+0700",              # PV1-44 admit time
        "OBR|1||R1|600-7^Blood culture^LN|||20261112090500+0700",
        "OBX|1|NM|8867-4^HR^LN||118|/min|||||F|||20261112083000+0700",
        "OBX|2|NM|8478-0^MAP^LN||58|mm[Hg]|||||F|||20261112083000+0700",
        "OBX|3|NM|2524-7^Lactate^LN||4.2|mmol/L|||||F|||20261112091500+0700",
        "OBX|4|NM|2160-0^Creatinine^LN||530|umol/L|||||F|||20261112091500+0700",
        "OBX|5|NM|8867-4^HR^LN||300|/min|||||X|||20261112092000+0700",           # cancelled: ignored
        "OBX|6|NM|8310-5^Temp^LN||38.9|furlongs|||||F|||20261112092000+0700",     # unknown unit: rejected
    ]) + "\n" + "\r".join([
        r"MSH|^~\&|PHARM|HOSP|SEPSISLENS|ICU|20261112094000+0700||RAS^O17|MSG002|P|2.5",
        "PID|1||AN6901",
        rxa("20261112092000+0700", "J01DD04^Ceftriaxone^ATC", "2", "g", "CP"),
        rxa("20261112093000+0700", "B05BB01^Ringer^ATC", "1", "L", "CP"),
        rxa("20261112093500+0700", "C01CA03^Norepinephrine^ATC", "4", "mg", "NA"),       # not administered
    ])
    (tmp_path / "msgs.hl7").write_text(message, encoding="utf-8")
    adapter = ThaiHospitalAdapter(dict(live_config, format="hl7v2", path=str(tmp_path / "msgs.hl7")))
    ref = PatientRef("AN6901", "LIVE")
    frame = adapter.load_patient(ref)
    assert str(adapter.admission_time(ref)) == "2026-11-12 01:10:00" and adapter.bed_of(ref) == "07"
    first = frame.iloc[0]
    assert (first.HR, first.MAP) == (118, 58) and np.isnan(frame.Temp).all()
    assert frame.Lactate.dropna().iloc[0] == 4.2
    assert frame.Creatinine.dropna().iloc[0] == pytest.approx(530 / 88.4)          # SI converted
    assert (frame.Age == 68).all() and (frame.Gender == 1).all()
    assert adapter.unit_rejections == {"Temp [furlongs]": 1}
    care = adapter.load_care_events(ref)
    assert care.kind.tolist() == ["culture", "antibiotic", "fluid"]
    assert care.value.tolist()[2] == 1000.0                                         # 1 L -> mL


def test_hl7_time_offsets_and_separators():
    assert hl7v2.parse_time("20261112083000+0700") == datetime(2026, 11, 12, 1, 30)
    assert hl7v2.parse_time("202611120830", assume_offset="+07:00") == datetime(2026, 11, 12, 1, 30)
    assert hl7v2.parse_time("202611120830") == datetime(2026, 11, 12, 8, 30)
    assert hl7v2.parse_time("garbage") is None
    message = hl7v2.parse("MSH#^~\\&#A#B#C#D#20261112##ORU^R01#X9#P#2.5\nPID#1##P1")[0]
    assert message.control_id == "X9" and message.first("PID").get(3) == "P1"


def test_live_ward_scores_only_completed_hours_and_catches_up(tmp_path, live_config):
    inbox = tmp_path / "inbox"
    frames = {"P1": make_frame(10, HR=[80.0, 85, 90, 130, 135, 140, 100, 90, 85, 80]), "P2": make_frame(6)}
    now = ADMIT + timedelta(hours=5, minutes=25)          # P1 hour 5 ended at 06:10; close_after 60 -> 4 complete
    write_feed(inbox, live_config, now, frames)
    engine = SepsisEngine(tmp_path / "live.db", StubPredictor())
    ward = LiveWard(engine, adapter_for(inbox, live_config), now=now, close_after_minutes=60)
    report = ward.poll()
    assert sorted(report["admitted"]) == ["P1", "P2"] and report["unit_rejections"] == {}
    hours = dict(engine.con.execute("SELECT patient_id, MAX(hour_idx) FROM observations GROUP BY patient_id"))
    assert hours == {"P1": 4, "P2": 3}                    # P2 admitted 30 min later
    snap = ward.snapshot()
    assert snap["state"]["status"] == "live" and all(b["live"] and not b["stream_ended"] for b in snap["beds"])
    assert {b["bed"] for b in snap["beds"]} == {"01", "02"}
    assert next(b for b in snap["beds"] if b["patient_id"] == "P1")["alert_status"] == "active"   # HR 130 at h4
    ward.close()

    later = now + timedelta(hours=3)
    write_feed(inbox, live_config, later, frames)
    engine = SepsisEngine(tmp_path / "live.db", StubPredictor())
    ward = LiveWard(engine, adapter_for(inbox, live_config), now=later, close_after_minutes=60)
    assert ward.poll()["hours_scored"] == 6                # 3 more hours for each patient, nothing repeated
    assert dict(engine.con.execute("SELECT patient_id, MAX(hour_idx) FROM observations GROUP BY patient_id")) == \
        {"P1": 7, "P2": 6}
    assert len(engine.alerts("P1", ward.config["patients"][0]["admission_id"], AI)) == 1
    assert db.verify_audit(engine.con)["ok"]
    ward.close()


def test_feed_care_events_are_recorded_once_and_preadmission_ones_are_marked(tmp_path, live_config):
    inbox = tmp_path / "inbox"
    care = {"P1": [("antibiotic", ADMIT - timedelta(minutes=40), None, "J01DD04"),
                   ("fluid", ADMIT + timedelta(hours=1, minutes=10), 1000, "B05BB01"),
                   ("culture", ADMIT + timedelta(minutes=50), None, "600-7"),
                   ("fluid", ADMIT + timedelta(hours=7), 500, "B05BB01")]}
    now = ADMIT + timedelta(hours=4, minutes=30)
    write_feed(inbox, live_config, now, {"P1": make_frame(8)}, care)
    engine = SepsisEngine(tmp_path / "live.db", StubPredictor())
    ward = LiveWard(engine, adapter_for(inbox, live_config), now=now)
    assert ward.poll()["care_recorded"] == 3              # the 7-hour fluid is not due yet
    admission = ward.config["patients"][0]["admission_id"]
    state = engine.care_at("P1", admission, 99)
    assert [(e.kind, e.hour) for e in state.events] == [("antibiotic", 1), ("culture", 1), ("fluid", 2)]
    assert "ก่อนเข้า ICU" in state.first("antibiotic").note and state.fluid_ml() == 1000
    assert ward.poll()["care_recorded"] == 0              # the same feed again: nothing duplicated
    ward.close()


def test_discharged_patient_is_not_readmitted_and_manual_admission_is_refused(tmp_path, live_config):
    inbox = tmp_path / "inbox"
    now = ADMIT + timedelta(hours=4)
    write_feed(inbox, live_config, now, {"P1": make_frame(6)})
    engine = SepsisEngine(tmp_path / "live.db", StubPredictor())
    ward = LiveWard(engine, adapter_for(inbox, live_config), now=now)
    ward.poll()
    spec = ward.config["patients"][0]
    ward.discharge("P1", admission_id=spec["admission_id"], session_id=ward.config["session_id"], actor="admin")
    assert ward.poll()["admitted"] == [] and ward.snapshot()["beds"] == []
    with pytest.raises(ValueError, match="ข้อมูลสด"):
        ward.admit_to_bed("LIVE", "P9", "02", session_id=ward.config["session_id"])
    ward.close()


def test_fhir_round_trip_keeps_values_and_units(tmp_path, live_config):
    frame = make_frame(3, WBC=[12.5, np.nan, 15.0], Creatinine=[1.4, np.nan, np.nan], Lactate=[np.nan, 4.1, np.nan],
                       FiO2=[0.4, 0.5, np.nan], pH=[7.31, np.nan, np.nan])
    inbox = tmp_path / "inbox"
    write_feed(inbox, live_config, ADMIT + timedelta(hours=10), {"P1": frame})
    back = adapter_for(inbox, live_config).load_patient(PatientRef("P1", "LIVE"))
    for name in ("HR", "MAP", "SBP", "Temp", "WBC", "Creatinine", "Lactate", "FiO2", "pH"):
        assert np.allclose(back[name].to_numpy(dtype=float), frame[name].to_numpy(dtype=float), equal_nan=True), name
    assert (back.Age == 60).all() and (back.Gender == 1).all() and (back.Unit1 == 1).all()


def test_a_stopped_feed_shows_a_gap_not_current_data(tmp_path, live_config):
    from sepsislens.ui import viewmodel as vm
    inbox = tmp_path / "inbox"
    now = ADMIT + timedelta(hours=5, minutes=30)
    write_feed(inbox, live_config, now, {"P1": make_frame(10)})
    engine = SepsisEngine(tmp_path / "live.db", StubPredictor())
    ward = LiveWard(engine, adapter_for(inbox, live_config), now=now)
    ward.poll()
    assert vm.data_status(ward.snapshot()["beds"][0], "live").code == vm.CURRENT
    ward.close()
    later = now + timedelta(hours=3)                      # no new file for 3 hours: hours 5-6 were already in
    engine = SepsisEngine(tmp_path / "live.db", StubPredictor())   # the inbox, hour 7 has ended without data
    ward = LiveWard(engine, adapter_for(inbox, live_config), now=later)
    ward.poll()
    status = vm.data_status(ward.snapshot()["beds"][0], "live")
    assert status.code == vm.GAP and status.label_th.startswith("ไม่มีข้อมูลใหม่ 1 ชม. · ข้อมูลล่าสุด ICU ชม.ที่ 6")
    ward.close()
