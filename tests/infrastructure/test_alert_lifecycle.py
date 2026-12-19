"""Alert lifecycle, care events and the schema-3 migration (red-team audit 2026-11-12)."""
import sqlite3

import pytest

from sepsislens.domain.alert_policy import AlertPolicy
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.care import CareEvent
from sepsislens.infrastructure import database as db
from sepsislens.infrastructure.engine import AI, SIRS, EngineError, SepsisEngine
from sepsislens.infrastructure.simulator import ReplaySimulator, ward_policy
from tests.conftest import MemoryAdapter, make_frame
from tests.infrastructure.test_infrastructure import StubPredictor, hour_row

HIGH, LOW = 150.0, 80.0               # stub score = HR / 200, threshold 0.6


def make_engine(tmp_path, **policy):
    engine = SepsisEngine(tmp_path / "t.db", StubPredictor(), policy=AlertPolicy(**policy))
    engine.admit_patient("p1", "A", bed="01")
    return engine


def feed(engine, hours_hr):
    for hour, hr in hours_hr:
        engine.process_hour("p1", hour_row(hour, HR=hr))


def ai_alerts(engine):
    return [dict(r) for r in engine.alerts("p1", "admission", AI)]


def test_unacknowledged_alert_expires_after_hours_without_trigger_and_stops_holding_the_tier(tmp_path):
    """Audit: bed 01 stayed 'warning' at 1.2 % risk because nobody acknowledged."""
    engine = make_engine(tmp_path, alert_expire_hours=3)
    feed(engine, [(1, HIGH), (2, LOW), (3, LOW)])
    assert ai_alerts(engine)[0]["state"] == "active"
    assert engine.assess("p1", "admission", 3).tier.tier.name == "WARNING"
    feed(engine, [(4, LOW)])
    alert = ai_alerts(engine)[0]
    assert alert["state"] == "expired" and alert["expired_iculos"] == 4 and alert["ack_by"] is None
    assert engine.assess("p1", "admission", 4).tier.tier.name != "WARNING"
    actions = [r["action"] for r in engine.con.execute("SELECT action FROM audit_log")]
    assert "alert_expire" in actions
    engine.close()


def test_a_new_alert_needs_the_trigger_off_for_rearm_hours_after_closing(tmp_path):
    engine = make_engine(tmp_path, rearm_hours=3, alert_expire_hours=24)
    feed(engine, [(1, HIGH)])
    engine.acknowledge(ai_alerts(engine)[0]["id"], "nurse A", reason="assessed", hour=1)
    feed(engine, [(2, HIGH), (3, LOW), (4, LOW), (5, HIGH)])          # only 2 h off: no new alert
    assert len(ai_alerts(engine)) == 1
    feed(engine, [(6, LOW), (7, LOW), (8, LOW), (9, HIGH)])           # 3 h off, then a new crossing
    alerts = ai_alerts(engine)
    assert len(alerts) == 2 and alerts[1]["raised_iculos"] == 9 and alerts[1]["state"] == "active"
    engine.close()


def test_not_sepsis_snoozes_new_ai_alerts(tmp_path):
    engine = make_engine(tmp_path, rearm_hours=1, snooze_hours=6, alert_expire_hours=24)
    feed(engine, [(1, HIGH)])
    engine.acknowledge(ai_alerts(engine)[0]["id"], "Dr B", reason="not_sepsis", hour=1)
    assert ai_alerts(engine)[0]["snooze_until_iculos"] == 7
    feed(engine, [(2, LOW), (3, HIGH), (4, LOW), (5, HIGH)])          # inside the snooze: none
    assert len(ai_alerts(engine)) == 1
    feed(engine, [(6, LOW), (7, HIGH)])
    assert len(ai_alerts(engine)) == 2
    engine.close()


def test_acknowledgement_reason_is_required_to_be_known_and_treating_sets_time_zero(tmp_path):
    engine = make_engine(tmp_path)
    feed(engine, [(1, HIGH), (2, HIGH)])
    alert_id = ai_alerts(engine)[0]["id"]
    with pytest.raises(EngineError, match="Unknown acknowledgement reason"):
        engine.acknowledge(alert_id, "nurse A", reason="whatever")
    engine.acknowledge(alert_id, "nurse A", reason="treating", hour=2)
    row = ai_alerts(engine)[0]
    assert row["ack_reason"] == "treating" and row["ack_iculos"] == 2
    assert engine.care_at("p1", "admission", 2).time_zero == 2
    with pytest.raises(EngineError, match="no longer active"):
        engine.acknowledge(alert_id, "nurse A")
    engine.close()


def test_suspected_infection_tick_sets_time_zero_once(tmp_path):
    engine = make_engine(tmp_path)
    feed(engine, [(1, LOW), (2, LOW), (3, LOW)])
    engine.record_bedside("p1", "admission", 2, BedsideAssessment(suspected_infection=True), "Dr B")
    engine.record_bedside("p1", "admission", 3, BedsideAssessment(suspected_infection=True), "Dr B")
    events = engine.care_at("p1", "admission", 3).events
    assert [(e.kind, e.hour) for e in events] == [("time_zero", 2)]
    with pytest.raises(EngineError, match="already set"):
        engine.record_care("p1", "admission", CareEvent("time_zero", 3), "Dr B")
    engine.close()


def test_care_events_are_audited_and_never_future_dated(tmp_path):
    engine = make_engine(tmp_path)
    feed(engine, [(1, LOW), (2, LOW)])
    engine.record_care("p1", "admission", CareEvent("fluid", 2, 500.0), "nurse A")
    with pytest.raises(EngineError, match="after the latest"):
        engine.record_care("p1", "admission", CareEvent("antibiotic", 3), "nurse A")
    with pytest.raises(EngineError, match="name"):
        engine.record_care("p1", "admission", CareEvent("antibiotic", 2), " ")
    assert engine.care_at("p1", "admission", 2).fluid_ml() == 500
    assert engine.care_at("p1", "admission", 1).fluid_ml() == 0             # nothing after the asked hour
    assert db.verify_audit(engine.con)["ok"]
    engine.close()


def test_critical_hold_uses_only_hours_that_met_critical_themselves(tmp_path):
    engine = make_engine(tmp_path, critical_hold_hours=2)
    shock = dict(MAP=55.0, SBP=84.0, DBP=40.0, Temp=38.8, Resp=26.0)
    calm = dict(MAP=80.0, SBP=120.0, DBP=60.0, Temp=38.8, Resp=26.0)
    engine.process_hour("p1", hour_row(1, HR=110.0, **shock))
    for hour in (2, 3, 4):
        engine.process_hour("p1", hour_row(hour, HR=110.0, **calm))
    tiers = dict(engine.con.execute("SELECT iculos, tier FROM clinical_assessments").fetchall())
    # hours 2-3 are held from hour 1; hour 4 looks back to 2-3, which were only held: the hold ends
    assert tiers == {1: "CRITICAL", 2: "CRITICAL", 3: "CRITICAL", 4: "WATCH"}
    engine.close()


def test_simulator_acknowledges_a_bed_in_one_step_and_silent_mode_hides_ai(tmp_path):
    adapter = MemoryAdapter({("A", "p1"): make_frame(6, HR=[150.0] * 6, Temp=[38.6] * 6, Resp=[26.0] * 6)})
    policy = AlertPolicy()
    engine = SepsisEngine(tmp_path / "w.db", StubPredictor(), policy=policy)
    sim = ReplaySimulator(engine, adapter, [dict(patient_id="p1", site="A", bed="01", ward="ICU-1",
                                                 source_sha256=adapter.source_fingerprint(next(iter(adapter.frames))))])
    sim.advance()
    bed = sim.snapshot()["beds"][0]
    assert bed["alert_status"] == "active" and bed["sirs_alert"]["state"] == "active"
    assert sim.acknowledge_bed("p1", admission_id=bed["admission_id"], actor="nurse A", reason="assessed") == 2
    sim.close()

    silent_engine = SepsisEngine(tmp_path / "s.db", StubPredictor(), policy=ward_policy(policy, silent=True))
    silent = ReplaySimulator(silent_engine, adapter, [dict(patient_id="p1", site="A", bed="01", ward="ICU-1",
                                                           source_sha256=adapter.source_fingerprint(next(iter(adapter.frames))))],
                             silent=True)
    silent.advance()
    snap = silent.snapshot()
    bed = snap["beds"][0]
    assert snap["silent"] and bed["silent"] and bed["alert_status"] == "active"      # stored for the study
    assert silent.acknowledge_bed("p1", admission_id=bed["admission_id"], actor="nurse A", reason="assessed") == 1
    assert silent.snapshot()["beds"][0]["alert_status"] == "active"                     # AI alert untouched
    silent.close()
    with pytest.raises(ValueError, match="silent-mode"):
        ReplaySimulator(SepsisEngine(tmp_path / "s.db", StubPredictor(), policy=policy), adapter)


# ---------------------------------------------------------------- schema migration
V2_ALERTS = """CREATE TABLE alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT NOT NULL, admission_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('AI','SIRS')), model_id TEXT, raised_at TEXT NOT NULL,
    raised_iculos INTEGER NOT NULL, score REAL, detail_json TEXT NOT NULL DEFAULT '{}',
    state TEXT NOT NULL DEFAULT 'active' CHECK (state IN ('active','acknowledged')),
    ack_by TEXT, ack_at TEXT, ack_note TEXT, UNIQUE (patient_id, admission_id, kind),
    FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id))"""


def make_v2_file(path):
    """A schema-2 database with one acknowledged and one active alert, built as V2 left it."""
    engine = SepsisEngine(path, StubPredictor())
    engine.admit_patient("p1", "A", bed="01")
    engine.process_hour("p1", hour_row(1, HR=HIGH, Temp=38.6, Resp=26.0))
    engine.acknowledge(engine.alert("p1", "admission", AI)["id"], "nurse A")
    engine.close()
    con = sqlite3.connect(path)
    rows = con.execute("SELECT id,patient_id,admission_id,kind,model_id,raised_at,raised_iculos,score,detail_json,"
                       "state,ack_by,ack_at,ack_note FROM alerts").fetchall()
    con.executescript("DROP TABLE alerts; DROP TABLE care_events; DROP INDEX IF EXISTS ix_alerts;" + V2_ALERTS + ";")
    con.executemany("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute("UPDATE schema_version SET version=2")
    con.commit()
    con.close()
    return len(rows)


def test_schema_2_file_is_migrated_in_place_keeping_every_alert(tmp_path):
    path = tmp_path / "v2.db"
    kept = make_v2_file(path)
    con = db.connect(path)
    assert con.execute("SELECT version FROM schema_version").fetchone()[0] == 3
    rows = [dict(r) for r in con.execute("SELECT kind,state,ack_reason FROM alerts ORDER BY id")]
    assert len(rows) == kept == 2
    assert {r["kind"]: (r["state"], r["ack_reason"]) for r in rows} == {AI: ("acknowledged", "legacy"),
                                                                       SIRS: ("active", None)}
    last = con.execute("SELECT action, detail_json FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
    assert last["action"] == "schema_migrate" and db.verify_audit(con)["ok"]
    con.execute("INSERT INTO care_events (patient_id,admission_id,hour_idx,recorded_at,actor,kind) "
                "VALUES ('p1','admission',1,'t','x','culture')")
    con.close()
    db.connect(path).close()                                                 # second open: no second migration


def test_a_wrong_care_entry_is_voided_with_a_reason_and_time_zero_can_be_reset(tmp_path):
    """Hazard H15: time zero set by a mistaken tick could not be corrected."""
    engine = make_engine(tmp_path)
    feed(engine, [(1, LOW), (2, LOW), (3, LOW)])
    engine.record_care("p1", "admission", CareEvent("time_zero", 1), "nurse A")
    engine.record_care("p1", "admission", CareEvent("fluid", 2, 500.0), "nurse A")
    wrong = engine.care_at("p1", "admission", 3).first("time_zero")
    with pytest.raises(EngineError, match="reason"):
        engine.void_care("p1", "admission", wrong.id, "Dr B", " ")
    engine.void_care("p1", "admission", wrong.id, "Dr B", "ติ๊กผิดเตียง")
    with pytest.raises(EngineError, match="already voided"):
        engine.void_care("p1", "admission", wrong.id, "Dr B", "again")
    assert engine.care_at("p1", "admission", 3).time_zero is None
    engine.record_care("p1", "admission", CareEvent("time_zero", 3), "Dr B")
    assert engine.care_at("p1", "admission", 3).time_zero == 3
    log = engine.care_log("p1", "admission")
    assert [(r["kind"], r["voided_by"]) for r in log] == [("time_zero", "Dr B"), ("fluid", None), ("time_zero", None)]
    assert engine.con.execute("SELECT COUNT(*) FROM care_events").fetchone()[0] == 3          # nothing deleted
    assert db.verify_audit(engine.con)["ok"]
    engine.close()


def test_silent_study_export_lists_admissions_alerts_and_care(tmp_path, project_root):
    import csv
    import importlib.util
    adapter = MemoryAdapter({("A", "p1"): make_frame(6, HR=[150.0] * 6, Temp=[38.6] * 6, Resp=[26.0] * 6),
                             ("A", "p2"): make_frame(4)})
    engine = SepsisEngine(tmp_path / "s.db", StubPredictor(), policy=ward_policy(AlertPolicy(), silent=True))
    specs = [dict(patient_id=pid, site="A", bed=bed, ward="ICU-1", source_sha256=adapter.source_fingerprint(ref))
             for (pid, bed), ref in zip((("p1", "01"), ("p2", "02")), adapter.frames)]
    sim = ReplaySimulator(engine, adapter, specs, silent=True)
    for _ in range(4):
        sim.advance()
    admission = sim.snapshot()["beds"][0]["admission_id"]
    sim.record_care("p1", "fluid", admission_id=admission, actor="nurse A", value=750.0)
    sim.close()
    spec = importlib.util.spec_from_file_location("export_silent_study", project_root / "scripts" / "export_silent_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.export(tmp_path / "s.db", tmp_path / "out")
    assert result["admissions"] == 2
    rows = list(csv.DictReader(open(tmp_path / "out" / "admissions.csv", encoding="utf-8-sig")))
    p1 = next(r for r in rows if r["patient_id"] == "p1")
    assert p1["silent"] == "1" and p1["first_ai_alert_hour"] == "1" and p1["fluid_ml_total"] == "750.0"
    alerts = list(csv.DictReader(open(tmp_path / "out" / "alerts.csv", encoding="utf-8-sig")))
    assert any(a["kind"] == "AI" and a["silent"] == "1" for a in alerts)
    assert "chart review" in (tmp_path / "out" / "README.txt").read_text(encoding="utf-8")
