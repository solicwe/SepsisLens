"""Config, SQLite transactions, audit hash chain, engine invariants and replay simulator."""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from sepsislens.adapters.datasets.base_adapter import PatientRef
from sepsislens.domain.assessment import assess_patient
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.variables import MODEL_FEATURES
from sepsislens.infrastructure import database as db
from sepsislens.infrastructure.config import ConfigError, load_app_config, load_dataset_adapter
from sepsislens.infrastructure.engine import (EngineError, SepsisEngine, readings_from_frame, validate_hour)
from sepsislens.infrastructure.simulator import ReplaySimulator, demo_patient_specs, open_simulator, patient_spec
from sepsislens.ml.predictor_interface import BaseSepsisPredictor, ExplanationError
from tests.conftest import MemoryAdapter, make_frame, needs_physionet


class StubPredictor(BaseSepsisPredictor):
    """Score = HR / 200. HR 666 makes the model crash (to test rollback)."""
    model_id, threshold, fingerprint = "stub", 0.6, "stubfingerprint00"
    feature_names = raw_feature_names = tuple(MODEL_FEATURES)

    def build_features(self, frame):
        return frame[list(MODEL_FEATURES)].ffill()

    def raw_scores(self, features):
        if (features["HR"] == 666).any():
            raise RuntimeError("model crashed")
        return np.clip(features["HR"].fillna(0).to_numpy() / 200.0, 0, 1)

    def explain_latest(self, history):
        raise ExplanationError("stub has no attribution")


@pytest.fixture
def engine(tmp_path):
    engine = SepsisEngine(tmp_path / "test.db", StubPredictor())
    engine.admit_patient("p1", "A", bed="01")
    yield engine
    engine.close()


def hour_row(hour, **values):
    return make_frame(1, **values).assign(ICULOS=float(hour))


def count(engine, table):
    return engine.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ---------------------------------------------------------------- config
def test_app_config_loads_and_wires_every_layer(app_config):
    assert app_config.thresholds.sirs_hr == 90 and app_config.alert_policy.critical_requires_screen
    assert app_config.dataset["adapter"] == "physionet2019" and app_config.false_alarm_budget == 0.5
    assert app_config.default_beds in app_config.bed_counts
    assert app_config.model["active_model"] in app_config.model["models"]
    assert load_dataset_adapter(app_config.dataset, app_config.root).name == "physionet2019"


def test_config_errors_are_explicit(tmp_path, project_root):
    with pytest.raises(ConfigError, match="not found"):
        load_app_config(project_root, tmp_path / "missing.yaml")
    (tmp_path / "app.yaml").write_text("dataset: d.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing required key"):
        load_app_config(project_root, tmp_path / "app.yaml")
    for name in ("d.yaml", "m.yaml", "p.yaml"):
        (tmp_path / name).write_text("{}\n", encoding="utf-8")
    (tmp_path / "t.yaml").write_text("thresholds: {sirs_heart: 95}\n", encoding="utf-8")
    (tmp_path / "app.yaml").write_text(
        "dataset: d.yaml\nmodel: m.yaml\nclinical_thresholds: t.yaml\nalert_policy: p.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown clinical threshold"):
        load_app_config(project_root, tmp_path / "app.yaml")


def test_hospital_can_override_a_threshold_in_yaml_only(tmp_path, project_root):
    for name in ("d.yaml", "m.yaml"):
        (tmp_path / name).write_text("{}\n", encoding="utf-8")
    (tmp_path / "t.yaml").write_text("thresholds: {sirs_hr: 100}\n", encoding="utf-8")
    (tmp_path / "p.yaml").write_text("tiers: {watch_on_qsofa: false}\n", encoding="utf-8")
    (tmp_path / "app.yaml").write_text(
        "dataset: d.yaml\nmodel: m.yaml\nclinical_thresholds: t.yaml\nalert_policy: p.yaml\n", encoding="utf-8")
    config = load_app_config(project_root, tmp_path / "app.yaml")
    assert config.thresholds.sirs_hr == 100 and config.thresholds.sirs_rr == 20
    assert config.alert_policy.watch_on_qsofa is False and config.alert_policy.watch_on_sirs is True


# ---------------------------------------------------------------- database
def test_transaction_rolls_back_everything_including_audit(tmp_path):
    con = db.connect(tmp_path / "a.db")
    with pytest.raises(RuntimeError):
        with db.transaction(con):
            db.set_setting(con, "k", 1)
            raise RuntimeError("boom")
    assert db.get_setting(con, "k") is None and db.verify_audit(con) == {"ok": True, "n": 0, "problems": []}


def test_nested_transaction_rolls_back_only_the_inner_unit(tmp_path):
    con = db.connect(tmp_path / "a.db")
    with db.transaction(con):
        db.set_setting(con, "outer", 1)
        with pytest.raises(ValueError):
            with db.transaction(con):
                db.set_setting(con, "inner", 2)
                raise ValueError("inner failure")
    assert db.get_setting(con, "outer") == 1 and db.get_setting(con, "inner") is None
    assert db.verify_audit(con)["n"] == 1


def test_audit_log_is_append_only_and_tampering_is_detected(tmp_path):
    con = db.connect(tmp_path / "a.db")
    for i in range(3):
        db.audit(con, "tester", "event", f"t{i}", {"i": i})
    assert db.verify_audit(con) == {"ok": True, "n": 3, "problems": []}
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        con.execute("UPDATE audit_log SET actor='mallory' WHERE seq=2")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        con.execute("DELETE FROM audit_log WHERE seq=1")
    # Someone who drops the trigger and edits a row is still caught by the hash chain.
    con.execute("DROP TRIGGER audit_no_update")
    con.execute("""UPDATE audit_log SET detail_json='{"i":99}' WHERE seq=2""")
    result = db.verify_audit(con)
    assert not result["ok"] and "seq 2" in result["problems"][0]


def test_schema_version_mismatch_and_missing_path_are_refused(tmp_path):
    with pytest.raises(db.DbError):
        db.connect(None)
    con = db.connect(tmp_path / "a.db")
    con.execute("UPDATE schema_version SET version=1")
    con.close()
    with pytest.raises(db.DbError, match="version 1"):
        db.connect(tmp_path / "a.db")
    with pytest.raises(ValueError):
        db.q("x; DROP TABLE patients")


# ---------------------------------------------------------------- engine
@pytest.mark.parametrize("bad", [0, -1, 1.5, "abc", "1e400", True, float("nan"), float("inf"), None, 2 ** 53])
def test_validate_hour_rejects_non_positive_integers(bad):
    with pytest.raises(EngineError):
        validate_hour(bad)


def test_validate_hour_accepts_whole_numbers():
    assert validate_hour(3) == 3 and validate_hour(3.0) == 3 and validate_hour("7") == 7 and validate_hour(np.float64(2)) == 2


def test_process_hour_stores_observation_score_assessment_and_audit(engine):
    result = engine.process_hour("p1", hour_row(1, HR=[100.0]))
    assert result["score"] == 0.5 and result["threshold_hit"] is False and result["new_alert"] is False
    assert (count(engine, "observations"), count(engine, "scores"), count(engine, "clinical_assessments")) == (1, 1, 1)
    stored = engine.history("p1")
    assert stored.HR[0] == 100.0 and np.isnan(stored.Lactate[0]) and stored.dtypes.eq(np.float64).all()
    assert db.verify_audit(engine.con)["ok"]
    actions = [r["action"] for r in engine.con.execute("SELECT action FROM audit_log ORDER BY seq")]
    assert actions == ["admit", "ingest", "score"]


def test_nan_is_stored_as_null_never_zero(engine):
    engine.process_hour("p1", hour_row(1))
    assert engine.con.execute("SELECT Lactate FROM observations").fetchone()[0] is None


def test_one_ai_alert_per_admission_on_first_crossing(engine):
    hits = [engine.process_hour("p1", hour_row(h, HR=[hr]))["new_alert"]
            for h, hr in enumerate([100.0, 130.0, 150.0, 90.0, 160.0], 1)]
    assert hits == [False, True, False, False, False]
    alert = engine.alert("p1", "admission")
    assert alert["raised_iculos"] == 2 and alert["state"] == "active" and alert["score"] == 0.65
    assert count(engine, "alerts") == 1          # later crossings never open a second alert


def test_sirs_alert_is_raised_once_when_sirs_is_met(engine):
    engine.process_hour("p1", hour_row(1, HR=[80.0]))
    assert engine.alert("p1", "admission", "SIRS") is None
    result = engine.process_hour("p1", hour_row(2, HR=[118.0], Temp=[38.8]))
    assert result["new_sirs_alert"] and result["tier"] == "WATCH"
    assert engine.process_hour("p1", hour_row(3, HR=[119.0], Temp=[38.9]))["new_sirs_alert"] is False


def test_failed_hour_leaves_no_partial_rows_and_an_intact_audit_chain(engine):
    engine.process_hour("p1", hour_row(1, HR=[100.0]))
    before = {t: count(engine, t) for t in ("observations", "scores", "clinical_assessments", "alerts", "audit_log")}
    with pytest.raises(RuntimeError, match="model crashed"):
        engine.process_hour("p1", hour_row(2, HR=[666.0]))
    assert {t: count(engine, t) for t in before} == before
    assert db.verify_audit(engine.con)["ok"]
    assert engine.process_hour("p1", hour_row(2, HR=[110.0]))["iculos"] == 2     # the hour can be retried


@pytest.mark.parametrize("observation,message", [
    (lambda: hour_row(1).assign(SepsisLabel=1.0), "labels must never"),
    (lambda: hour_row(1).drop(columns=["WBC"]), "Missing observation features"),
    (lambda: hour_row(1, HR=[np.inf]), "Infinite"),
    (lambda: hour_row(1).assign(ICULOS=1.5), "positive integer"),
    (lambda: pd.concat([hour_row(1), hour_row(2)]), "one-row"),
])
def test_engine_refuses_invalid_observations(engine, observation, message):
    with pytest.raises(EngineError, match=message):
        engine.process_hour("p1", observation())
    assert count(engine, "observations") == 0


def test_engine_refuses_duplicates_out_of_order_and_unknown_admissions(engine):
    engine.process_hour("p1", hour_row(3))
    for hour in (3, 2):
        with pytest.raises(EngineError, match="Duplicate or out-of-order"):
            engine.process_hour("p1", hour_row(hour))
    engine.process_hour("p1", hour_row(6))                      # a gap is allowed, nothing is invented
    assert engine.history("p1").ICULOS.tolist() == [3.0, 6.0]
    with pytest.raises(EngineError, match="does not exist"):
        engine.process_hour("ghost", hour_row(1))
    with pytest.raises(EngineError):
        engine.admit_patient("p1", "B", bed="01")              # same admission, different site


def test_engine_refuses_an_admission_scored_by_another_model(tmp_path):
    first = SepsisEngine(tmp_path / "m.db", StubPredictor())
    first.admit_patient("p1", "A")
    first.close()

    class Other(StubPredictor):
        model_id, fingerprint = "other", "otherfingerprint"
    second = SepsisEngine(tmp_path / "m.db", Other())
    with pytest.raises(EngineError, match="different model"):
        second.process_hour("p1", hour_row(1))
    second.close()


def test_bedside_entry_updates_assessment_tier_and_is_audited(engine):
    engine.process_hour("p1", hour_row(1, Resp=[24.0], SBP=[118.0]))
    assert engine.assess("p1", "admission", 1).tier.tier.name == "NORMAL"
    after = engine.record_bedside("p1", "admission", 1, BedsideAssessment(altered_mental_status=True, weight_kg=60), "พยาบาล ก")
    assert after.qsofa.decision == "MET" and after.tier.tier.name == "WATCH"
    stored = engine.con.execute("SELECT tier, qsofa_lower FROM clinical_assessments").fetchone()
    assert (stored["tier"], stored["qsofa_lower"]) == ("WATCH", 2)
    assert engine.bedside_at("p1", "admission", 1).weight_kg == 60
    entry = engine.con.execute("SELECT actor, detail_json FROM audit_log WHERE action='bedside'").fetchone()
    assert entry["actor"] == "พยาบาล ก" and json.loads(entry["detail_json"])["entry"] == {
        "altered_mental_status": True, "weight_kg": 60.0}
    assert engine.con.execute("SELECT score_raw FROM scores").fetchone()[0] == 0.4     # AI score untouched


def test_bedside_entry_validation(engine):
    engine.process_hour("p1", hour_row(1))
    with pytest.raises(EngineError, match="after the latest"):
        engine.record_bedside("p1", "admission", 5, BedsideAssessment(dyspnea=True), "nurse")
    with pytest.raises(EngineError, match="name of the person"):
        engine.record_bedside("p1", "admission", 1, BedsideAssessment(dyspnea=True), " ")
    engine.record_bedside("p1", "admission", 1, BedsideAssessment(dyspnea=True), "nurse")
    engine.record_bedside("p1", "admission", 1, BedsideAssessment(dyspnea=False), "nurse")
    assert engine.bedside_at("p1", "admission", 1).dyspnea is False              # latest snapshot wins
    assert count(engine, "bedside_assessments") == 2                              # history is kept


def test_acknowledge_changes_state_once_and_drops_the_pending_alert_tier(engine):
    engine.process_hour("p1", hour_row(1, HR=[150.0]))
    engine.process_hour("p1", hour_row(2, HR=[80.0]))
    assert engine.assess("p1", "admission", 2).tier.tier.name == "WARNING"       # alert still waiting
    alert = engine.alert("p1", "admission")
    engine.acknowledge(alert["id"], "แพทย์เวร", "รับทราบ")
    assert engine.alert("p1", "admission")["state"] == "acknowledged"
    assert engine.assess("p1", "admission", 2).tier.tier.name == "NORMAL"
    with pytest.raises(EngineError, match="already acknowledged"):
        engine.acknowledge(alert["id"], "แพทย์เวร")
    with pytest.raises(EngineError):
        engine.acknowledge(999, "แพทย์เวร")
    with pytest.raises(EngineError):
        engine.acknowledge(alert["id"], "")


def test_frame_readings_match_the_domain_row_implementation(engine):
    frame = make_frame(30, WBC=[15.0] + [np.nan] * 29, Lactate=[np.nan] * 20 + [3.1] + [np.nan] * 9,
                       HR=[80.0] * 24 + [np.nan] * 6).assign(GCS=[np.nan] * 28 + [13.0, np.nan])
    for hour in (1, 10, 26, 30):
        picture, last_seen = readings_from_frame(frame, hour)
        reference = assess_patient(frame.to_dict("records"), hour)
        assert picture == dict(reference.picture) and last_seen == dict(reference.last_seen)


def test_extended_variables_round_trip_through_the_database(engine):
    engine.process_hour("p1", hour_row(1).assign(GCS=13.0, PaO2=np.nan))
    engine.process_hour("p1", hour_row(2))
    history = engine.history("p1")
    assert history.GCS.tolist()[0] == 13.0 and np.isnan(history.GCS[1]) and "PaO2" not in history
    assert engine.assess("p1", "admission", 2).sofa.organs["cns"].score == 1


# ---------------------------------------------------------------- simulator
@pytest.fixture
def sim(tmp_path, memory_adapter):
    engine = SepsisEngine(tmp_path / "sim.db", StubPredictor())
    simulator = ReplaySimulator(engine, memory_adapter, [
        patient_spec(memory_adapter, "A", "p1", "01"), patient_spec(memory_adapter, "A", "p2", "02")])
    yield simulator
    simulator.close()


def test_simulator_state_machine(sim):
    assert sim.state == {"status": "ready", "current_hour": 0}
    with pytest.raises(ValueError, match="not running"):
        sim.step()
    with pytest.raises(ValueError):
        sim.pause()
    sim.start()
    sim.pause()
    sim.resume()
    assert len(sim.step()) == 2 and sim.state == {"status": "running", "current_hour": 1}


def test_snapshot_never_contains_future_hours(sim):
    sim.start()
    for expected in (1, 2):
        sim.step()
        snapshot = sim.snapshot()
        for bed in snapshot["beds"]:
            assert bed["revealed_icu_hour"] == expected
            assert all(point["iculos"] <= expected for point in bed["trend"] + bed["assessment_trend"])
    assert sim.engine.history("p1", sim.config["session_id"]).ICULOS.max() == 2


def test_end_of_stream_is_flagged_per_patient_while_the_ward_keeps_running(sim):
    sim.start()
    for _ in range(4):
        sim.step()
    beds = {b["patient_id"]: b for b in sim.snapshot()["beds"]}
    assert sim.state["status"] == "running"
    assert beds["p1"]["stream_ended"] is False and beds["p1"]["current_icu_hour"] == 4
    ended = beds["p2"]                                           # its record has only 3 hours
    assert ended["stream_ended"] is True and ended["last_source_hour"] == 3
    assert ended["current_icu_hour"] == 3 and ended["revealed_icu_hour"] == 4
    assert len(ended["trend"]) == 3                              # no score was invented for hour 4
    sim.step()
    sim.step()                                                   # p1's last hour (6)
    assert sim.state == {"status": "completed", "current_hour": 6}
    with pytest.raises(ValueError, match="not running"):
        sim.step()


def test_failed_tick_rolls_back_every_bed_and_the_clock(tmp_path):
    adapter = MemoryAdapter({("A", "ok"): make_frame(3), ("A", "bad"): make_frame(3, HR=[80.0, 666.0, 80.0])})
    simulator = ReplaySimulator(SepsisEngine(tmp_path / "s.db", StubPredictor()), adapter,
                                [patient_spec(adapter, "A", "ok", "01"), patient_spec(adapter, "A", "bad", "02")])
    simulator.start()
    simulator.step()
    with pytest.raises(RuntimeError):
        simulator.step()
    assert simulator.state["current_hour"] == 1
    assert count(simulator.engine, "observations") == 2 and db.verify_audit(simulator.con)["ok"]
    simulator.close()


def test_discharge_and_new_admission_keep_history(sim, memory_adapter):
    sim.start()
    sim.step()
    session = sim.config["session_id"]
    sim.discharge("p2", admission_id=session, session_id=session)
    snapshot = sim.snapshot()
    assert [b["patient_id"] for b in snapshot["beds"]] == ["p1"] and snapshot["vacant_beds"] == [{"ward": "ICU-1", "bed": "02"}]
    assert count(sim.engine, "observations") == 2                # the discharged patient's data is kept
    with pytest.raises(ValueError, match="occupied"):
        sim.admit_to_bed("B", "p3", "01", session_id=session)
    with pytest.raises(FileNotFoundError):
        sim.admit_to_bed("B", "nobody", "02", session_id=session)
    admission = sim.admit_to_bed("B", "p3", "02", session_id=session)
    sim.step()
    new_bed = next(b for b in sim.snapshot()["beds"] if b["patient_id"] == "p3")
    assert new_bed["admission_id"] == admission and new_bed["current_icu_hour"] == 1 and new_bed["site"] == "B"
    assert len(sim.admission_history("p2")) == 1 and db.verify_audit(sim.con)["ok"]


def test_reset_starts_a_new_session_and_preserves_old_evidence(sim):
    sim.start()
    sim.step()
    sim.step()
    old_session, audit_before = sim.config["session_id"], db.verify_audit(sim.con)["n"]
    sim.reset()
    assert sim.config["session_id"] != old_session and sim.state == {"status": "ready", "current_hour": 0}
    assert count(sim.engine, "observations") == 4 and db.verify_audit(sim.con)["n"] > audit_before
    assert all(b["current_icu_hour"] is None and not b["trend"] for b in sim.snapshot()["beds"])
    assert db.verify_audit(sim.con)["ok"]


def test_session_reopens_and_refuses_a_changed_source_model_or_patient_list(tmp_path, memory_adapter):
    path = tmp_path / "s.db"
    specs = [patient_spec(memory_adapter, "A", "p1", "01")]
    first = ReplaySimulator(SepsisEngine(path, StubPredictor()), memory_adapter, specs)
    first.start()
    first.step()
    first.close()
    again = ReplaySimulator(SepsisEngine(path, StubPredictor()), memory_adapter)
    assert again.state["current_hour"] == 1
    again.close()
    with pytest.raises(ValueError, match="different patients"):
        ReplaySimulator(SepsisEngine(path, StubPredictor()), memory_adapter,
                        [patient_spec(memory_adapter, "A", "p2", "01")])
    changed = MemoryAdapter({("A", "p1"): make_frame(6, HR=[99.0] * 6)})
    with pytest.raises(ValueError, match="source changed"):
        ReplaySimulator(SepsisEngine(path, StubPredictor()), changed)

    class Other(StubPredictor):
        model_id, fingerprint = "other", "otherfingerprint"
    with pytest.raises(ValueError, match="different model"):
        ReplaySimulator(SepsisEngine(path, Other()), memory_adapter)


def test_bedside_ack_and_patient_view_through_the_simulator(sim):
    session = sim.config["session_id"]
    assert sim.patient_view("p1")["assessment"] is None
    with pytest.raises(ValueError, match="No revealed hour"):
        sim.record_bedside("p1", BedsideAssessment(dyspnea=True), admission_id=session, actor="nurse")
    sim.start()
    sim.step()
    sim.record_bedside("p1", BedsideAssessment(dyspnea=True), admission_id=session, actor="nurse")
    view = sim.patient_view("p1", admission_id=session)
    assert view["bedside"].dyspnea is True and view["assessment"].tier.tier.name == "WATCH"
    assert next(b for b in sim.snapshot()["beds"] if b["patient_id"] == "p1")["tier"] == "WATCH"
    with pytest.raises(ValueError, match="Admission changed"):
        sim.patient_view("p1", admission_id="stale")
    with pytest.raises(ValueError, match="does not belong"):
        sim.acknowledge(12345, "p1", admission_id=session, actor="doctor")
    with pytest.raises(ExplanationError):
        sim.explain("p1")


def test_demo_specs_are_deterministic_and_balanced(memory_adapter):
    specs = demo_patient_specs(memory_adapter, 2)
    assert [(s["site"], s["patient_id"], s["bed"]) for s in specs] == [("A", "p1", "01"), ("B", "p3", "02")]
    assert specs == demo_patient_specs(memory_adapter, 2) and len(demo_patient_specs(memory_adapter, 20)) == 3


# ---------------------------------------------------------------- end to end with the real model and data
@needs_physionet
def test_replay_through_database_equals_direct_prediction(tmp_path, app_config, predictor, physionet):
    """Scores stored hour by hour equal the predictor run on the source file: no leakage, no rounding."""
    simulator = open_simulator(app_config, tmp_path / "e2e.db", bed_count=4, predictor=predictor, adapter=physionet)
    simulator.start()
    for _ in range(12):
        simulator.step()
    snapshot = simulator.snapshot()
    assert len(snapshot["beds"]) == 4 and {b["site"] for b in snapshot["beds"]} == {"A", "B"}
    for bed in snapshot["beds"]:
        source = physionet.load_patient(PatientRef(bed["patient_id"], bed["site"]))
        direct = predictor.predict_patient(source).set_index("ICULOS")["score"]
        stored = pd.DataFrame(bed["trend"]).set_index("iculos")["score_raw"]
        assert np.array_equal(stored.to_numpy(), direct.loc[stored.index].to_numpy())
        assert bed["calibration_status"] == predictor.calibration_status
    view = simulator.patient_view(snapshot["beds"][0]["patient_id"])
    assert view["assessment"].hour == view["bed"]["current_icu_hour"] and "SepsisLabel" not in view["history"]
    assert simulator.explain(snapshot["beds"][0]["patient_id"])["iculos"] == view["bed"]["current_icu_hour"]
    assert db.verify_audit(simulator.con)["ok"]
    simulator.close()


# ---------------------------------------------------------------- phase 3: demo controls and robustness
from contextlib import contextmanager  # noqa: E402


@contextmanager
def closing_sim(path, adapter):
    simulator = ReplaySimulator(SepsisEngine(path, StubPredictor()), adapter)
    try:
        yield simulator
    finally:
        simulator.close()


def test_advance_reveals_one_hour_from_ready_or_paused_and_leaves_the_clock_paused(sim):
    sim.advance()
    assert sim.state == {"status": "paused", "current_hour": 1}
    sim.advance()
    assert sim.state == {"status": "paused", "current_hour": 2}
    sim.resume()
    sim.advance()
    assert sim.state == {"status": "running", "current_hour": 3}          # a running ward keeps running
    for _ in range(3):
        sim.advance()
    assert sim.state["status"] == "completed"
    with pytest.raises(ValueError, match="สิ้นสุด"):
        sim.advance()


def test_new_session_starts_a_clean_ward_and_keeps_the_old_one(tmp_path, memory_adapter):
    path = tmp_path / "s.db"
    first = ReplaySimulator(SepsisEngine(path, StubPredictor()), memory_adapter,
                            [patient_spec(memory_adapter, "A", "p1", "01")])
    first.advance()
    first.advance()
    old_session = first.config["session_id"]
    first.close()

    class Other(StubPredictor):
        model_id, fingerprint = "other", "otherfingerprint"

    second = ReplaySimulator(SepsisEngine(path, Other()), memory_adapter, demo_patient_specs(memory_adapter, 3),
                             new_session=True)
    assert second.config["session_id"] != old_session and second.state == {"status": "ready", "current_hour": 0}
    assert [b["current_icu_hour"] for b in second.snapshot()["beds"]] == [None, None, None]
    second.advance()
    assert {b["patient_id"]: b["current_icu_hour"] for b in second.snapshot()["beds"]} == {"p1": 1, "p2": 1, "p3": 1}
    # the earlier admission of p1 (other model, other session) is untouched
    assert count(second.engine, "admissions") == 4 and count(second.engine, "scores") == 2 + 3
    assert db.verify_audit(second.con)["ok"]
    second.close()


def test_demo_roster_order_is_used_and_unknown_entries_are_skipped(memory_adapter):
    roster = [{"site": "B", "patient_id": "p3"}, {"site": "A", "patient_id": "nobody"},
              {"site": "A", "patient_id": "p1"}]
    specs = demo_patient_specs(memory_adapter, 2, roster=roster)
    assert [(s["bed"], s["patient_id"]) for s in specs] == [("01", "p3"), ("02", "p1")]
    filled = demo_patient_specs(memory_adapter, 3, roster=roster[:1])
    assert [s["patient_id"] for s in filled] == ["p3", "p1", "p2"]           # rest filled from the dataset
    with pytest.raises(ValueError):
        demo_patient_specs(memory_adapter, 0)


def test_session_info_reads_without_creating_a_session(tmp_path, memory_adapter):
    from sepsislens.infrastructure.simulator import session_info
    assert session_info(tmp_path / "missing.db") == (None, None)
    simulator = ReplaySimulator(SepsisEngine(tmp_path / "s.db", StubPredictor()), memory_adapter,
                                [patient_spec(memory_adapter, "A", "p1", "01")])
    simulator.advance()
    simulator.close()
    config, state = session_info(tmp_path / "s.db")
    assert config["model_id"] == "stub" and state == {"status": "paused", "current_hour": 1}


def test_two_screens_on_one_database_do_not_lock_or_corrupt(tmp_path, memory_adapter):
    """One screen advances the clock while two others read, record bedside entries and re-assess."""
    import threading
    path = tmp_path / "shared.db"
    setup = ReplaySimulator(SepsisEngine(path, StubPredictor()), memory_adapter, demo_patient_specs(memory_adapter, 3))
    setup.start()
    session = setup.config["session_id"]
    setup.close()
    errors = []

    def stepper():
        try:
            for _ in range(8):
                with closing_sim(path, memory_adapter) as simulator:
                    if simulator.state["status"] == "running":
                        simulator.step()
        except Exception as exc:                                       # pragma: no cover - reported below
            errors.append(repr(exc))

    def reader():
        try:
            for i in range(25):
                with closing_sim(path, memory_adapter) as simulator:
                    snapshot = simulator.snapshot()
                    bed = snapshot["beds"][0]
                    if bed["current_icu_hour"] is not None:
                        simulator.patient_view(bed["patient_id"], snapshot=snapshot)
                        simulator.record_bedside(bed["patient_id"], BedsideAssessment(dyspnea=bool(i % 2)),
                                                 admission_id=bed["admission_id"], actor="reader")
        except Exception as exc:                                       # pragma: no cover - reported below
            errors.append(repr(exc))

    threads = [threading.Thread(target=stepper), threading.Thread(target=reader), threading.Thread(target=reader)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert errors == []
    with closing_sim(path, memory_adapter) as simulator:
        assert simulator.config["session_id"] == session and db.verify_audit(simulator.con)["ok"]
        hours = simulator.state["current_hour"]
        expected = sum(min(hours, len(frame)) for frame in memory_adapter.frames.values())
        assert count(simulator.engine, "scores") == expected
