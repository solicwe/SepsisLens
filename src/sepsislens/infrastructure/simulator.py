"""Hourly replay of recorded admissions through the live engine (the "stream simulator").

It stands in for a bedside-monitor / HIS feed: every tick reveals the next ICU hour of
each occupied bed, exactly as a Wi-Fi gateway or HL7 interface would deliver it. The
patients come from any `DatasetAdapter`, so the same replay works for PhysioNet files,
a Thai hospital export or MIMIC-IV.

Rules that make the replay honest:
  * only revealed patient-hours are processed; nothing is precomputed from the future
  * one tick is one transaction over all beds and the clock: a failure rolls back all
  * a bed whose record has ended keeps its last values and is marked `stream_ended`
  * discharge, new admission and reset never delete evidence or rewrite the audit chain
  * each replayed source is pinned by SHA-256 and refused if its content changed
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

from sepsislens.adapters.datasets.base_adapter import DatasetAdapter, PatientRef
from sepsislens.domain.bedside import BedsideAssessment
from sepsislens.domain.care import CareEvent

from . import database as db
from .engine import AI, SIRS, EngineError, SepsisEngine, validate_hour

CONFIG_KEY = "sim_config_v2"
STATE_KEY = "sim_state_v2"
HOUR = "ICULOS"


def patient_spec(adapter: DatasetAdapter, site: str, patient_id: str, bed, ward: str = "ICU-1") -> dict:
    ref = PatientRef(str(patient_id), str(site))
    if not adapter.has_patient(ref):
        raise FileNotFoundError(f"No patient {patient_id} at site {site}")
    return dict(patient_id=ref.patient_id, site=ref.site, bed=str(bed), ward=ward,
                source_sha256=adapter.source_fingerprint(ref))


def demo_patient_specs(adapter: DatasetAdapter, bed_count: int, ward: str = "ICU-1",
                       roster: Sequence[dict] = ()) -> list[dict]:
    """Patients for a new demo ward, bed 01 upward.

    `roster` (configs/app.yaml `simulation.demo_roster`) is used in its listed order, so the
    presenter always meets the same patients in the same beds. Entries the dataset does not
    have are skipped. If the roster is shorter than the ward, the remaining beds are filled
    with the first patients of each site.
    """
    if bed_count < 1:
        raise ValueError("A ward needs at least one bed")
    picked: list[PatientRef] = []
    for item in roster:
        ref = PatientRef(str(item["patient_id"]), str(item["site"]))
        if len(picked) < bed_count and ref not in picked and adapter.has_patient(ref):
            picked.append(ref)
    if len(picked) == bed_count:
        return [patient_spec(adapter, ref.site, ref.patient_id, f"{i:02d}", ward) for i, ref in enumerate(picked, 1)]
    sites = adapter.sites()
    pools = {site: adapter.list_patients(site, limit=bed_count) for site in sites}
    chosen: list[PatientRef] = []
    share = max(1, bed_count // len(sites))
    for site in sites:
        chosen += pools[site][:share]
    for site in sites:
        for ref in pools[site][share:]:
            if len(chosen) < bed_count:
                chosen.append(ref)
    chosen = (picked + [ref for ref in chosen if ref not in picked])[:bed_count]
    if not chosen:
        raise ValueError("ไม่พบผู้ป่วยสำหรับจำลองในชุดข้อมูลนี้")
    return [patient_spec(adapter, ref.site, ref.patient_id, f"{i:02d}", ward) for i, ref in enumerate(chosen, 1)]


def ensure_stay_tables(con) -> None:
    """Bed occupancy of a ward session (shared by the replay simulator and the live ward)."""
    con.execute("""CREATE TABLE IF NOT EXISTS simulator_stays (
        session_id TEXT NOT NULL, patient_id TEXT NOT NULL, admission_id TEXT NOT NULL,
        ward TEXT NOT NULL, bed TEXT NOT NULL, admitted_clock INTEGER NOT NULL,
        clock_offset INTEGER NOT NULL DEFAULT 0, discharged_clock INTEGER,
        PRIMARY KEY (patient_id, admission_id),
        FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id))""")
    con.execute("""CREATE UNIQUE INDEX IF NOT EXISTS simulator_occupied_bed
        ON simulator_stays(session_id, ward, bed) WHERE discharged_clock IS NULL""")
    con.execute("""CREATE UNIQUE INDEX IF NOT EXISTS simulator_active_patient
        ON simulator_stays(session_id, patient_id) WHERE discharged_clock IS NULL""")


class ReplaySimulator:
    def __init__(self, engine: SepsisEngine, adapter: DatasetAdapter, specs: Optional[Sequence[dict]] = None, *,
                 initial_specs_factory: Optional[Callable[[], Sequence[dict]]] = None, new_session: bool = False,
                 silent: bool = False):
        """Open the saved session of this database, or create one.

        `new_session=True` starts a fresh ward (new session id, hour 0) with `specs` even when the
        database already holds a session, possibly scored by another model. Earlier admissions,
        scores and audit entries stay in the database untouched.
        """
        self.engine, self.adapter, self.con = engine, adapter, engine.con
        self.sources: dict[str, pd.DataFrame] = {}
        with db.transaction(self.con):
            ensure_stay_tables(self.con)
            saved = None if new_session else db.get_setting(self.con, CONFIG_KEY)
            if saved is None:
                if specs is None and initial_specs_factory is not None:
                    specs = initial_specs_factory()
                if not specs:
                    raise ValueError("A new simulator session requires patient specifications")
                specs = [dict(s) for s in specs]
                self._validate_specs(specs)
                self.config = dict(session_id=uuid.uuid4().hex, patients=specs, model_id=engine.model_id,
                                   model_fingerprint=engine.fingerprint, dataset=adapter.name, silent=bool(silent))
                self._load_sources()
                self._create_session()
            else:
                if (saved["model_id"], saved["model_fingerprint"]) != (engine.model_id, engine.fingerprint):
                    raise ValueError("This session was created with a different model; start a new session")
                if saved.get("dataset") != adapter.name:
                    raise ValueError("This session was created from a different dataset; start a new session")
                if specs is not None and [dict(s) for s in specs] != saved["patients"]:
                    raise ValueError("Existing session has different patients; use a separate database")
                if bool(saved.get("silent", False)) != (not engine.policy.ai_in_tier):
                    raise ValueError("This ward's silent-mode setting differs from the engine policy")
                self.config = saved
                self._load_sources()

    # ------------------------------------------------------------------ session
    @staticmethod
    def _validate_specs(specs) -> None:
        ids = [s["patient_id"] for s in specs]
        beds = [(s["ward"], s["bed"]) for s in specs]
        if len(set(ids)) != len(ids) or len(set(beds)) != len(beds):
            raise ValueError("Patient IDs and ward/bed assignments must be unique")

    def _load_source(self, spec: dict) -> pd.DataFrame:
        ref = PatientRef(spec["patient_id"], spec["site"])
        if self.adapter.source_fingerprint(ref) != spec["source_sha256"]:
            raise ValueError(f"Replay source changed for patient {spec['patient_id']}")
        frame = self.adapter.load_patient(ref)
        if "SepsisLabel" in frame.columns:
            raise ValueError("Adapter returned an outcome label; labels must not enter the replay")
        return frame

    def _load_sources(self) -> None:
        self.sources = {s["patient_id"]: self._load_source(s) for s in self.config["patients"]}

    def _admission(self, spec: dict) -> str:
        return spec.get("admission_id", self.config["session_id"])

    def _create_session(self) -> None:
        with db.transaction(self.con):
            for s in self.config["patients"]:
                self.engine.admit_patient(s["patient_id"], s["site"], s["ward"], s["bed"], self._admission(s))
                self.con.execute(
                    """INSERT OR IGNORE INTO simulator_stays
                       (session_id,patient_id,admission_id,ward,bed,admitted_clock,clock_offset) VALUES (?,?,?,?,?,?,?)""",
                    (self.config["session_id"], s["patient_id"], self._admission(s), s["ward"], s["bed"],
                     s.get("admitted_clock", 0), s.get("clock_offset", 0)))
            db.set_setting(self.con, CONFIG_KEY, self.config, actor="simulator")
            db.set_setting(self.con, STATE_KEY, dict(status="ready", current_hour=0), actor="simulator")

    def _refresh(self) -> None:
        saved = db.get_setting(self.con, CONFIG_KEY)
        changed = saved["patients"] != self.config["patients"]
        self.config = saved
        if changed:
            self._load_sources()

    @property
    def state(self) -> dict:
        return db.get_setting(self.con, STATE_KEY)

    def _set_state(self, state: dict) -> None:
        with db.transaction(self.con):
            db.set_setting(self.con, STATE_KEY, state, actor="simulator")

    def _transition(self, allowed, target: str) -> None:
        with db.transaction(self.con):
            state = self.state
            if state["status"] not in allowed:
                raise ValueError(f"Cannot go from {state['status']} to {target}")
            self._set_state(dict(state, status=target))

    def start(self) -> None:
        self._transition(("ready", "paused"), "running")

    def pause(self) -> None:
        self._transition(("running",), "paused")

    def resume(self) -> None:
        self._transition(("paused",), "running")

    def reset(self) -> None:
        """New session with the same patients; earlier admissions and audit entries stay."""
        previous = self.config
        try:
            with db.transaction(self.con):
                saved = db.get_setting(self.con, CONFIG_KEY)
                slots = saved.get("bed_slots") or [dict(r) for r in self.con.execute(
                    "SELECT DISTINCT ward,bed FROM simulator_stays WHERE session_id=?", (saved["session_id"],))]
                self.config = dict(saved, session_id=uuid.uuid4().hex, bed_slots=slots, patients=[
                    {k: v for k, v in s.items() if k not in ("admission_id", "admitted_clock", "clock_offset")}
                    for s in saved["patients"]])
                self._load_sources()
                self._create_session()
        except BaseException:
            self.config = previous
            raise

    # ------------------------------------------------------------------ the clock
    def step(self) -> list[dict]:
        """Reveal the next ICU hour for every occupied bed, atomically."""
        with db.transaction(self.con):
            self._refresh()
            state = self.state
            if state["status"] != "running":
                raise ValueError("Simulation is not running")
            future = [int(h) + s.get("clock_offset", 0) for s in self.config["patients"]
                      for h in self.sources[s["patient_id"]][HOUR] if int(h) + s.get("clock_offset", 0) > state["current_hour"]]
            if not future:
                self._set_state(dict(state, status="completed"))
                return []
            clock = min(future)
            results = []
            for spec in self.config["patients"]:
                source = self.sources[spec["patient_id"]]
                patient_hour = clock - spec.get("clock_offset", 0)
                observation = source[source[HOUR] == patient_hour]
                if observation.empty:
                    continue                                   # gap or ended record: nothing is invented
                results.append(self.engine.process_hour(spec["patient_id"], observation, self._admission(spec)))
            remaining = any(((self.sources[s["patient_id"]][HOUR] + s.get("clock_offset", 0)) > clock).any()
                            for s in self.config["patients"])
            self._set_state(dict(current_hour=clock, status="running" if remaining else "completed"))
            return results

    def advance(self) -> list[dict]:
        """Reveal one hour now, from any state except completed.

        A paused or not-yet-started ward stays paused afterwards, so the presenter can walk
        through hours one at a time; a running ward keeps running.
        """
        with db.transaction(self.con):
            status = self.state["status"]
            if status == "completed":
                raise ValueError("ข้อมูลของทุกเตียงสิ้นสุดแล้ว")
            if status != "running":
                self._set_state(dict(self.state, status="running"))
            results = self.step()
            if status != "running" and self.state["status"] == "running":
                self._set_state(dict(self.state, status="paused"))
            return results

    # ------------------------------------------------------------------ beds
    def _vacant_beds(self) -> list[dict]:
        vacant = [dict(r) for r in self.con.execute(
            """SELECT DISTINCT ward,bed FROM simulator_stays WHERE session_id=? AND NOT EXISTS (
                   SELECT 1 FROM simulator_stays active WHERE active.session_id=simulator_stays.session_id
                   AND active.ward=simulator_stays.ward AND active.bed=simulator_stays.bed
                   AND active.discharged_clock IS NULL) ORDER BY ward,bed""", (self.config["session_id"],))]
        occupied = {(s["ward"], s["bed"]) for s in self.config["patients"]}
        for slot in self.config.get("bed_slots", []):
            if (slot["ward"], slot["bed"]) not in occupied and slot not in vacant:
                vacant.append(slot)
        return vacant

    def discharge(self, patient_id: str, *, admission_id: str, session_id: str, actor: str = "monitor") -> None:
        """Close exactly the displayed stay. Nothing is deleted and the clock does not move."""
        with db.transaction(self.con):
            self._refresh()
            if self.config["session_id"] != session_id:
                raise ValueError("Session changed; reload before discharge")
            spec = next((s for s in self.config["patients"]
                         if s["patient_id"] == patient_id and self._admission(s) == admission_id), None)
            if spec is None:
                raise ValueError("Admission is no longer occupying this bed")
            self.con.execute(
                "UPDATE simulator_stays SET discharged_clock=? WHERE patient_id=? AND admission_id=? AND discharged_clock IS NULL",
                (self.state["current_hour"], patient_id, admission_id))
            db.audit(self.con, actor, "discharge", patient_id,
                     {"admission_id": admission_id, "session_id": session_id, "bed": spec["bed"],
                      "clock": self.state["current_hour"]})
            db.set_setting(self.con, CONFIG_KEY, dict(self.config, patients=[
                s for s in self.config["patients"] if s is not spec]), actor=actor)
        self._refresh()

    def admit_to_bed(self, site: str, patient_id: str, bed, *, session_id: str, ward: str = "ICU-1",
                     actor: str = "monitor") -> str:
        """New admission in a vacant bed; its first source hour arrives on the next tick."""
        with db.transaction(self.con):
            self._refresh()
            if self.config["session_id"] != session_id:
                raise ValueError("Session changed; reload before admission")
            if not any(s["bed"] == str(bed) and s["ward"] == ward for s in self._vacant_beds()):
                raise ValueError("Bed is occupied or does not belong to this session")
            if any(s["patient_id"] == patient_id for s in self.config["patients"]):
                raise ValueError("Patient already occupies a bed")
            spec = patient_spec(self.adapter, site, patient_id, bed, ward)
            source = self._load_source(spec)
            clock, admission = self.state["current_hour"], uuid.uuid4().hex
            spec.update(admission_id=admission, admitted_clock=clock, clock_offset=clock + 1 - int(source[HOUR].iloc[0]))
            self.engine.admit_patient(patient_id, site, ward, str(bed), admission)
            self.con.execute(
                """INSERT INTO simulator_stays (session_id,patient_id,admission_id,ward,bed,admitted_clock,clock_offset)
                   VALUES (?,?,?,?,?,?,?)""", (session_id, patient_id, admission, ward, str(bed), clock, spec["clock_offset"]))
            db.set_setting(self.con, CONFIG_KEY, dict(self.config, patients=self.config["patients"] + [spec]), actor=actor)
            db.audit(self.con, actor, "readmit", patient_id,
                     {"admission_id": admission, "session_id": session_id, "bed": str(bed), "clock": clock})
            if self.state["status"] == "completed":
                self._set_state(dict(status="paused", current_hour=clock))
        self._refresh()
        return admission

    # ------------------------------------------------------------------ read model
    def snapshot(self) -> dict:
        """Everything the ward view needs, from one consistent read. Revealed data only."""
        with db.transaction(self.con):
            self._refresh()
            state = self.state
            clock, model_id = state["current_hour"], self.engine.model_id
            beds = []
            for spec in self.config["patients"]:
                pid, admission = spec["patient_id"], self._admission(spec)
                cutoff = clock - spec.get("clock_offset", 0)
                scores = [dict(r) for r in self.con.execute(
                    """SELECT iculos,score_raw,p_calibrated FROM scores WHERE patient_id=? AND admission_id=?
                       AND model_id=? AND iculos<=? ORDER BY iculos""", (pid, admission, model_id, cutoff))]
                trend = [dict(r) for r in self.con.execute(
                    """SELECT iculos,sirs_lower,sirs_upper,sirs_decision,qsofa_lower,qsofa_upper,sofa_known,tier
                       FROM clinical_assessments WHERE patient_id=? AND admission_id=? AND iculos<=? ORDER BY iculos""",
                    (pid, admission, cutoff))]
                ai_alerts = self.engine.alerts(pid, admission, AI, upto=cutoff)
                ai_alert = ai_alerts[-1] if ai_alerts else None
                sirs_alert = self.engine.alert(pid, admission, SIRS, upto=cutoff)
                care = self.engine.care_at(pid, admission, cutoff)
                source_hours = self.sources[pid][HOUR]
                last_source_hour = int(source_hours.iloc[-1]) if len(source_hours) else 0
                latest = scores[-1] if scores else None
                beds.append(dict(
                    patient_id=pid, site=spec["site"], ward=spec["ward"], bed=spec["bed"], admission_id=admission,
                    revealed_icu_hour=cutoff,
                    current_icu_hour=None if latest is None else int(latest["iculos"]),
                    last_source_hour=last_source_hour, stream_ended=cutoff >= last_source_hour,
                    latest_score=None if latest is None else float(latest["score_raw"]),
                    latest_probability=None if latest is None or latest["p_calibrated"] is None else float(latest["p_calibrated"]),
                    threshold=self.engine.threshold, calibration_status=self.engine.predictor.calibration_status,
                    alert_status=ai_alert["state"] if ai_alert else "no alert",
                    first_alert_hour=ai_alerts[0]["raised_iculos"] if ai_alerts else None,
                    alert_hour=ai_alert["raised_iculos"] if ai_alert else None,
                    alert_count=len(ai_alerts), alert_id=ai_alert["id"] if ai_alert else None,
                    alert_ack_reason=ai_alert["ack_reason"] if ai_alert else None,
                    alert_expired_hour=ai_alert["expired_iculos"] if ai_alert else None,
                    alert_snooze_until=ai_alert["snooze_until_iculos"] if ai_alert else None,
                    sirs_alert=None if sirs_alert is None else dict(id=sirs_alert["id"], state=sirs_alert["state"],
                                                                    raised_iculos=sirs_alert["raised_iculos"]),
                    time_zero=care.time_zero, silent=bool(self.config.get("silent", False)),
                    tier=str(trend[-1]["tier"]) if trend else "NORMAL",
                    trend=scores, assessment_trend=trend, source_hours=len(source_hours),
                    model_id=model_id, model_fingerprint=self.engine.fingerprint))
            return dict(state=state, session_id=self.config["session_id"], beds=beds,
                        vacant_beds=self._vacant_beds(), model_id=model_id, dataset=self.adapter.name,
                        silent=bool(self.config.get("silent", False)))

    def _bed(self, patient_id: str, admission_id: Optional[str] = None, snapshot: Optional[dict] = None) -> dict:
        snapshot = snapshot or self.snapshot()
        bed = next((b for b in snapshot["beds"] if b["patient_id"] == patient_id), None)
        if bed is None or (admission_id is not None and bed["admission_id"] != admission_id):
            raise ValueError("Admission changed; reload the current patient")
        return bed

    def record_bedside(self, patient_id: str, assessment: BedsideAssessment, *, admission_id: str, actor: str):
        """Bedside entry stamped with the latest revealed hour of that patient."""
        with db.transaction(self.con):
            bed = self._bed(patient_id, admission_id)
            if bed["current_icu_hour"] is None:
                raise ValueError("No revealed hour yet for this patient")
            return self.engine.record_bedside(patient_id, admission_id, bed["current_icu_hour"], assessment, actor)

    def acknowledge(self, alert_id: int, patient_id: str, *, admission_id: str, actor: str, note: Optional[str] = None,
                    reason: str = "assessed") -> None:
        with db.transaction(self.con):
            bed = self._bed(patient_id, admission_id)
            row = self.con.execute(
                "SELECT * FROM alerts WHERE id=? AND patient_id=? AND admission_id=? AND raised_iculos<=?",
                (alert_id, patient_id, admission_id, bed["revealed_icu_hour"])).fetchone()
            if row is None:
                raise ValueError("Alert does not belong to this revealed admission")
            if row["state"] == "active":
                self.engine.acknowledge(alert_id, actor, note, reason, bed["current_icu_hour"])

    def acknowledge_bed(self, patient_id: str, *, admission_id: str, actor: str, reason: str,
                        note: Optional[str] = None) -> int:
        """Acknowledge every active alert (AI and SIRS) of the displayed admission at once.

        In silent mode AI alerts are never shown, so only SIRS alerts are acknowledged."""
        kinds = (SIRS,) if self.config.get("silent") else (AI, SIRS)
        with db.transaction(self.con):
            bed = self._bed(patient_id, admission_id)
            rows = self.con.execute(
                f"""SELECT id FROM alerts WHERE patient_id=? AND admission_id=? AND raised_iculos<=? AND state='active'
                    AND kind IN ({",".join("?" for _ in kinds)})""",
                (patient_id, admission_id, bed["revealed_icu_hour"], *kinds)).fetchall()
            for row in rows:
                self.engine.acknowledge(row["id"], actor, note, reason, bed["current_icu_hour"])
            return len(rows)

    def record_care(self, patient_id: str, kind: str, *, admission_id: str, actor: str, value: Optional[float] = None,
                    note: str = "") -> None:
        """A care event stamped with the latest revealed hour of that patient."""
        with db.transaction(self.con):
            bed = self._bed(patient_id, admission_id)
            if bed["current_icu_hour"] is None:
                raise ValueError("No revealed hour yet for this patient")
            self.engine.record_care(patient_id, admission_id, CareEvent(kind, bed["current_icu_hour"], value, actor, note),
                                    actor)

    def void_care(self, patient_id: str, event_id: int, *, admission_id: str, actor: str, reason: str) -> None:
        with db.transaction(self.con):
            self._bed(patient_id, admission_id)
            self.engine.void_care(patient_id, admission_id, event_id, actor, reason)

    def care_log(self, patient_id: str, *, admission_id: str) -> list[dict]:
        return self.engine.care_log(patient_id, admission_id)

    def patient_view(self, patient_id: str, *, admission_id: Optional[str] = None,
                     snapshot: Optional[dict] = None) -> dict:
        """Revealed history, bedside state and live assessment for one occupied bed.

        Pass the `snapshot` just taken to avoid reading the ward a second time.
        """
        with db.transaction(self.con):
            bed = self._bed(patient_id, admission_id, snapshot)
            hour = bed["current_icu_hour"]
            if hour is None:
                return dict(bed=bed, history=None, assessment=None, bedside=BedsideAssessment())
            history = self.engine.history(patient_id, bed["admission_id"], upto=hour)
            return dict(bed=bed, history=history,
                        assessment=self.engine.assess(patient_id, bed["admission_id"], hour, history),
                        bedside=self.engine.bedside_at(patient_id, bed["admission_id"], hour))

    def explain(self, patient_id: str, *, admission_id: Optional[str] = None, snapshot: Optional[dict] = None) -> dict:
        bed = self._bed(patient_id, admission_id, snapshot)
        if bed["current_icu_hour"] is None:
            raise ValueError("No revealed score to explain")
        return self.engine.explain(patient_id, bed["admission_id"], bed["current_icu_hour"])

    def alert_history(self, patient_id: str, *, admission_id: Optional[str] = None,
                      snapshot: Optional[dict] = None) -> pd.DataFrame:
        bed = self._bed(patient_id, admission_id, snapshot)
        return pd.read_sql_query(
            """SELECT kind,raised_iculos,score,state,ack_reason,ack_iculos,ack_by,expired_iculos,snooze_until_iculos
               FROM alerts WHERE patient_id=? AND admission_id=? AND raised_iculos<=? ORDER BY raised_iculos,id""",
            self.con, params=[patient_id, bed["admission_id"], bed["revealed_icu_hour"]])

    def admission_history(self, patient_id: str) -> pd.DataFrame:
        return pd.read_sql_query(
            """SELECT patient_id,admission_id,session_id,ward,bed,admitted_clock,discharged_clock
               FROM simulator_stays WHERE patient_id=? ORDER BY rowid""", self.con, params=[patient_id])

    def close(self) -> None:
        self.engine.close()


def ward_policy(policy, silent: bool):
    """The alert policy of a ward: silent mode keeps the AI out of the tier."""
    from dataclasses import replace
    return replace(policy, ai_in_tier=not silent) if silent else policy


def saved_session(database: Path) -> Optional[dict]:
    """The session stored in a database file (model id, patients), or None. Read-only."""
    return session_info(database)[0]


def session_info(database: Path) -> tuple[Optional[dict], Optional[dict]]:
    """(session config, clock state) stored in a database file; (None, None) if there is none."""
    database = Path(database)
    if not database.is_file():
        return None, None
    con = db.connect(database)
    try:
        return db.get_setting(con, CONFIG_KEY), db.get_setting(con, STATE_KEY)
    finally:
        con.close()


def open_simulator(app_config, database: Optional[Path] = None, *, bed_count: Optional[int] = None,
                   predictor=None, adapter=None, new_session: bool = False, silent: bool = False) -> ReplaySimulator:
    """Composition root: wire config -> adapter + predictor -> engine -> simulator."""
    from sepsislens.adapters.datasets import build_adapter
    from sepsislens.ml.registry import load_active_predictor
    adapter = adapter or build_adapter(app_config.dataset, app_config.root)
    predictor = predictor or load_active_predictor(app_config)
    engine = SepsisEngine(database or app_config.default_database, predictor,
                          thresholds=app_config.thresholds, policy=ward_policy(app_config.alert_policy, silent))
    try:
        beds = bed_count or app_config.default_beds
        return ReplaySimulator(
            engine, adapter, new_session=new_session, silent=silent,
            initial_specs_factory=lambda: demo_patient_specs(adapter, beds, app_config.ward, app_config.demo_roster))
    except BaseException:
        engine.close()
        raise


__all__ = ["ReplaySimulator", "demo_patient_specs", "patient_spec", "open_simulator", "saved_session",
           "session_info", "ward_policy", "EngineError", "validate_hour"]
