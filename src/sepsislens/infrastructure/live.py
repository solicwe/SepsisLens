"""Live ward: the monitor fed by the hospital, instead of the replay simulator.

The hospital's interface engine (Mirth, Rhapsody, an HIS export job ...) writes FHIR R4 bundles
and/or HL7 v2 messages into an inbox folder. Each `poll()`:

  1. reads the inbox through `ThaiHospitalAdapter` (format `auto`), mapping LOINC codes and
     converting units exactly as for a research dataset
  2. admits patients it has not seen (bed from PV1-3 / Encounter.location, else the next free bed)
  3. scores every ICU hour that has ENDED at least `close_after` ago and was not scored yet, per
     patient, in hour order (hour h covers [ICU admission + h-1, + h)). An unfinished hour is never
     scored, so nothing is forward-dated; a result that arrives for an hour already scored is not
     back-filled (it is counted as late)
  4. records antimicrobials, vasopressors, fluid volumes and blood cultures from the feed as care
     events (deduplicated by source id); a pre-admission event is stamped hour 1 with its real time

Everything after that (alerts, assessments, bedside entries, acknowledgements, audit chain) is the
same engine and the same screen as the replay. Clock: UTC. Source timestamps must carry an offset
or the dataset YAML must set `time.assume_offset` (for example "+07:00").
"""
from __future__ import annotations

import math
import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import pandas as pd

from sepsislens.adapters.datasets.base_adapter import PatientRef
from sepsislens.domain.care import CareEvent

from . import database as db
from .simulator import CONFIG_KEY, HOUR, STATE_KEY, ReplaySimulator, ensure_stay_tables


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class LiveWard(ReplaySimulator):
    """Same read model and actions as `ReplaySimulator`; hours come from the inbox and the wall clock."""

    def __init__(self, engine, adapter, *, now: Optional[datetime] = None, close_after_minutes: float = 60,
                 ward: str = "ICU-1", max_beds: int = 20, silent: bool = False, new_session: bool = False,
                 clock: Callable[[], datetime] = utc_now):
        self.engine, self.adapter, self.con = engine, adapter, engine.con
        self.now = now or clock()
        self.close_after = timedelta(minutes=float(close_after_minutes))
        self.ward_name, self.max_beds = ward, int(max_beds)
        self.sources: dict[str, pd.DataFrame] = {}
        with db.transaction(self.con):
            ensure_stay_tables(self.con)
            saved = None if new_session else db.get_setting(self.con, CONFIG_KEY)
            if saved is None or saved.get("mode") != "live":
                self.config = dict(session_id=uuid.uuid4().hex, patients=[], model_id=engine.model_id,
                                   model_fingerprint=engine.fingerprint, dataset=adapter.name, silent=bool(silent),
                                   mode="live", epoch=None, discharged=[])
                db.set_setting(self.con, CONFIG_KEY, self.config, actor="live")
                db.set_setting(self.con, STATE_KEY, dict(status="running", current_hour=0), actor="live")
            else:
                if (saved["model_id"], saved["model_fingerprint"]) != (engine.model_id, engine.fingerprint):
                    raise ValueError("This live ward was started with a different model; use a new live database")
                if bool(saved.get("silent", False)) != (not engine.policy.ai_in_tier):
                    raise ValueError("This live ward's silent-mode setting differs from the engine policy")
                self.config = saved
            self._load_sources()

    # ------------------------------------------------------------------ hours
    def complete_hours(self, admit: pd.Timestamp) -> int:
        """ICU hours of this admission that ended at least `close_after` ago."""
        elapsed = (pd.Timestamp(self.now) - pd.Timestamp(admit) - self.close_after) / pd.Timedelta(hours=1)
        return max(0, int(math.floor(elapsed)))

    def _load_source(self, spec: dict) -> pd.DataFrame:
        frame = self.adapter.load_patient(PatientRef(spec["patient_id"], spec["site"]))
        return frame[frame[HOUR] <= self.complete_hours(pd.Timestamp(spec["admit_time"]))].reset_index(drop=True)

    def _load_sources(self) -> None:
        self.sources = {}
        for spec in self.config["patients"]:
            try:
                self.sources[spec["patient_id"]] = self._load_source(spec)
            except FileNotFoundError:
                self.sources[spec["patient_id"]] = pd.DataFrame(columns=[HOUR])

    def _free_bed(self, wanted: Optional[str]) -> Optional[str]:
        taken = {s["bed"] for s in self.config["patients"]}
        if wanted and wanted not in taken:
            return str(wanted)
        return next((f"{i:02d}" for i in range(1, self.max_beds + 1) if f"{i:02d}" not in taken), None)

    # ------------------------------------------------------------------ polling
    def poll(self) -> dict:
        """Admit, score every completed hour, record care from the feed. Returns what happened."""
        report = dict(admitted=[], no_bed=[], hours_scored=0, care_recorded=0, late_results_ignored=0,
                      unit_rejections=dict(getattr(self.adapter, "unit_rejections", {})))
        with db.transaction(self.con):
            self._refresh()
            active = {s["patient_id"] for s in self.config["patients"]}
            discharged = set(self.config.get("discharged", []))
            for ref in self.adapter.list_patients():
                if ref.patient_id in active or ref.patient_id in discharged:
                    continue
                admit = pd.Timestamp(self.adapter.admission_time(ref))
                if self.config.get("epoch") is None:
                    self.config["epoch"] = admit.floor("h").isoformat()
                offset = int(math.floor((admit - pd.Timestamp(self.config["epoch"])) / pd.Timedelta(hours=1)))
                bed = self._free_bed(self.adapter.bed_of(ref))
                if bed is None:
                    report["no_bed"].append(ref.patient_id)
                    continue
                admission = uuid.uuid4().hex
                spec = dict(patient_id=ref.patient_id, site=ref.site, bed=bed, ward=self.ward_name,
                            admission_id=admission, admitted_clock=self.state["current_hour"], clock_offset=offset,
                            admit_time=admit.isoformat(), source_sha256="live")
                self.engine.admit_patient(ref.patient_id, ref.site, self.ward_name, bed, admission)
                self.con.execute(
                    """INSERT INTO simulator_stays (session_id,patient_id,admission_id,ward,bed,admitted_clock,clock_offset)
                       VALUES (?,?,?,?,?,?,?)""", (self.config["session_id"], ref.patient_id, admission, self.ward_name,
                                                   bed, spec["admitted_clock"], offset))
                self.config["patients"].append(spec)
                active.add(ref.patient_id)
                db.audit(self.con, "interface-feed", "live_admit", ref.patient_id,
                         {"admission_id": admission, "bed": bed, "icu_admit_utc": spec["admit_time"]})
                report["admitted"].append(ref.patient_id)
            db.set_setting(self.con, CONFIG_KEY, self.config, actor="live")
            self._load_sources()
        clock = self.state["current_hour"]
        for spec in self.config["patients"]:
            pid, admission = spec["patient_id"], spec["admission_id"]
            last = self.con.execute("SELECT MAX(hour_idx) FROM observations WHERE patient_id=? AND admission_id=?",
                                    (pid, admission)).fetchone()[0] or 0
            source = self.sources.get(pid)
            if source is not None and len(source):
                for _, row in source[source[HOUR] > last].iterrows():
                    self.engine.process_hour(pid, row.to_frame().T.reset_index(drop=True), admission)
                    report["hours_scored"] += 1
                    last = int(row[HOUR])
            clock = max(clock, spec["clock_offset"] + last)
            report["care_recorded"] += self._sync_care(spec, last)
        with db.transaction(self.con):
            self._set_state(dict(status="running", current_hour=int(clock), polled_utc=self.now.isoformat()))
        return report

    def _sync_care(self, spec: dict, last_hour: int) -> int:
        loader = getattr(self.adapter, "load_care_events", None)
        if loader is None or last_hour < 1:
            return 0
        events = loader(PatientRef(spec["patient_id"], spec["site"]))
        if not len(events):
            return 0
        admit = pd.Timestamp(spec["admit_time"])
        seen = {r[0] for r in self.con.execute(
            "SELECT note FROM care_events WHERE patient_id=? AND admission_id=? AND note LIKE 'feed:%'",
            (spec["patient_id"], spec["admission_id"]))}
        recorded = 0
        for _, event in events.iterrows():
            note = f"feed:{event['source_id']}"
            if note.split(" ", 1)[0] in {n.split(" ", 1)[0] for n in seen}:
                continue
            hour = int(math.floor((event["time"] - admit) / pd.Timedelta(hours=1))) + 1
            if hour > last_hour:
                continue                                   # its hour has not been scored yet: next poll
            if hour < 1:
                note += f" (ก่อนเข้า ICU: {event['time']:%Y-%m-%d %H:%M} UTC)"
                hour = 1
            value = None if pd.isna(event["value"]) else float(event["value"])
            self.engine.record_care(spec["patient_id"], spec["admission_id"],
                                    CareEvent(event["kind"], hour, value, "interface-feed", note), "interface-feed")
            seen.add(note)
            recorded += 1
        return recorded

    # ------------------------------------------------------------------ read model
    def snapshot(self) -> dict:
        snap = super().snapshot()
        specs = {s["patient_id"]: s for s in self.config["patients"]}
        for bed in snap["beds"]:
            spec = specs[bed["patient_id"]]
            bed["revealed_icu_hour"] = max(self.complete_hours(pd.Timestamp(spec["admit_time"])),
                                           bed["current_icu_hour"] or 0)
            bed["stream_ended"] = False
            bed["live"] = True
            bed["icu_admit_utc"] = spec["admit_time"]
        snap["state"] = dict(snap["state"], status="live")
        snap["live"] = True
        return snap

    def discharge(self, patient_id: str, *, admission_id: str, session_id: str, actor: str = "monitor") -> None:
        super().discharge(patient_id, admission_id=admission_id, session_id=session_id, actor=actor)
        with db.transaction(self.con):
            self._refresh()
            self.config["discharged"] = sorted(set(self.config.get("discharged", [])) | {patient_id})
            db.set_setting(self.con, CONFIG_KEY, self.config, actor=actor)

    def admit_to_bed(self, *args, **kwargs):
        raise ValueError("ในโหมดข้อมูลสด ผู้ป่วยถูกรับเข้าจากข้อมูลของโรงพยาบาลเท่านั้น")

    def step(self):
        raise ValueError("ในโหมดข้อมูลสด เวลาเดินตามนาฬิกาจริง ใช้ poll()")
