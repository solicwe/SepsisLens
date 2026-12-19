"""SepsisEngine: turns one new patient-hour into stored, auditable results.

For each hour, inside ONE transaction:
    observation  ->  audit
    model score (raw + calibrated probability when a calibrator is loaded)  ->  audit
    AI alert on the first threshold crossing of the admission (at most one)  ->  audit
    clinical assessment (SIRS, qSOFA, partial SOFA, three pillars, tier)
    SIRS alert on the first hour SIRS is met (at most one)  ->  audit
If anything fails, nothing of that hour is stored.

The engine is model-agnostic (any `BaseSepsisPredictor`) and never sees outcome labels.
Hours must arrive in increasing order; a gap is allowed, a duplicate or an earlier hour
is refused. Values are never invented, back-filled or forward-dated.

Alert lifecycle (V3, red-team audit; numbers from `AlertPolicy`):
  raise       first hour the trigger is on (AI: score >= threshold; SIRS: SIRS met)
  acknowledge by a named person with a reason: assessed / treating (sets time zero) /
              not_sepsis (no new AI alert for `snooze_hours`)
  expire      an alert nobody acknowledged stops holding the tier once its trigger has been
              off for `alert_expire_hours`; it is kept and shown as expired, never as acknowledged
  re-alert    after an alert is closed, the trigger must be off for `rearm_hours` before a
              new crossing raises a new alert
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from sepsislens.domain.alert_policy import ACK_REASON_TH, AlertPolicy
from sepsislens.domain.assessment import ClinicalAssessment, assess_picture
from sepsislens.domain.bedside import EMPTY, BedsideAssessment
from sepsislens.domain.care import CARE_KINDS, CareEvent, CareState
from sepsislens.domain.oxygenation import LOOKBACK_HOURS, worst_oxygenation
from sepsislens.domain.picture import Reading
from sepsislens.domain.thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds
from sepsislens.domain.variables import EXTENDED_FEATURES, VALIDITY_HOURS
from sepsislens.ml.predictor_interface import BaseSepsisPredictor

from . import database as db

HOUR = "ICULOS"
AI, SIRS = "AI", "SIRS"
ACK_REASONS = {k: v for k, v in ACK_REASON_TH.items() if k != "legacy"}
_DECIMAL = re.compile(r"[+]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


class EngineError(RuntimeError):
    pass


def validate_hour(value) -> int:
    """A positive whole ICU hour, or EngineError. Never truncates 3.7 to 3 or accepts True."""
    if isinstance(value, (bool, np.bool_)):
        raise EngineError("ICULOS must be a positive integer")
    try:
        if isinstance(value, str) and not _DECIMAL.fullmatch(value):
            raise ValueError("Malformed hour")
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError, OverflowError) as exc:
        raise EngineError("ICULOS must be a positive integer") from exc
    if not number.is_finite() or number < 1 or number >= 2 ** 53 or number != number.to_integral_value():
        raise EngineError("ICULOS must be a finite positive integer below 2**53")
    return int(number)


def readings_from_frame(history: pd.DataFrame, current_hour: int) -> tuple[dict, dict]:
    """(picture, last_seen) from a history frame; same result as `domain.picture` on rows."""
    frame = history[history[HOUR] <= current_hour]
    picture, last_seen = {}, {}
    hours = frame[HOUR].to_numpy()
    for name in frame.columns:
        if name == HOUR:
            continue
        values = frame[name].to_numpy(dtype=float)
        known = np.flatnonzero(~np.isnan(values))
        if known.size == 0:
            continue
        index = known[-1]
        reading = Reading(float(values[index]), int(hours[index]), int(current_hour) - int(hours[index]))
        last_seen[name] = reading
        limit = VALIDITY_HOURS.get(name)
        if limit is None or reading.age_hours <= limit:
            picture[name] = reading
    return picture, last_seen


class SepsisEngine:
    def __init__(self, db_path, predictor: BaseSepsisPredictor, *,
                 thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS, policy: AlertPolicy = AlertPolicy()):
        if db_path is None:
            raise EngineError("Specify a database path explicitly")
        self.predictor = predictor
        self.thresholds, self.policy = thresholds, policy
        self.model_id, self.threshold, self.fingerprint = predictor.model_id, predictor.threshold, predictor.fingerprint
        self.path = Path(db_path)
        self.con = db.connect(self.path)

    def close(self) -> None:
        self.con.close()

    # ------------------------------------------------------------------ admissions
    def admit_patient(self, patient_id, site: str, ward: str = "ICU-1", bed: Optional[str] = None,
                      admission_id: str = "admission") -> None:
        patient_id, admission_id = str(patient_id), str(admission_id)
        if not patient_id.strip() or not admission_id.strip() or not str(site).strip():
            raise EngineError("Patient, admission and site cannot be empty")
        with db.transaction(self.con):
            existing = self._admission(patient_id, admission_id)
            if existing:
                same = (existing["site"], existing["ward"], existing["bed"], existing["model_id"],
                        existing["model_fingerprint"]) == (site, ward, bed, self.model_id, self.fingerprint)
                if not same:
                    raise EngineError("Admission metadata or model changed")
                return
            registered = self.con.execute("SELECT site FROM patients WHERE patient_id=?", (patient_id,)).fetchone()
            if registered is None:
                self.con.execute("INSERT INTO patients VALUES (?,?,?,?)", (patient_id, site, db.now_iso(), "engine"))
            elif registered["site"] != site:
                raise EngineError("Existing patient belongs to another site")
            self.con.execute("INSERT INTO admissions VALUES (?,?,?,?,?,?,?,?)",
                             (patient_id, admission_id, site, ward, bed, db.now_iso(), self.model_id, self.fingerprint))
            db.audit(self.con, "engine", "admit", patient_id,
                     {"admission_id": admission_id, "site": site, "ward": ward, "bed": bed,
                      "model_id": self.model_id, "model_fingerprint": self.fingerprint})

    def _admission(self, patient_id: str, admission_id: str):
        return self.con.execute("SELECT * FROM admissions WHERE patient_id=? AND admission_id=?",
                                (patient_id, admission_id)).fetchone()

    def _require_admission(self, patient_id: str, admission_id: str):
        admission = self._admission(patient_id, admission_id)
        if admission is None:
            raise EngineError("Patient admission does not exist")
        if (admission["model_id"], admission["model_fingerprint"]) != (self.model_id, self.fingerprint):
            raise EngineError("Admission was scored by a different model; start a new admission")
        return admission

    # ------------------------------------------------------------------ reading
    def history(self, patient_id, admission_id: str = "admission", upto: Optional[int] = None) -> pd.DataFrame:
        """Canonical frame of stored observations (float64, NULL -> NaN), in hour order."""
        columns = ",".join(db.q(c) for c in db.OBS_COLS)
        sql = f"SELECT {columns}, extended_json FROM observations WHERE patient_id=? AND admission_id=?"
        params: list = [str(patient_id), str(admission_id)]
        if upto is not None:
            sql += " AND hour_idx<=?"
            params.append(validate_hour(upto) if upto != 0 else 0)
        frame = pd.read_sql_query(sql + " ORDER BY hour_idx", self.con, params=params)
        extended = frame.pop("extended_json").map(json.loads) if len(frame) else pd.Series([], dtype=object)
        frame = frame.astype(np.float64)
        for name in EXTENDED_FEATURES:
            column = extended.map(lambda item: item.get(name, np.nan))
            if len(column) and column.notna().any():
                frame[name] = column.astype(np.float64)
        return frame

    def bedside_at(self, patient_id, admission_id: str, hour: int) -> BedsideAssessment:
        """Latest bedside entry recorded at or before `hour` (each entry is a full snapshot)."""
        row = self.con.execute(
            """SELECT payload_json FROM bedside_assessments WHERE patient_id=? AND admission_id=? AND hour_idx<=?
               ORDER BY hour_idx DESC, id DESC LIMIT 1""", (str(patient_id), str(admission_id), int(hour))).fetchone()
        return EMPTY if row is None else BedsideAssessment.from_mapping(json.loads(row["payload_json"]))

    def alerts(self, patient_id, admission_id: str, kind: str = AI, upto: Optional[int] = None) -> list:
        """Every alert episode of this kind raised at or before `upto`, oldest first."""
        sql = "SELECT * FROM alerts WHERE patient_id=? AND admission_id=? AND kind=?"
        params: list = [str(patient_id), str(admission_id), kind]
        if upto is not None:
            sql += " AND raised_iculos<=?"
            params.append(int(upto))
        return self.con.execute(sql + " ORDER BY raised_iculos, id", params).fetchall()

    def alert(self, patient_id, admission_id: str, kind: str = AI, upto: Optional[int] = None):
        """The latest alert episode of this kind raised at or before `upto` (None if none)."""
        rows = self.alerts(patient_id, admission_id, kind, upto)
        return rows[-1] if rows else None

    # ------------------------------------------------------------------ care given
    def care_at(self, patient_id, admission_id: str, hour: int) -> CareState:
        """Care events at or before `hour` that have not been voided by a correction."""
        rows = self.con.execute(
            """SELECT id,kind,hour_idx,value,actor,note FROM care_events e WHERE patient_id=? AND admission_id=?
               AND hour_idx<=? AND NOT EXISTS (SELECT 1 FROM care_corrections c WHERE c.care_event_id=e.id)
               ORDER BY hour_idx, id""", (str(patient_id), str(admission_id), int(hour))).fetchall()
        return CareState.of(CareEvent(r["kind"], int(r["hour_idx"]), r["value"], r["actor"], r["note"], int(r["id"]))
                            for r in rows)

    def care_log(self, patient_id, admission_id: str) -> list[dict]:
        """Every care entry of the admission, voided ones included, with the correction."""
        return [dict(r) for r in self.con.execute(
            """SELECT e.id, e.hour_idx, e.kind, e.value, e.actor, e.recorded_at, c.actor AS voided_by,
                      c.reason AS void_reason FROM care_events e LEFT JOIN care_corrections c ON c.care_event_id=e.id
               WHERE e.patient_id=? AND e.admission_id=? ORDER BY e.hour_idx, e.id""",
            (str(patient_id), str(admission_id)))]

    def void_care(self, patient_id, admission_id: str, event_id: int, actor: str, reason: str) -> None:
        """Void a wrong care entry (append-only correction, audited). The entry itself is kept."""
        if not isinstance(actor, str) or not actor.strip():
            raise EngineError("A correction needs the name of the person making it")
        if not isinstance(reason, str) or not reason.strip():
            raise EngineError("A correction needs a reason")
        with db.transaction(self.con):
            row = self.con.execute("SELECT * FROM care_events WHERE id=? AND patient_id=? AND admission_id=?",
                                   (int(event_id), str(patient_id), str(admission_id))).fetchone()
            if row is None:
                raise EngineError("Care entry does not belong to this admission")
            if self.con.execute("SELECT 1 FROM care_corrections WHERE care_event_id=?", (int(event_id),)).fetchone():
                raise EngineError("Care entry is already voided")
            self.con.execute("INSERT INTO care_corrections (care_event_id,recorded_at,actor,reason) VALUES (?,?,?,?)",
                             (int(event_id), db.now_iso(), actor, reason.strip()))
            db.audit(self.con, actor, "care_void", str(patient_id),
                     {"admission_id": str(admission_id), "care_event_id": int(event_id), "kind": row["kind"],
                      "iculos": row["hour_idx"], "reason": reason.strip()})

    def record_care(self, patient_id, admission_id: str, event: CareEvent, actor: str) -> None:
        """Append one care event (audited). It may not be dated after the latest received hour."""
        patient_id, admission_id = str(patient_id), str(admission_id)
        if not isinstance(actor, str) or not actor.strip():
            raise EngineError("A care entry needs the name of the person recording it")
        if event.kind not in CARE_KINDS:
            raise EngineError(f"Unknown care event {event.kind!r}")
        with db.transaction(self.con):
            self._require_admission(patient_id, admission_id)
            last = self.con.execute("SELECT MAX(hour_idx) FROM observations WHERE patient_id=? AND admission_id=?",
                                    (patient_id, admission_id)).fetchone()[0]
            if last is None or event.hour > last:
                raise EngineError("A care entry cannot be dated after the latest received hour")
            if event.kind == "time_zero" and self.care_at(patient_id, admission_id, last).time_zero is not None:
                raise EngineError("Time zero is already set for this admission")
            self.con.execute(
                """INSERT INTO care_events (patient_id,admission_id,hour_idx,recorded_at,actor,kind,value,note)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (patient_id, admission_id, event.hour, db.now_iso(), actor, event.kind,
                 None if event.value is None else float(event.value), event.note))
            db.audit(self.con, actor, "care", patient_id,
                     {"admission_id": admission_id, "iculos": event.hour, "kind": event.kind, "value": event.value,
                      "note": event.note})

    def _ensure_time_zero(self, patient_id: str, admission_id: str, hour: int, actor: str, note: str) -> None:
        if self.care_at(patient_id, admission_id, 10 ** 9).time_zero is None:
            self.record_care(patient_id, admission_id, CareEvent("time_zero", hour, note=note), actor)

    def _first_critical(self, patient_id: str, admission_id: str, hour: int) -> Optional[int]:
        """First earlier hour of the admission whose own data met CRITICAL (start of resuscitation)."""
        for row in self.con.execute(
                """SELECT iculos, assessment_json FROM clinical_assessments WHERE patient_id=? AND admission_id=?
                   AND iculos<? AND tier='CRITICAL' ORDER BY iculos""", (patient_id, admission_id, int(hour))):
            if not json.loads(row["assessment_json"]).get("tier", {}).get("held", False):
                return int(row["iculos"])
        return None

    def _critical_recently(self, patient_id: str, admission_id: str, hour: int) -> Optional[int]:
        """Latest earlier hour inside the hold window whose own data met CRITICAL."""
        hold = self.policy.critical_hold_hours
        if hold <= 0:
            return None
        rows = self.con.execute(
            """SELECT iculos, assessment_json FROM clinical_assessments WHERE patient_id=? AND admission_id=?
               AND iculos<? AND iculos>=? AND tier='CRITICAL' ORDER BY iculos DESC""",
            (patient_id, admission_id, int(hour), int(hour) - hold)).fetchall()
        for row in rows:
            if not json.loads(row["assessment_json"]).get("tier", {}).get("held", False):
                return int(row["iculos"])
        return None

    def latest_score(self, patient_id, admission_id: str, upto: int):
        return self.con.execute(
            """SELECT * FROM scores WHERE patient_id=? AND admission_id=? AND model_id=? AND iculos<=?
               ORDER BY iculos DESC LIMIT 1""", (str(patient_id), str(admission_id), self.model_id, int(upto))).fetchone()

    def assess(self, patient_id, admission_id: str, hour: int,
               history: Optional[pd.DataFrame] = None) -> ClinicalAssessment:
        """Clinical assessment at `hour` from stored data only (nothing after `hour` is read)."""
        if history is None:
            history = self.history(patient_id, admission_id, upto=hour)
        picture, last_seen = readings_from_frame(history, hour)
        recent = history[(history[HOUR] <= hour) & (history[HOUR] > hour - LOOKBACK_HOURS - VALIDITY_HOURS["FiO2"])]
        columns = [c for c in (HOUR, "FiO2", "PaO2", "O2Sat") if c in recent.columns]
        oxygenation = worst_oxygenation(recent[columns].to_dict("records"), hour)
        score = self.latest_score(patient_id, admission_id, hour)
        current = score is not None and score["iculos"] == hour
        alert = self.alert(patient_id, admission_id, AI, upto=hour)
        return assess_picture(
            picture, last_seen, hour, bedside=self.bedside_at(patient_id, admission_id, hour),
            ai_above_threshold=bool(score["alerting"]) if current else None,
            ai_alert_active=alert is not None and alert["state"] == "active",
            thresholds=self.thresholds, policy=self.policy,
            care=self.care_at(patient_id, admission_id, hour),
            critical_recently=self._critical_recently(str(patient_id), str(admission_id), hour),
            resuscitation_start=self._first_critical(str(patient_id), str(admission_id), hour),
            oxygenation=oxygenation)

    # ------------------------------------------------------------------ writing
    def _store_assessment(self, patient_id: str, admission_id: str, hour: int,
                          history: Optional[pd.DataFrame] = None) -> ClinicalAssessment:
        assessment = self.assess(patient_id, admission_id, hour, history)
        self.con.execute(
            "INSERT OR REPLACE INTO clinical_assessments VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (patient_id, admission_id, hour, db.now_iso(), assessment.sirs.score_lower, assessment.sirs.score_upper,
             assessment.sirs.decision, assessment.qsofa.score_lower, assessment.qsofa.score_upper,
             assessment.sofa.total_known, assessment.tier.tier.name,
             json.dumps(assessment.to_dict(), ensure_ascii=False, allow_nan=False)))
        return assessment

    def process_hour(self, patient_id, observation: pd.DataFrame, admission_id: str = "admission") -> dict:
        patient_id, admission_id = str(patient_id), str(admission_id)
        if not isinstance(observation, pd.DataFrame) or len(observation) != 1:
            raise EngineError("process_hour requires a one-row DataFrame")
        if HOUR not in observation:
            raise EngineError("Missing ICULOS")
        if "SepsisLabel" in observation:
            raise EngineError("Outcome labels must never reach the engine")
        hour = validate_hour(observation[HOUR].iloc[0])
        missing = set(db.OBS_COLS) - set(observation.columns)
        if missing:
            raise EngineError(f"Missing observation features: {sorted(missing)}")
        with db.transaction(self.con):
            self._require_admission(patient_id, admission_id)
            last = self.con.execute("SELECT MAX(hour_idx) FROM observations WHERE patient_id=? AND admission_id=?",
                                    (patient_id, admission_id)).fetchone()[0]
            if last is not None and hour <= last:
                raise EngineError("Duplicate or out-of-order patient-hour")
            try:
                values = observation[list(db.OBS_COLS)].apply(pd.to_numeric, errors="raise").iloc[0].to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise EngineError(f"Non-numeric observation: {exc}") from exc
            if np.isinf(values).any():
                raise EngineError("Infinite observation values")
            extended = {}
            for name in EXTENDED_FEATURES:
                if name in observation.columns:
                    value = pd.to_numeric(observation[name].iloc[0], errors="coerce")
                    if pd.notna(value) and np.isfinite(value):
                        extended[name] = float(value)
            placeholders = ",".join("?" for _ in range(6 + len(values)))
            self.con.execute(
                "INSERT INTO observations (patient_id,admission_id,hour_idx,recorded_at,source,"
                + ",".join(db.q(c) for c in db.OBS_COLS) + f",extended_json) VALUES ({placeholders})",
                [patient_id, admission_id, hour, db.now_iso(), "stream"]
                + [None if np.isnan(v) else float(v) for v in values] + [json.dumps(extended)])
            db.audit(self.con, "engine", "ingest", patient_id, {"admission_id": admission_id, "iculos": hour})

            history = self.history(patient_id, admission_id, upto=hour)
            latest = self.predictor.predict_latest(history)
            if latest[HOUR] != hour:
                raise EngineError("Prediction hour mismatch")
            score, probability = latest["score"], latest["p_calibrated"]
            hit = score >= self.threshold
            status = self.predictor.calibration_status
            self.con.execute(
                """INSERT INTO scores (patient_id,admission_id,iculos,computed_at,model_id,score_raw,p_calibrated,
                   threshold,alerting,model_fingerprint,calibration_status) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (patient_id, admission_id, hour, db.now_iso(), self.model_id, score, probability, self.threshold,
                 int(hit), self.fingerprint, status))
            db.audit(self.con, "engine", "score", patient_id,
                     {"admission_id": admission_id, "iculos": hour, "score_raw": score, "p_calibrated": probability,
                      "calibration_status": status, "model_id": self.model_id, "model_fingerprint": self.fingerprint})
            new_alert = self._update_alert(patient_id, admission_id, AI, hour, bool(hit), score,
                                           {"threshold": self.threshold, "p_calibrated": probability,
                                            "silent": not self.policy.ai_in_tier})
            assessment = self._store_assessment(patient_id, admission_id, hour, history)
            new_sirs = self._update_alert(patient_id, admission_id, SIRS, hour, assessment.sirs.decision == "MET",
                                          None, {"score_lower": assessment.sirs.score_lower})
        return dict(patient_id=patient_id, admission_id=admission_id, iculos=hour, score=score,
                    p_calibrated=probability, threshold=self.threshold, threshold_hit=bool(hit),
                    new_alert=new_alert, new_sirs_alert=bool(new_sirs), tier=assessment.tier.tier.name,
                    calibration_status=status, model_id=self.model_id, model_fingerprint=self.fingerprint)

    def _trigger_history(self, patient_id: str, admission_id: str, kind: str, before: int, n: int) -> list[bool]:
        """Trigger state of the `n` latest stored hours before `before`, newest first."""
        if kind == AI:
            rows = self.con.execute(
                """SELECT alerting AS on_ FROM scores WHERE patient_id=? AND admission_id=? AND model_id=? AND iculos<?
                   ORDER BY iculos DESC LIMIT ?""", (patient_id, admission_id, self.model_id, before, n)).fetchall()
        else:
            rows = self.con.execute(
                """SELECT sirs_decision='MET' AS on_ FROM clinical_assessments WHERE patient_id=? AND admission_id=?
                   AND iculos<? ORDER BY iculos DESC LIMIT ?""", (patient_id, admission_id, before, n)).fetchall()
        return [bool(r["on_"]) for r in rows]

    def _update_alert(self, patient_id: str, admission_id: str, kind: str, hour: int, on: bool, score,
                      detail: dict) -> bool:
        """Expire, keep or raise the alert of `kind` for this hour. Returns True when a new one is raised."""
        latest = self.alert(patient_id, admission_id, kind)
        policy = self.policy
        if latest is not None and latest["state"] == "active":
            window = policy.alert_expire_hours
            recent = [on] + self._trigger_history(patient_id, admission_id, kind, hour, max(window - 1, 0))
            if window > 0 and not on and len(recent) >= window and not any(recent[:window]):
                self.con.execute("UPDATE alerts SET state='expired', expired_iculos=? WHERE id=?", (hour, latest["id"]))
                db.audit(self.con, "engine", "alert_expire", patient_id,
                         {"admission_id": admission_id, "alert_id": latest["id"], "kind": kind, "iculos": hour,
                          "hours_without_trigger": window})
            return False
        if not on:
            return False
        if latest is not None:
            if kind == AI and latest["snooze_until_iculos"] is not None and hour < latest["snooze_until_iculos"]:
                return False
            need = max(policy.rearm_hours, 1)
            closed_at = latest["ack_iculos"] or latest["expired_iculos"] or latest["raised_iculos"]
            previous = self._trigger_history(patient_id, admission_id, kind, hour, need)
            off_hours = 0
            for value in previous:
                if value:
                    break
                off_hours += 1
            if off_hours < need or hour - need < latest["raised_iculos"] or closed_at > hour:
                return False
        self._raise_alert(patient_id, admission_id, kind, hour, score, detail)
        return True

    def _raise_alert(self, patient_id: str, admission_id: str, kind: str, hour: int, score, detail: dict) -> int:
        cursor = self.con.execute(
            """INSERT INTO alerts (patient_id,admission_id,kind,model_id,raised_at,raised_iculos,score,detail_json)
               VALUES (?,?,?,?,?,?,?,?)""",
            (patient_id, admission_id, kind, self.model_id if kind == AI else None, db.now_iso(), hour, score,
             json.dumps(detail, allow_nan=False)))
        alert_id = int(cursor.lastrowid)
        db.audit(self.con, "engine", "alert_raise", patient_id,
                 {"admission_id": admission_id, "alert_id": alert_id, "kind": kind, "iculos": hour})
        return alert_id

    def record_bedside(self, patient_id, admission_id: str, hour: int, assessment: BedsideAssessment,
                       actor: str) -> ClinicalAssessment:
        """Store a bedside snapshot for `hour` and refresh that hour's clinical assessment."""
        patient_id, admission_id = str(patient_id), str(admission_id)
        if not isinstance(actor, str) or not actor.strip():
            raise EngineError("A bedside entry needs the name of the person recording it")
        hour = validate_hour(hour)
        with db.transaction(self.con):
            self._require_admission(patient_id, admission_id)
            last = self.con.execute("SELECT MAX(hour_idx) FROM observations WHERE patient_id=? AND admission_id=?",
                                    (patient_id, admission_id)).fetchone()[0]
            if last is None or hour > last:
                raise EngineError("A bedside entry cannot be dated after the latest received hour")
            payload = assessment.to_dict()
            self.con.execute(
                """INSERT INTO bedside_assessments (patient_id,admission_id,hour_idx,recorded_at,actor,payload_json)
                   VALUES (?,?,?,?,?,?)""",
                (patient_id, admission_id, hour, db.now_iso(), actor, json.dumps(payload, allow_nan=False)))
            db.audit(self.con, actor, "bedside", patient_id,
                     {"admission_id": admission_id, "iculos": hour,
                      "entry": {k: v for k, v in payload.items() if v is not None}})
            if assessment.suspected_infection is True:
                self._ensure_time_zero(patient_id, admission_id, hour, actor, "อัตโนมัติ: แพทย์ติ๊กสงสัยการติดเชื้อ")
            result = None
            for stored in self.con.execute(
                    "SELECT iculos FROM clinical_assessments WHERE patient_id=? AND admission_id=? AND iculos>=? ORDER BY iculos",
                    (patient_id, admission_id, hour)).fetchall():
                result = self._store_assessment(patient_id, admission_id, stored["iculos"])
            return result or self.assess(patient_id, admission_id, hour)

    def acknowledge(self, alert_id: int, by: str, note: Optional[str] = None, reason: str = "assessed",
                    hour: Optional[int] = None) -> None:
        """Close an active alert with the reason staff give. `hour` is the ICU hour on screen."""
        if not isinstance(by, str) or not by.strip():
            raise EngineError("Acknowledgement requires an actor")
        if reason not in ACK_REASONS:
            raise EngineError(f"Unknown acknowledgement reason {reason!r}")
        with db.transaction(self.con):
            row = self.con.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
            if row is None:
                raise EngineError(f"No alert with id {alert_id}")
            if row["state"] != "active":
                raise EngineError("Alert is no longer active (already acknowledged or expired)")
            if hour is None:
                hour = self.con.execute("SELECT MAX(hour_idx) FROM observations WHERE patient_id=? AND admission_id=?",
                                        (row["patient_id"], row["admission_id"])).fetchone()[0]
            hour = validate_hour(hour)
            snooze = hour + self.policy.snooze_hours if reason == "not_sepsis" and row["kind"] == AI else None
            self.con.execute(
                """UPDATE alerts SET state='acknowledged', ack_by=?, ack_at=?, ack_note=?, ack_reason=?, ack_iculos=?,
                   snooze_until_iculos=? WHERE id=?""", (by, db.now_iso(), note, reason, hour, snooze, alert_id))
            db.audit(self.con, by, "alert_ack", row["patient_id"],
                     {"alert_id": alert_id, "kind": row["kind"], "admission_id": row["admission_id"], "note": note,
                      "reason": reason, "iculos": hour, "snooze_until_iculos": snooze})
            if reason == "treating":
                self._ensure_time_zero(row["patient_id"], row["admission_id"], hour, by,
                                       "อัตโนมัติ: รับทราบการเตือนว่าเริ่มรักษาแบบ sepsis")
            latest = self.con.execute(
                "SELECT MAX(iculos) FROM clinical_assessments WHERE patient_id=? AND admission_id=?",
                (row["patient_id"], row["admission_id"])).fetchone()[0]
            if latest is not None:
                self._store_assessment(row["patient_id"], row["admission_id"], latest)

    def explain(self, patient_id, admission_id: str, hour: int) -> dict:
        return self.predictor.explain_latest(self.history(patient_id, admission_id, upto=hour))
