"""SQLite repository: ACID transactions and a tamper-evident audit log.

Guarantees carried over from V1 and enforced by tests:
  * float64 in, float64 out. Measurements are stored as SQLite REAL (IEEE-754 binary64)
    and NaN is stored as NULL, so a score computed from the database equals the score
    computed from the source file bit for bit. Missing is never stored as 0.
  * every clinical write happens inside `transaction()`; nested units use savepoints,
    and any exception rolls the whole unit back, audit entries included.
  * `audit_log` is append-only (UPDATE/DELETE abort in a trigger) and hash-chained
    with SHA-256, so a silent edit of history is detectable with `verify_audit`.

Honest scope: the hash chain detects quiet edits made through SQL. Someone who can
write the file can still delete the whole database. It is a detector, not a fence.

The hour key is `hour_idx`, not `iculos`: SQLite column names are case-insensitive and
`iculos` would collide with the measurement column `ICULOS`.

Schema 3 (V3, after the red-team audit) adds `care_events` (what staff have done: time zero,
cultures, antimicrobials, fluid volumes, vasopressor, lactate) and lets an admission have
more than one alert of a kind (re-alert after an alert was closed), with acknowledgement
reasons, snooze and expiry. A schema-2 file is migrated in place, inside one transaction,
keeping every row; the migration itself is written to the audit log.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sepsislens.domain.variables import MODEL_FEATURES

SCHEMA_VERSION = 3
MIGRATABLE_FROM = (2,)
OBS_COLS: tuple[str, ...] = tuple(MODEL_FEATURES)
GENESIS = "0" * 64
_IDENT_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


class DbError(RuntimeError):
    pass


def q(name: str) -> str:
    """Quote an identifier after checking it, before it is placed in SQL text."""
    if not name or set(name) - _IDENT_OK or name[0].isdigit():
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return f'"{name}"'


_OBS_DDL = ",\n    ".join(f"{q(c)} REAL" for c in OBS_COLS)

# One row per alert episode. `state`: active -> acknowledged (by a named person, with a reason)
# or expired (its trigger stayed off for policy.alert_expire_hours with nobody acknowledging).
_ALERTS_DDL = """CREATE TABLE IF NOT EXISTS alerts (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id          TEXT NOT NULL,
    admission_id        TEXT NOT NULL,
    kind                TEXT NOT NULL CHECK (kind IN ('AI','SIRS')),
    model_id            TEXT,
    raised_at           TEXT NOT NULL,
    raised_iculos       INTEGER NOT NULL,
    score               REAL,
    detail_json         TEXT NOT NULL DEFAULT '{}',
    state               TEXT NOT NULL DEFAULT 'active' CHECK (state IN ('active','acknowledged','expired')),
    ack_by              TEXT,
    ack_at              TEXT,
    ack_note            TEXT,
    ack_reason          TEXT CHECK (ack_reason IS NULL OR ack_reason IN ('assessed','treating','not_sepsis','legacy')),
    ack_iculos          INTEGER,
    snooze_until_iculos INTEGER,
    expired_iculos      INTEGER,
    FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id)
);"""

SCHEMA_SQL = f"""
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    site       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS admissions (
    patient_id        TEXT NOT NULL,
    admission_id      TEXT NOT NULL,
    site              TEXT NOT NULL,
    ward              TEXT NOT NULL,
    bed               TEXT,
    admitted_at       TEXT NOT NULL,
    model_id          TEXT NOT NULL,
    model_fingerprint TEXT NOT NULL,
    PRIMARY KEY (patient_id, admission_id),
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);

CREATE TABLE IF NOT EXISTS observations (
    patient_id    TEXT NOT NULL,
    admission_id  TEXT NOT NULL,
    hour_idx      INTEGER NOT NULL,
    recorded_at   TEXT NOT NULL,
    source        TEXT NOT NULL,
    {_OBS_DDL},
    extended_json TEXT NOT NULL DEFAULT '{{}}',
    PRIMARY KEY (patient_id, admission_id, hour_idx),
    FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id)
);

CREATE TABLE IF NOT EXISTS bedside_assessments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   TEXT NOT NULL,
    admission_id TEXT NOT NULL,
    hour_idx     INTEGER NOT NULL,
    recorded_at  TEXT NOT NULL,
    actor        TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id)
);
CREATE INDEX IF NOT EXISTS ix_bedside ON bedside_assessments (patient_id, admission_id, hour_idx, id);

CREATE TABLE IF NOT EXISTS scores (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id         TEXT NOT NULL,
    admission_id       TEXT NOT NULL,
    iculos             INTEGER NOT NULL,
    computed_at        TEXT NOT NULL,
    model_id           TEXT NOT NULL,
    score_raw          REAL NOT NULL,
    p_calibrated       REAL,
    threshold          REAL NOT NULL,
    alerting           INTEGER NOT NULL CHECK (alerting IN (0,1)),
    model_fingerprint  TEXT NOT NULL,
    calibration_status TEXT NOT NULL,
    UNIQUE (patient_id, admission_id, model_id, iculos),
    FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id)
);

-- Derived view of the hour, recomputed when a bedside entry changes. Not an audit record:
-- the audit trail of what changed is in audit_log.
CREATE TABLE IF NOT EXISTS clinical_assessments (
    patient_id      TEXT NOT NULL,
    admission_id    TEXT NOT NULL,
    iculos          INTEGER NOT NULL,
    computed_at     TEXT NOT NULL,
    sirs_lower      INTEGER NOT NULL,
    sirs_upper      INTEGER NOT NULL,
    sirs_decision   TEXT NOT NULL,
    qsofa_lower     INTEGER NOT NULL,
    qsofa_upper     INTEGER NOT NULL,
    sofa_known      INTEGER NOT NULL,
    tier            TEXT NOT NULL,
    assessment_json TEXT NOT NULL,
    PRIMARY KEY (patient_id, admission_id, iculos),
    FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id)
);

{_ALERTS_DDL}
CREATE INDEX IF NOT EXISTS ix_alerts ON alerts (patient_id, admission_id, kind, raised_iculos, id);

CREATE TABLE IF NOT EXISTS care_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   TEXT NOT NULL,
    admission_id TEXT NOT NULL,
    hour_idx     INTEGER NOT NULL,
    recorded_at  TEXT NOT NULL,
    actor        TEXT NOT NULL,
    kind         TEXT NOT NULL CHECK (kind IN ('time_zero','culture','antibiotic','fluid','vasopressor','lactate')),
    value        REAL,
    note         TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (patient_id, admission_id) REFERENCES admissions(patient_id, admission_id)
);
CREATE INDEX IF NOT EXISTS ix_care ON care_events (patient_id, admission_id, hour_idx, id);

-- A wrong care entry is never edited or deleted: a correction row voids it, with who and why.
CREATE TABLE IF NOT EXISTS care_corrections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    care_event_id INTEGER NOT NULL UNIQUE REFERENCES care_events(id),
    recorded_at   TEXT NOT NULL,
    actor         TEXT NOT NULL,
    reason        TEXT NOT NULL CHECK (length(trim(reason)) > 0)
);

CREATE TABLE IF NOT EXISTS audit_log (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    target      TEXT,
    detail_json TEXT NOT NULL DEFAULT '{{}}',
    prev_hash   TEXT NOT NULL,
    this_hash   TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE refused'); END;

CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only: DELETE refused'); END;

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def connect(path) -> sqlite3.Connection:
    """Open (and create if needed) a database. The path must be given explicitly."""
    if path is None:
        raise DbError("A database path must be given explicitly")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # autocommit (BEGIN is ours); wait up to 15 s for another screen's write instead of failing
    con = sqlite3.connect(str(path), isolation_level=None, timeout=15.0)
    con.row_factory = sqlite3.Row
    try:
        existing = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'").fetchone()
        if existing:
            row = con.execute("SELECT version FROM schema_version").fetchone()
            if row is not None and row["version"] in MIGRATABLE_FROM:
                _migrate_2_to_3(con)
            elif row is not None and row["version"] != SCHEMA_VERSION:
                raise DbError(f"Database schema is version {row['version']}; this program needs version "
                              f"{SCHEMA_VERSION}. Use a new database file (V1 databases are not migrated).")
        con.executescript(SCHEMA_SQL)
        if con.execute("SELECT version FROM schema_version").fetchone() is None:
            con.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
    except BaseException:
        con.close()
        raise
    return con


def _migrate_2_to_3(con: sqlite3.Connection) -> None:
    """Schema 2 -> 3 in one transaction: rebuild `alerts` without the one-alert-per-kind rule,
    keep every row (acknowledged rows get ack_reason 'legacy'), add `care_events`, audit it."""
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute("ALTER TABLE alerts RENAME TO alerts_v2")
        con.execute(_ALERTS_DDL)
        con.execute("""INSERT INTO alerts (id,patient_id,admission_id,kind,model_id,raised_at,raised_iculos,score,
                       detail_json,state,ack_by,ack_at,ack_note,ack_reason)
                       SELECT id,patient_id,admission_id,kind,model_id,raised_at,raised_iculos,score,detail_json,state,
                       ack_by,ack_at,ack_note, CASE WHEN state='acknowledged' THEN 'legacy' END FROM alerts_v2""")
        moved = con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        con.execute("DROP TABLE alerts_v2")
        con.execute("UPDATE schema_version SET version=?", (SCHEMA_VERSION,))
        audit(con, "system", "schema_migrate", None, {"from": 2, "to": SCHEMA_VERSION, "alerts_kept": int(moved)})
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


@contextmanager
def transaction(con: sqlite3.Connection):
    """Atomic unit of work. Nested units become savepoints; any exception rolls back."""
    nested = con.in_transaction
    savepoint = "sepsislens_" + uuid.uuid4().hex
    con.execute(f"SAVEPOINT {savepoint}" if nested else "BEGIN IMMEDIATE")
    try:
        yield
        con.execute(f"RELEASE SAVEPOINT {savepoint}" if nested else "COMMIT")
    except BaseException:
        if nested:
            con.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            con.execute(f"RELEASE SAVEPOINT {savepoint}")
        elif con.in_transaction:
            con.execute("ROLLBACK")
        raise


# ------------------------------------------------------------------ audit hash chain
def _chain_hash(prev_hash: str, ts: str, actor: str, action: str, target: Optional[str], detail_json: str) -> str:
    payload = "\x1f".join([prev_hash, ts, actor, action, target or "", detail_json])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit(con: sqlite3.Connection, actor: str, action: str, target: Optional[str] = None,
          detail: Optional[dict] = None) -> int:
    """Append one audit entry and return its sequence number."""
    ts = now_iso()
    detail_json = json.dumps(detail or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    row = con.execute("SELECT this_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
    previous = row["this_hash"] if row else GENESIS
    this_hash = _chain_hash(previous, ts, actor, action, target, detail_json)
    cursor = con.execute(
        "INSERT INTO audit_log (ts,actor,action,target,detail_json,prev_hash,this_hash) VALUES (?,?,?,?,?,?,?)",
        (ts, actor, action, target, detail_json, previous, this_hash))
    return int(cursor.lastrowid)


def verify_audit(con: sqlite3.Connection) -> dict:
    """Walk the whole chain. Returns {'ok', 'n', 'problems'}."""
    problems: list[str] = []
    previous, count = GENESIS, 0
    for row in con.execute("SELECT * FROM audit_log ORDER BY seq"):
        count += 1
        if row["prev_hash"] != previous:
            problems.append(f"seq {row['seq']}: prev_hash does not continue the chain")
        expected = _chain_hash(row["prev_hash"], row["ts"], row["actor"], row["action"], row["target"],
                               row["detail_json"])
        if expected != row["this_hash"]:
            problems.append(f"seq {row['seq']}: this_hash does not match the content (edited?)")
        previous = row["this_hash"]
    return {"ok": not problems, "n": count, "problems": problems}


# ------------------------------------------------------------------ settings
def set_setting(con: sqlite3.Connection, key: str, value, actor: str = "system") -> None:
    con.execute("INSERT INTO settings (key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value, ensure_ascii=False)))
    audit(con, actor, "setting", key, {"value": value})


def get_setting(con: sqlite3.Connection, key: str, default=None):
    row = con.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return default if row is None else json.loads(row["value"])
