"""Users, roles and what each role may do on the monitor (V3, red-team finding D: "no login").

Two modes, set in `configs/app.yaml` (`auth.mode`):
  demo   no login; the presenter types a name and picks a role. The screen says so. For
         demonstrations and the replay simulator only.
  local  username + password against a local user store (`auth.user_db`, separate from the ward
         database). Accounts are created with `scripts/manage_users.py`.

Passwords are stored as PBKDF2-HMAC-SHA256 with a random 16-byte salt and 600,000 iterations
(OWASP Password Storage Cheat Sheet, 2023 recommendation for PBKDF2-HMAC-SHA256) and compared in
constant time. Five wrong passwords lock the account for 5 minutes. Every login, failure and
lockout is written to the store's append-only `auth_log`.

Which role may do what is a YAML matrix (`configs/permissions.yaml`). The shipped matrix is a
project default awaiting clinical-governance sign-off. Hospital single sign-on (AD/LDAP/SAML)
would replace `UserStore.authenticate`; the rest of the program only sees `User`.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Optional

ROLES = ("nurse", "doctor", "admin")
ROLE_TH = {"nurse": "พยาบาล", "doctor": "แพทย์", "admin": "ผู้ดูแลระบบ", "demo": "สาธิต"}
ACTIONS = {
    "view": "ดูหน้าจอ",
    "bedside": "บันทึกอาการและค่าข้างเตียง",
    "suspect_infection": "ติ๊ก “แพทย์สงสัยการติดเชื้อ”",
    "care_record": "บันทึกการรักษา (H/C, ยาปฏิชีวนะ, สารน้ำ, lactate, vasopressor)",
    "time_zero": "เริ่มนับ time zero",
    "care_void": "ยกเลิกรายการการรักษาที่บันทึกผิด",
    "ack_assessed": "รับทราบ: ประเมินแล้ว เฝ้าดูต่อ",
    "ack_treating": "รับทราบ: เริ่มรักษาแบบ sepsis",
    "ack_not_sepsis": "รับทราบ: ไม่ใช่ sepsis ตอนนี้ (พักการเตือน)",
    "ward_control": "เริ่ม/หยุด/เดินเวลาของหอผู้ป่วยจำลอง",
    "ward_setup": "ตั้งค่าหอผู้ป่วย (จำนวนเตียง, โมเดล, โหมดเงียบ)",
    "bed_manage": "รับและจำหน่ายผู้ป่วย",
    "system": "ตรวจ audit log, ฐานข้อมูลใหม่, Gemini",
}
# Used when a configuration has no permissions file (configs written before V3). Same as the
# shipped configs/permissions.yaml.
DEFAULT_PERMISSIONS = {
    "nurse": ["bedside", "care_record", "ack_assessed"],
    "doctor": ["bedside", "suspect_infection", "care_record", "time_zero", "care_void", "ack_assessed",
               "ack_treating", "ack_not_sepsis"],
    "admin": ["ward_control", "ward_setup", "bed_manage", "system"],
}
ITERATIONS = 600_000
MIN_PASSWORD = 10
MAX_FAILURES, LOCK_MINUTES = 5, 5


class AuthError(RuntimeError):
    pass


@dataclass(frozen=True)
class User:
    username: str
    display_name: str
    role: str

    @property
    def actor(self) -> str:
        """How this user appears in the audit log."""
        return f"{self.display_name} [{self.role}:{self.username}]"


class Permissions:
    def __init__(self, matrix: Mapping[str, Iterable[str]]):
        self.matrix = {}
        for role, actions in dict(matrix or {}).items():
            if role not in ROLES:
                raise AuthError(f"Unknown role {role!r} in permissions; roles are {ROLES}")
            actions = list(actions or [])
            unknown = sorted(set(actions) - set(ACTIONS))
            if unknown:
                raise AuthError(f"Unknown actions for {role}: {unknown}")
            self.matrix[role] = frozenset(actions) | {"view"}
        missing = [r for r in ROLES if r not in self.matrix]
        if missing:
            raise AuthError(f"Permissions must list every role; missing {missing}")

    def can(self, role: str, action: str) -> bool:
        if action not in ACTIONS:
            raise AuthError(f"Unknown action {action!r}")
        if role == "demo":
            return True
        return action in self.matrix.get(role, frozenset())


def hash_password(password: str, salt: Optional[bytes] = None, iterations: int = ITERATIONS) -> tuple[bytes, bytes]:
    salt = salt or os.urandom(16)
    return salt, hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


def check_password_policy(password: str) -> None:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD:
        raise AuthError(f"รหัสผ่านต้องยาวอย่างน้อย {MIN_PASSWORD} ตัวอักษร")
    if password.strip() != password:
        raise AuthError("รหัสผ่านต้องไม่ขึ้นต้นหรือลงท้ายด้วยช่องว่าง")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class UserStore:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY, display_name TEXT NOT NULL, role TEXT NOT NULL,
        salt BLOB NOT NULL, hash BLOB NOT NULL, iterations INTEGER NOT NULL,
        active INTEGER NOT NULL DEFAULT 1, failures INTEGER NOT NULL DEFAULT 0, locked_until TEXT,
        created_at TEXT NOT NULL, password_changed_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS auth_log (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT NOT NULL,
        event TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');
    CREATE TRIGGER IF NOT EXISTS auth_log_no_update BEFORE UPDATE ON auth_log
    BEGIN SELECT RAISE(ABORT, 'auth_log is append-only'); END;
    CREATE TRIGGER IF NOT EXISTS auth_log_no_delete BEFORE DELETE ON auth_log
    BEGIN SELECT RAISE(ABORT, 'auth_log is append-only'); END;
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path), timeout=15.0)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(self.SCHEMA)

    def close(self) -> None:
        self.con.close()

    def _log(self, username: str, event: str, detail: str = "") -> None:
        self.con.execute("INSERT INTO auth_log (ts,username,event,detail) VALUES (?,?,?,?)",
                         (_now().isoformat(timespec="seconds"), username, event, detail))

    @staticmethod
    def _name(username: str) -> str:
        name = (username or "").strip().lower()
        if not name or not all(c.isalnum() or c in "._-" for c in name):
            raise AuthError("ชื่อผู้ใช้ใช้ได้เฉพาะตัวอักษร ตัวเลข และ . _ -")
        return name

    def add_user(self, username: str, display_name: str, role: str, password: str) -> User:
        name = self._name(username)
        if role not in ROLES:
            raise AuthError(f"บทบาทต้องเป็น {ROLES}")
        if not (display_name or "").strip():
            raise AuthError("ต้องมีชื่อที่แสดง")
        check_password_policy(password)
        salt, digest = hash_password(password)
        now = _now().isoformat(timespec="seconds")
        with self.con:
            if self.con.execute("SELECT 1 FROM users WHERE username=?", (name,)).fetchone():
                raise AuthError(f"มีผู้ใช้ {name} แล้ว")
            self.con.execute("INSERT INTO users (username,display_name,role,salt,hash,iterations,created_at,"
                             "password_changed_at) VALUES (?,?,?,?,?,?,?,?)",
                             (name, display_name.strip(), role, salt, digest, ITERATIONS, now, now))
            self._log(name, "user_added", role)
        return User(name, display_name.strip(), role)

    def set_password(self, username: str, password: str) -> None:
        name = self._name(username)
        check_password_policy(password)
        salt, digest = hash_password(password)
        with self.con:
            changed = self.con.execute(
                "UPDATE users SET salt=?, hash=?, iterations=?, failures=0, locked_until=NULL, password_changed_at=? "
                "WHERE username=?", (salt, digest, ITERATIONS, _now().isoformat(timespec="seconds"), name)).rowcount
            if not changed:
                raise AuthError(f"ไม่มีผู้ใช้ {name}")
            self._log(name, "password_set")

    def set_active(self, username: str, active: bool) -> None:
        name = self._name(username)
        with self.con:
            if not self.con.execute("UPDATE users SET active=? WHERE username=?", (int(active), name)).rowcount:
                raise AuthError(f"ไม่มีผู้ใช้ {name}")
            self._log(name, "enabled" if active else "disabled")

    def users(self) -> list[dict]:
        return [dict(r) for r in self.con.execute(
            "SELECT username, display_name, role, active, failures, locked_until, created_at FROM users ORDER BY username")]

    def has_users(self) -> bool:
        return self.con.execute("SELECT 1 FROM users WHERE active=1 LIMIT 1").fetchone() is not None

    def authenticate(self, username: str, password: str, now: Optional[datetime] = None) -> User:
        """The user, or AuthError with a message that does not reveal which part was wrong.

        Failures are committed before the error is raised, so the lockout counter and the log
        cannot be undone by the error itself."""
        now = now or _now()
        generic = "ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง"
        try:
            name = self._name(username)
        except AuthError:
            raise AuthError(generic) from None
        error = None
        with self.con:
            row = self.con.execute("SELECT * FROM users WHERE username=?", (name,)).fetchone()
            if row is None or not row["active"]:
                hash_password(password or "", b"\0" * 16)          # same work either way (timing)
                self._log(name, "login_failed", "unknown or disabled")
                error = generic
            elif row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > now:
                self._log(name, "login_locked")
                error = f"บัญชีถูกล็อกชั่วคราว {LOCK_MINUTES} นาที เพราะใส่รหัสผ่านผิดหลายครั้ง"
            else:
                _, digest = hash_password(password or "", row["salt"], row["iterations"])
                if hmac.compare_digest(digest, row["hash"]):
                    self.con.execute("UPDATE users SET failures=0, locked_until=NULL WHERE username=?", (name,))
                    self._log(name, "login")
                else:
                    failures = row["failures"] + 1
                    locked = (now + timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds")                         if failures >= MAX_FAILURES else None
                    self.con.execute("UPDATE users SET failures=?, locked_until=? WHERE username=?",
                                     (0 if locked else failures, locked, name))
                    self._log(name, "login_failed", "locked" if locked else f"failure {failures}")
                    error = generic
        if error:
            raise AuthError(error)
        return User(name, row["display_name"], row["role"])

    def log_logout(self, username: str) -> None:
        with self.con:
            self._log(username, "logout")


def demo_user(name: str, role: str = "demo") -> User:
    if role not in ROLES + ("demo",):
        raise AuthError(f"Unknown role {role!r}")
    return User("demo", (name or "").strip() or "ผู้ใช้สาธิต", role)
