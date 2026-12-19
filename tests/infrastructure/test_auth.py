"""Login, roles and permissions (red-team finding D: no login, free-text 'acknowledged by')."""
import io
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from sepsislens.infrastructure import auth
from sepsislens.infrastructure.auth import AuthError, Permissions, UserStore, demo_user
from sepsislens.infrastructure.config import load_app_config

GOOD = "correct-horse-battery"


def test_shipped_permission_matrix_separates_nurse_doctor_and_admin(app_config):
    p = app_config.permissions
    assert p.can("nurse", "bedside") and p.can("nurse", "care_record") and p.can("nurse", "ack_assessed")
    assert not p.can("nurse", "suspect_infection") and not p.can("nurse", "ack_not_sepsis")
    assert not p.can("nurse", "time_zero") and not p.can("nurse", "ward_setup")
    assert p.can("doctor", "suspect_infection") and p.can("doctor", "care_void") and p.can("doctor", "ack_not_sepsis")
    assert not p.can("doctor", "bed_manage")
    assert p.can("admin", "ward_setup") and not p.can("admin", "bedside")
    assert all(p.can(role, "view") for role in auth.ROLES)
    assert p.can("demo", "system") and app_config.auth_mode == "demo"


def test_permission_matrix_is_validated():
    with pytest.raises(AuthError, match="Unknown role"):
        Permissions({"nurse": [], "doctor": [], "admin": [], "porter": []})
    with pytest.raises(AuthError, match="Unknown actions"):
        Permissions({"nurse": ["fly"], "doctor": [], "admin": []})
    with pytest.raises(AuthError, match="missing"):
        Permissions({"nurse": []})
    with pytest.raises(AuthError, match="Unknown action"):
        Permissions({"nurse": [], "doctor": [], "admin": []}).can("nurse", "teleport")


def test_passwords_are_salted_hashes_and_login_works(tmp_path):
    store = UserStore(tmp_path / "u.db")
    user = store.add_user("Somchai", "พว.สมชาย", "nurse", GOOD)
    assert user.username == "somchai" and user.actor == "พว.สมชาย [nurse:somchai]"
    row = store.con.execute("SELECT * FROM users").fetchone()
    assert GOOD.encode() not in bytes(row["hash"]) and len(row["salt"]) == 16 and row["iterations"] == auth.ITERATIONS
    assert store.authenticate("somchai", GOOD) == user
    with pytest.raises(AuthError, match="ไม่ถูกต้อง"):
        store.authenticate("somchai", "wrong-password-x")
    with pytest.raises(AuthError, match="ไม่ถูกต้อง"):                    # same message for an unknown user
        store.authenticate("nobody", GOOD)
    with pytest.raises(AuthError, match="มีผู้ใช้"):
        store.add_user("somchai", "x", "nurse", GOOD)
    with pytest.raises(AuthError, match="อย่างน้อย"):
        store.add_user("short", "x", "nurse", "abc")
    with pytest.raises(AuthError):
        store.add_user("bad name", "x", "nurse", GOOD)
    store.close()


def test_five_wrong_passwords_lock_the_account_for_five_minutes(tmp_path):
    store = UserStore(tmp_path / "u.db")
    store.add_user("dr.b", "นพ.บี", "doctor", GOOD)
    now = datetime(2026, 11, 12, 8, 0, tzinfo=timezone.utc)
    for _ in range(auth.MAX_FAILURES):
        with pytest.raises(AuthError, match="ไม่ถูกต้อง"):
            store.authenticate("dr.b", "not-the-password", now)
    with pytest.raises(AuthError, match="ล็อก"):
        store.authenticate("dr.b", GOOD, now + timedelta(minutes=1))          # right password, still locked
    assert store.authenticate("dr.b", GOOD, now + timedelta(minutes=6)).role == "doctor"
    store.set_active("dr.b", False)
    with pytest.raises(AuthError):
        store.authenticate("dr.b", GOOD)
    events = [r["event"] for r in store.con.execute("SELECT event FROM auth_log ORDER BY seq")]
    assert events.count("login_failed") >= 6 and "login_locked" in events and "login" in events
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        store.con.execute("DELETE FROM auth_log")
    store.close()


def test_demo_user_is_labelled_and_roles_are_checked():
    assert demo_user("  ", "demo").display_name == "ผู้ใช้สาธิต"
    assert demo_user("ครูเอ", "nurse").actor == "ครูเอ [nurse:demo]"
    with pytest.raises(AuthError):
        demo_user("x", "superuser")


def test_config_rejects_a_bad_auth_mode(tmp_path, project_root):
    import shutil
    configs = tmp_path / "configs"
    shutil.copytree(project_root / "configs", configs)
    app = configs / "app.yaml"
    app.write_text(app.read_text(encoding="utf-8").replace("mode: demo", "mode: trust-me"), encoding="utf-8")
    from sepsislens.infrastructure.config import ConfigError
    with pytest.raises(ConfigError, match="auth.mode"):
        load_app_config(project_root, app)


def test_manage_users_script_adds_and_lists_with_a_password_from_stdin(tmp_path, monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("manage_users", auth.__file__.replace(
        "src\\sepsislens\\infrastructure\\auth.py", "scripts\\manage_users.py").replace(
        "src/sepsislens/infrastructure/auth.py", "scripts/manage_users.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr("sys.stdin", io.StringIO(GOOD + "\n"))
    assert module.main(["--db", str(tmp_path / "u.db"), "add", "nurse1", "--name", "พว.หนึ่ง", "--role", "nurse",
                        "--stdin"]) == 0
    assert module.main(["--db", str(tmp_path / "u.db"), "list"]) == 0
    assert "nurse1" in capsys.readouterr().out
    assert UserStore(tmp_path / "u.db").authenticate("nurse1", GOOD).role == "nurse"


def test_shipped_permissions_file_equals_the_built_in_default(app_config, project_root):
    from sepsislens.infrastructure.config import load_yaml
    shipped = load_yaml(project_root / "configs" / "permissions.yaml")["roles"]
    assert {role: sorted(actions) for role, actions in shipped.items()} == \
        {role: sorted(actions) for role, actions in auth.DEFAULT_PERMISSIONS.items()}
