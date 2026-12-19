"""Manage monitor accounts (auth mode "local").

    python scripts/manage_users.py add somchai --name "พว.สมชาย" --role nurse
    python scripts/manage_users.py list
    python scripts/manage_users.py password somchai
    python scripts/manage_users.py disable somchai        (enable to re-activate)

Passwords are read with getpass (never as a command-line argument, which would end up in the
shell history), or from standard input with --stdin for automated set-up. The store is the file
named by `auth.user_db` in configs/app.yaml.
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepsislens.infrastructure.auth import ROLES, AuthError, UserStore  # noqa: E402
from sepsislens.infrastructure.config import load_app_config  # noqa: E402


def read_password(stdin: bool) -> str:
    if stdin:
        return sys.stdin.readline().rstrip("\n")
    first = getpass.getpass("รหัสผ่านใหม่: ")
    if getpass.getpass("พิมพ์ซ้ำ: ") != first:
        raise AuthError("รหัสผ่านสองครั้งไม่ตรงกัน")
    return first


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, help="user store (default: auth.user_db of the app config)")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("username")
    add.add_argument("--name", required=True, help="name shown on screen and in the audit log")
    add.add_argument("--role", required=True, choices=ROLES)
    add.add_argument("--stdin", action="store_true", help="read the password from standard input")
    sub.add_parser("list")
    password = sub.add_parser("password")
    password.add_argument("username")
    password.add_argument("--stdin", action="store_true")
    for name in ("disable", "enable"):
        sub.add_parser(name).add_argument("username")
    args = parser.parse_args(argv)
    store = UserStore(args.db or load_app_config().user_db)
    try:
        if args.command == "add":
            user = store.add_user(args.username, args.name, args.role, read_password(args.stdin))
            print(f"เพิ่มผู้ใช้ {user.username} ({user.role}) แล้ว")
        elif args.command == "list":
            for row in store.users():
                state = "ใช้งาน" if row["active"] else "ปิดใช้"
                print(f"{row['username']:<20} {row['role']:<7} {state:<7} {row['display_name']}")
        elif args.command == "password":
            store.set_password(args.username, read_password(args.stdin))
            print("ตั้งรหัสผ่านใหม่แล้ว")
        else:
            store.set_active(args.username, args.command == "enable")
            print(f"{args.command} {args.username}")
    except AuthError as exc:
        print(f"ไม่สำเร็จ: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
