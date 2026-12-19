"""Export a ward database for a silent-mode (or any) evaluation study.

    python scripts/export_silent_study.py --db simulation_runs/sepsislens-live.db --out study_export/

Writes two CSV files and a column guide:
  admissions.csv  one row per admission: hours observed, first AI alert hour and number of AI alert
                  episodes (stored even when the AI was silent), first SIRS alert, first hour in the
                  CRITICAL tier, time zero and first antimicrobial / culture / vasopressor hours and
                  total fluid recorded by staff or the feed, acknowledgements and their reasons
  alerts.csv      one row per alert episode with its outcome (acknowledged with reason, expired, active)
  README.txt      what each column means and what the export cannot tell

The comparison the study needs (was the AI earlier than the team? were its alerts true?) also needs
the reference outcome from chart review by clinicians; that is outside the program. Patient
identifiers are exported as stored (admission numbers); keep the files on the approved machine.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sepsislens.infrastructure import database as db  # noqa: E402

GUIDE = """SepsisLens study export
admissions.csv
  session_id, patient_id, admission_id, ward, bed, model_id, silent  (1 = the AI was not shown to staff)
  hours_observed       ICU hours scored for this admission
  first_ai_alert_hour  first hour the AI score reached its threshold (stored also in silent mode)
  ai_alert_episodes    number of AI alert episodes (re-alerts after a closed alert count separately)
  first_sirs_hour      first hour SIRS >= 2 was met
  first_critical_hour  first hour the tier was CRITICAL by its own data (not a held hour)
  time_zero_hour, first_antibiotic_hour, first_culture_hour, first_vasopressor_hour, fluid_ml_total
                       from care events (staff entries and the hospital feed; voided entries excluded)
  acknowledgements     reasons given for acknowledged alerts, in order
alerts.csv
  one row per alert: kind (AI/SIRS), raised_hour, score, state (active/acknowledged/expired),
  ack_reason, ack_hour, ack_by, expired_hour, snooze_until_hour, silent
Not in the export: the reference outcome (chart review by clinicians) and anything about patients
never admitted to a monitored bed.
"""


def export(database: Path, out: Path) -> dict:
    con = db.connect(database)
    out.mkdir(parents=True, exist_ok=True)
    try:
        config = db.get_setting(con, "sim_config_v2") or {}
        silent = int(bool(config.get("silent", False)))
        stays = con.execute("""SELECT s.session_id, s.patient_id, s.admission_id, s.ward, s.bed, a.model_id
                               FROM simulator_stays s JOIN admissions a USING (patient_id, admission_id)
                               ORDER BY s.rowid""").fetchall()
        admissions = []
        for stay in stays:
            key = (stay["patient_id"], stay["admission_id"])
            one = lambda sql: con.execute(sql, key).fetchone()[0]  # noqa: E731
            critical = None
            for row in con.execute("""SELECT iculos, assessment_json FROM clinical_assessments WHERE patient_id=?
                                      AND admission_id=? AND tier='CRITICAL' ORDER BY iculos""", key):
                if not json.loads(row["assessment_json"]).get("tier", {}).get("held", False):
                    critical = row["iculos"]
                    break
            care = """SELECT MIN(hour_idx) FROM care_events e WHERE patient_id=? AND admission_id=? AND kind='{}'
                      AND NOT EXISTS (SELECT 1 FROM care_corrections c WHERE c.care_event_id=e.id)"""
            reasons = [r[0] for r in con.execute(
                "SELECT ack_reason FROM alerts WHERE patient_id=? AND admission_id=? AND state='acknowledged' ORDER BY id",
                key)]
            admissions.append(dict(
                session_id=stay["session_id"], patient_id=stay["patient_id"], admission_id=stay["admission_id"],
                ward=stay["ward"], bed=stay["bed"], model_id=stay["model_id"], silent=silent,
                hours_observed=one("SELECT COUNT(*) FROM observations WHERE patient_id=? AND admission_id=?"),
                first_ai_alert_hour=one("SELECT MIN(raised_iculos) FROM alerts WHERE patient_id=? AND admission_id=? AND kind='AI'"),
                ai_alert_episodes=one("SELECT COUNT(*) FROM alerts WHERE patient_id=? AND admission_id=? AND kind='AI'"),
                first_sirs_hour=one("SELECT MIN(raised_iculos) FROM alerts WHERE patient_id=? AND admission_id=? AND kind='SIRS'"),
                first_critical_hour=critical,
                time_zero_hour=one(care.format("time_zero")), first_antibiotic_hour=one(care.format("antibiotic")),
                first_culture_hour=one(care.format("culture")), first_vasopressor_hour=one(care.format("vasopressor")),
                fluid_ml_total=one("""SELECT COALESCE(SUM(value),0) FROM care_events e WHERE patient_id=? AND admission_id=?
                                      AND kind='fluid' AND NOT EXISTS (SELECT 1 FROM care_corrections c
                                      WHERE c.care_event_id=e.id)"""),
                acknowledgements=";".join(r or "" for r in reasons)))
        alerts = [dict(alert_id=r["id"], patient_id=r["patient_id"], admission_id=r["admission_id"], kind=r["kind"],
                       raised_hour=r["raised_iculos"], score=r["score"], state=r["state"], ack_reason=r["ack_reason"],
                       ack_hour=r["ack_iculos"], ack_by=r["ack_by"], expired_hour=r["expired_iculos"],
                       snooze_until_hour=r["snooze_until_iculos"],
                       silent=int(bool(json.loads(r["detail_json"] or "{}").get("silent", False))))
                  for r in con.execute("SELECT * FROM alerts ORDER BY id")]
    finally:
        con.close()
    for name, rows in (("admissions.csv", admissions), ("alerts.csv", alerts)):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as handle:
            if rows:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (out / "README.txt").write_text(GUIDE, encoding="utf-8")
    return dict(admissions=len(admissions), alerts=len(alerts), out=str(out))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("study_export"))
    args = parser.parse_args(argv)
    if not args.db.is_file():
        raise SystemExit(f"No database at {args.db}")
    print(json.dumps(export(args.db, args.out), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
