"""Fill the live inbox with demo patients, timed against the real clock (no hospital needed).

    python scripts/make_live_demo.py                 # 4 demo-roster patients, admitted 8-14 h ago
    python scripts/make_live_demo.py --follow        # keep writing each new hour as it ends
    python scripts/make_live_demo.py --clear         # empty the inbox first

Writes FHIR R4 bundles (Observations with LOINC codes and UCUM units, Patient, Encounter, and a
MedicationAdministration / Specimen pair for the first patient) into the inbox named by
configs/datasets/live_inbox.yaml. Set `source: live` in configs/app.yaml to watch them arrive.
Only hours whose measurement time has passed are written: the inbox never holds the future.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sepsislens.adapters.datasets import build_adapter  # noqa: E402
from sepsislens.adapters.datasets.base_adapter import PatientRef  # noqa: E402
from sepsislens.infrastructure import demo_feed  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_yaml  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patients", type=int, default=4)
    parser.add_argument("--hours-ago", type=float, default=14.0, help="ICU admission of the first patient")
    parser.add_argument("--follow", action="store_true", help="keep writing new hours every minute")
    parser.add_argument("--clear", action="store_true", help="delete *.json / *.hl7 in the inbox first")
    args = parser.parse_args(argv)
    config = load_app_config()
    live = load_yaml(config.config_dir / config.live.get("dataset", "datasets/live_inbox.yaml"))
    inbox = (config.root / live["path"]).parent
    if args.clear and inbox.is_dir():
        for path in list(inbox.glob("*.json")) + list(inbox.glob("*.hl7")):
            path.unlink()
    source = build_adapter(config.dataset, config.root)
    loinc = demo_feed.loinc_of(live["codes"])
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    plan = []
    for index, entry in enumerate(config.demo_roster[: args.patients]):
        frame = source.load_patient(PatientRef(entry["patient_id"], entry["site"]))
        admit = (now - timedelta(hours=args.hours_ago - 2 * index)).replace(second=0, microsecond=0)
        care = []
        if index == 0:                                     # show feed care events on bed 01
            care = [("culture", admit + timedelta(hours=6, minutes=35), None, "600-7"),
                    ("antibiotic", admit + timedelta(hours=6, minutes=50), None, "J01DD04"),
                    ("fluid", admit + timedelta(hours=7, minutes=5), 1000, "B05BB01")]
        plan.append((f"DEMO-{entry['patient_id']}", frame, admit, care))
    while True:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        written = sum(demo_feed.write_patient(inbox, pid, frame, admit, now, loinc, care=care)
                      for pid, frame, admit, care in plan)
        print(f"{now:%H:%M:%S} UTC  wrote {written} hour file(s) into {inbox}", flush=True)
        if not args.follow:
            return 0
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
