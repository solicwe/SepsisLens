"""Download the open-access MIMIC-IV Clinical Database Demo (100 patients) from PhysioNet.

    python scripts/fetch_mimic_iv_demo.py            asks before downloading
    python scripts/fetch_mimic_iv_demo.py --yes      no prompt
    python scripts/fetch_mimic_iv_demo.py --check    only verify the item-ID mapping of an existing download

Source and licence: https://physionet.org/content/mimic-iv-demo/2.2/ (Open Data Commons
Open Database License v1.0). About 16 MB. Nothing is uploaded.

After the download the script prints every configured item ID next to the label the
release itself gives it. Read that table: an ID mapped to the wrong label would feed
the wrong measurement into the scores. The mapping lives in configs/datasets/mimic_iv.yaml.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BASE = "https://physionet.org/files/mimic-iv-demo/2.2/"
FILES = ["icu/icustays.csv.gz", "icu/chartevents.csv.gz", "icu/outputevents.csv.gz", "icu/d_items.csv.gz",
         "hosp/patients.csv.gz", "hosp/admissions.csv.gz", "hosp/labevents.csv.gz", "hosp/d_labitems.csv.gz"]
TARGET = ROOT / "data" / "mimic-iv-clinical-database-demo-2.2"


def download() -> None:
    for name in FILES:
        destination = TARGET / name
        if destination.is_file():
            print(f"have  {name}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch {name}")
        with urllib.request.urlopen(BASE + name, timeout=120) as response:
            destination.write_bytes(response.read())


def check() -> int:
    from sepsislens.infrastructure.config import load_dataset_adapter
    adapter = load_dataset_adapter("datasets/mimic_iv.yaml", ROOT)
    table = adapter.verify_item_labels()
    print(table.to_string(index=False))
    missing = table[table["label"] == "NOT FOUND"]
    print(f"\n{len(table)} item IDs configured, {len(missing)} not found in this release.")
    stays = adapter.list_patients()
    frame = adapter.load_patient(stays[0])
    print(f"{len(stays)} ICU stays. First stay {stays[0].patient_id}: {len(frame)} hours, "
          f"GCS charted in {int(frame['GCS'].notna().sum()) if 'GCS' in frame else 0} of them.")
    return 1 if len(missing) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yes", action="store_true", help="download without asking")
    parser.add_argument("--check", action="store_true", help="skip the download, only verify the mapping")
    args = parser.parse_args()
    if not args.check:
        if not args.yes:
            answer = input(f"Download MIMIC-IV demo (about 16 MB) from {BASE} into {TARGET}? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("Nothing downloaded.")
                return 0
        download()
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
