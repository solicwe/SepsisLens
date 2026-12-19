"""Score the live inbox without a screen (run as a service next to the interface engine).

    python scripts/live_feed.py --once        # one poll, print what happened
    python scripts/live_feed.py               # poll every live.refresh_seconds until stopped

Alerts are raised and stored even when nobody has the monitor open; the screen shows them when
it is opened. Uses the same database as the monitor in `source: live` mode.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sepsislens.adapters.datasets import build_adapter  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_yaml  # noqa: E402
from sepsislens.infrastructure.engine import SepsisEngine  # noqa: E402
from sepsislens.infrastructure.live import LiveWard  # noqa: E402
from sepsislens.infrastructure.simulator import ward_policy  # noqa: E402
from sepsislens.ml.registry import load_predictor  # noqa: E402


def poll_once(config, predictor) -> dict:
    dataset = load_yaml(config.config_dir / config.live.get("dataset", "datasets/live_inbox.yaml"))
    dataset = dict(dataset, path=str(config.root / dataset["path"]))
    silent = bool(config.live.get("silent", False))
    engine = SepsisEngine(config.database_dir / config.live.get("database", "sepsislens-live.db"), predictor,
                          thresholds=config.thresholds, policy=ward_policy(config.alert_policy, silent))
    ward = LiveWard(engine, build_adapter(dataset, config.root), ward=config.ward, silent=silent,
                    close_after_minutes=float(config.live.get("close_after_minutes", 60)))
    try:
        return ward.poll()
    finally:
        ward.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    config = load_app_config()
    predictor = load_predictor(config.model, config.root)
    while True:
        try:
            report = poll_once(config, predictor)
            print(time.strftime("%H:%M:%S"), json.dumps(report, ensure_ascii=False), flush=True)
        except FileNotFoundError as exc:
            print(time.strftime("%H:%M:%S"), f"inbox empty: {exc}", flush=True)
        if args.once:
            return 0
        time.sleep(float(config.live.get("refresh_seconds", 30)))


if __name__ == "__main__":
    raise SystemExit(main())
