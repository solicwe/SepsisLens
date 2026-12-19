"""Start the SepsisLens monitor with everything loaded before the browser opens.

    python run_monitor.py                       same options as `streamlit run`, e.g.
    python run_monitor.py --server.port 8502

Loading Python libraries and verifying the model files takes several seconds on a cold
computer. Doing it here, before the server starts, means the first screen in the browser
appears in about a second instead of after a long black page.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    print("SepsisLens: กำลังโหลดโมเดลและตรวจ SHA-256 ของไฟล์โมเดล...", flush=True)
    start = time.perf_counter()
    from sepsislens.ui import app as monitor
    timings = monitor.warm()
    print(f"SepsisLens: พร้อมใช้งาน ({time.perf_counter() - start:.1f} วินาที, "
          f"โมเดล {len([k for k in timings if k.startswith('model')])} รุ่น)", flush=True)
    # Streamlit reads .streamlit/config.toml from the working directory. Without it the file watcher
    # would scan the 40,336 patient files and stall the first browser session.
    os.chdir(ROOT)
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(ROOT / "app.py"), *sys.argv[1:]]
    return cli.main()


if __name__ == "__main__":
    raise SystemExit(main())
