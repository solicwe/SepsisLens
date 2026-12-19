"""SepsisLens online demo: the same monitor on eleven public records bundled in demo_data/.

    streamlit run demo_app.py

Use this file as the main file when deploying to Streamlit Community Cloud.
Research Prototype: Not for Clinical Use.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("SEPSISLENS_CONFIG", str(ROOT / "configs" / "app.demo.yaml"))
sys.path.insert(0, str(ROOT / "src"))

from sepsislens.ui.app import render  # noqa: E402

render()
