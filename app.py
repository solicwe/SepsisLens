"""SepsisLens Smart ICU Monitor: Streamlit entry point.

    streamlit run app.py

Research Prototype — Not for Clinical Use.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sepsislens.ui.app import render  # noqa: E402

render()
