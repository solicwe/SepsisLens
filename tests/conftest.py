"""Shared fixtures. Tests never write inside the project tree."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sepsislens.adapters.datasets.base_adapter import PatientRef
from sepsislens.adapters.datasets.physionet2019_adapter import PhysioNet2019Adapter
from sepsislens.domain.variables import MODEL_FEATURES
from sepsislens.infrastructure.config import PROJECT_ROOT, load_app_config

HAS_PHYSIONET = (PROJECT_ROOT / "training_setA" / "p000001.psv").is_file()
needs_physionet = pytest.mark.skipif(not HAS_PHYSIONET, reason="PhysioNet PSV files are not present")


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def app_config():
    return load_app_config()


@pytest.fixture(scope="session")
def physionet(project_root):
    return PhysioNet2019Adapter(project_root)


@pytest.fixture(scope="session")
def predictor(app_config):
    from sepsislens.ml.registry import load_active_predictor
    return load_active_predictor(app_config)


def make_frame(hours: int = 6, **overrides) -> pd.DataFrame:
    """A small canonical frame: stable vitals, everything else missing."""
    data = {name: np.full(hours, np.nan) for name in MODEL_FEATURES}
    data.update(HR=np.full(hours, 80.0), O2Sat=np.full(hours, 97.0), Temp=np.full(hours, 36.9),
                SBP=np.full(hours, 122.0), MAP=np.full(hours, 85.0), DBP=np.full(hours, 66.0),
                Resp=np.full(hours, 16.0), Age=np.full(hours, 60.0), Gender=np.ones(hours),
                Unit1=np.ones(hours), Unit2=np.zeros(hours), HospAdmTime=np.full(hours, -1.0),
                ICULOS=np.arange(1, hours + 1, dtype=float))
    frame = pd.DataFrame(data)[list(MODEL_FEATURES)]
    for name, values in overrides.items():
        frame[name] = values
    return frame


class MemoryAdapter:
    """In-memory dataset adapter for engine and simulator tests."""
    name = "memory"

    def __init__(self, frames: dict):
        self.frames = {PatientRef(pid, site): frame for (site, pid), frame in frames.items()}

    def sites(self):
        return tuple(sorted({ref.site for ref in self.frames}))

    def list_patients(self, site=None, limit=None):
        refs = sorted((r for r in self.frames if site in (None, r.site)), key=lambda r: (r.site, r.patient_id))
        return refs if limit is None else refs[:limit]

    def load_patient(self, ref):
        if ref not in self.frames:
            raise FileNotFoundError(ref.patient_id)
        return self.frames[ref].copy()

    def load_labels(self, ref):
        return None

    def source_fingerprint(self, ref):
        from sepsislens.adapters.datasets.base_adapter import frame_sha256
        return frame_sha256(self.frames[ref])

    def has_patient(self, ref):
        return ref in self.frames

    def describe(self):
        return dict(adapter=self.name)


@pytest.fixture
def memory_adapter():
    return MemoryAdapter({("A", "p1"): make_frame(6), ("A", "p2"): make_frame(3),
                          ("B", "p3"): make_frame(8)})
