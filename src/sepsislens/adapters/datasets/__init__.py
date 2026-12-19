"""Dataset adapters. `build_adapter` is the single factory the application uses."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from .base_adapter import DatasetAdapter, DatasetError, PatientRef
from .mimic_eicu_adapter import MimicIVAdapter
from .physionet2019_adapter import PhysioNet2019Adapter
from .thai_hospital_adapter import ThaiHospitalAdapter
from .eicu_adapter import EICUAdapter

ADAPTERS = {
    PhysioNet2019Adapter.name: PhysioNet2019Adapter,
    ThaiHospitalAdapter.name: ThaiHospitalAdapter,
    MimicIVAdapter.name: MimicIVAdapter,
    EICUAdapter.name: EICUAdapter,
}


def build_adapter(config: Mapping, project_root: Path) -> DatasetAdapter:
    kind = config.get("adapter")
    if kind not in ADAPTERS:
        raise DatasetError(f"Unknown dataset adapter {kind!r}; available: {sorted(ADAPTERS)}")
    return ADAPTERS[kind].from_config(config, Path(project_root))


__all__ = ["ADAPTERS", "DatasetAdapter", "DatasetError", "PatientRef", "build_adapter"]
