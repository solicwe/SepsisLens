"""Every hazard in docs/HAZARD_LOG.md names evidence that exists."""
import importlib.util

from sepsislens.infrastructure.config import PROJECT_ROOT


def test_every_hazard_control_points_to_an_existing_test_or_file():
    spec = importlib.util.spec_from_file_location("traceability", PROJECT_ROOT / "scripts" / "traceability.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table, missing = module.check()
    assert len({row["id"] for row in table}) >= 22 and missing == []
