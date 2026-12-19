"""YAML configuration loading. Hospital customisation never requires a code change."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

import yaml

from sepsislens.domain.alert_policy import AlertPolicy
from sepsislens.domain.thresholds import ClinicalThresholds

from .auth import DEFAULT_PERMISSIONS, AuthError, Permissions

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ENV = "SEPSISLENS_CONFIG"


class ConfigError(ValueError):
    pass


def load_yaml(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return data


@dataclass(frozen=True)
class AppConfig:
    root: Path
    config_dir: Path
    hospital_name: str
    ward: str
    dataset: Mapping
    model: Mapping
    thresholds: ClinicalThresholds
    alert_policy: AlertPolicy
    freshness: Mapping
    workup: Mapping
    false_alarm_budget: float
    strict_margin: float
    demo_roster: tuple
    database_dir: Path
    bed_counts: tuple
    default_beds: int
    seconds_per_hour: float
    raw: Mapping = field(default_factory=dict, repr=False)
    auth_mode: str = "demo"                       # demo | local
    user_db: Optional[Path] = None
    session_hours: float = 12.0
    permissions: Optional[Permissions] = None
    source: str = "replay"                        # replay | live
    live: Mapping = field(default_factory=dict)
    antibiogram: Mapping = field(default_factory=dict)

    @property
    def default_database(self) -> Path:
        return self.database_dir / "sepsislens-monitor.db"


def load_app_config(root: Optional[Path] = None, path: Optional[Path] = None) -> AppConfig:
    root = Path(root) if root else PROJECT_ROOT
    path = Path(path or os.environ.get(CONFIG_ENV) or root / "configs" / "app.yaml")
    config_dir = path.parent
    app = load_yaml(path)
    try:
        policy_file = load_yaml(config_dir / app["alert_policy"])
        thresholds = ClinicalThresholds.from_mapping(
            load_yaml(config_dir / app["clinical_thresholds"]).get("thresholds", {}))
        policy = AlertPolicy.from_mapping(policy_file.get("tiers"))
        simulation = app.get("simulation", {})
        bed_counts = tuple(int(n) for n in simulation.get("bed_counts", (4, 8, 12, 20)))
        default_beds = int(simulation.get("default_beds", bed_counts[-1]))
        if default_beds not in bed_counts:
            raise ConfigError("simulation.default_beds must be one of simulation.bed_counts")
        database_dir = Path(app.get("database_dir", "simulation_runs"))
        database_dir = database_dir if database_dir.is_absolute() else root / database_dir
        auth = dict(app.get("auth") or {})
        auth_mode = str(auth.get("mode", "demo"))
        if auth_mode not in ("demo", "local"):
            raise ConfigError("auth.mode must be demo or local")
        user_db = Path(auth.get("user_db", "users.db"))
        permissions_file = config_dir / auth.get("permissions", "permissions.yaml")
        if permissions_file.is_file() or "permissions" in auth:
            permissions = Permissions(load_yaml(permissions_file).get("roles", {}))
        else:
            permissions = Permissions(DEFAULT_PERMISSIONS)
        source = str(app.get("source", "replay"))
        if source not in ("replay", "live"):
            raise ConfigError("source must be replay or live")
        live = dict(app.get("live") or {})
        antibiogram_file = app.get("antibiogram")
        antibiogram = load_yaml(config_dir / antibiogram_file) if antibiogram_file else {}
        return AppConfig(
            root=root, config_dir=config_dir,
            hospital_name=str(app.get("hospital_name", "ICU")), ward=str(app.get("ward", "ICU-1")),
            dataset=load_yaml(config_dir / app["dataset"]), model=load_yaml(config_dir / app["model"]),
            thresholds=thresholds, alert_policy=policy,
            freshness=policy_file.get("freshness", {}), workup=policy_file.get("workup", {}),
            false_alarm_budget=float(policy_file.get("false_alarm_budget", {})
                                     .get("events_per_100_negative_patient_hours", 0.5)),
            strict_margin=float(policy_file.get("false_alarm_budget", {}).get("strict_margin", 0.10)),
            demo_roster=tuple(dict(item) for item in simulation.get("demo_roster", [])),
            database_dir=database_dir,
            bed_counts=bed_counts, default_beds=default_beds,
            seconds_per_hour=float(simulation.get("seconds_per_hour", 2.0)), raw=app,
            auth_mode=auth_mode, user_db=user_db if user_db.is_absolute() else database_dir / user_db,
            session_hours=float(auth.get("session_hours", 12)), permissions=permissions,
            source=source, live=live, antibiogram=antibiogram)
    except KeyError as exc:
        raise ConfigError(f"{path} is missing required key {exc}") from exc
    except AuthError as exc:
        raise ConfigError(f"Invalid permissions: {exc}") from exc
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"Invalid configuration: {exc}") from exc


def load_dataset_adapter(dataset_config: str | Path | Mapping, root: Optional[Path] = None):
    """Build a dataset adapter from a config mapping or a path relative to `configs/`."""
    from sepsislens.adapters.datasets import build_adapter
    root = Path(root) if root else PROJECT_ROOT
    if not isinstance(dataset_config, Mapping):
        candidate = Path(dataset_config)
        dataset_config = load_yaml(candidate if candidate.is_absolute() else root / "configs" / candidate)
    return build_adapter(dataset_config, root)
