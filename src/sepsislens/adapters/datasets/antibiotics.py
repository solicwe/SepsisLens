"""Find systemic antibacterial orders by name (for Sepsis-3 suspicion-of-infection labels)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml


class AntibioticMatcher:
    _cache: dict = {}

    def __init__(self, names, exclude_routes, exclude_words):
        self.pattern = re.compile("|".join(re.escape(n.lower()) for n in names))
        self.routes = {r.upper() for r in exclude_routes}
        self.words = re.compile("|".join(re.escape(w.lower()) for w in exclude_words)) if exclude_words else None

    @classmethod
    def load(cls, config_dir: Path) -> "AntibioticMatcher":
        path = Path(config_dir) / "antibiotic_names.yaml"
        if path not in cls._cache:
            spec = yaml.safe_load(path.read_text(encoding="utf-8"))
            cls._cache[path] = cls(spec["names"], spec.get("exclude_routes", []), spec.get("exclude_words", []))
        return cls._cache[path]

    def matches(self, drugs: pd.Series, routes: pd.Series | None = None) -> pd.Series:
        text = drugs.fillna("").astype(str).str.lower()
        hit = text.str.contains(self.pattern)
        if self.words is not None:
            hit &= ~text.str.contains(self.words)
        if routes is not None:
            hit &= ~routes.fillna("").astype(str).str.upper().str.strip().isin(self.routes)
        return hit
