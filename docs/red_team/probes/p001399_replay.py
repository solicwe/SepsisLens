"""Re-run red-team finding B3 on the V3 engine: one test-split record.

    python docs/red_team/probes/p001399_replay.py

Admits p001399 alone on a scratch database with the shipped v2 model, ticks "suspected infection"
and weight 70 kg at ICU hour 4 (as the audit did), and prints, hour by hour to hour 17, the tier
and every fluid / vasopressor step the screen would show. Before V3 the screen printed
"30 mL/kg ≈ 2,100 mL" at hours 4, 7, 12, 13, 14, 15, 16 and 17.
"""
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from sepsislens.cdss.treatment_recommender import recommend_treatment  # noqa: E402
from sepsislens.domain.bedside import BedsideAssessment  # noqa: E402
from sepsislens.infrastructure.config import load_app_config  # noqa: E402
from sepsislens.infrastructure.simulator import open_simulator, patient_spec  # noqa: E402

config = load_app_config()
work = Path(tempfile.mkdtemp())
sim = open_simulator(config, work / "replay.db", bed_count=1, new_session=True)
spec = patient_spec(sim.adapter, "A", "p001399", "01")
sim.close()
from sepsislens.adapters.datasets import build_adapter  # noqa: E402
from sepsislens.infrastructure.engine import SepsisEngine  # noqa: E402
from sepsislens.infrastructure.simulator import ReplaySimulator  # noqa: E402
from sepsislens.ml.registry import load_active_predictor  # noqa: E402

engine = SepsisEngine(work / "p1399.db", load_active_predictor(config), thresholds=config.thresholds,
                      policy=config.alert_policy)
sim = ReplaySimulator(engine, build_adapter(config.dataset, config.root), [spec])
admission = sim.snapshot()["beds"][0]["admission_id"]
seen = Counter()
for _ in range(17):
    sim.advance()
    hour = sim.snapshot()["beds"][0]["current_icu_hour"]
    if hour == 4:
        sim.record_bedside("p001399", BedsideAssessment(suspected_infection=True, weight_kg=70),
                           admission_id=admission, actor="red team")
    view = sim.patient_view("p001399")
    plan = recommend_treatment(view["assessment"])
    steps = [s for s in plan.steps if s.code.startswith(("fluid", "vasopressor", "confirm"))]
    printed_volume = any("2,100" in s.detail_th or "2,100" in s.title_th for s in steps)
    seen["hours with a printed 2,100 mL bolus"] += printed_volume
    print(f"h{hour:>2} {view['assessment'].tier.tier.name:<8} " + " | ".join(f"{s.code}: {s.title_th[:60]}" for s in steps))
sim.close()
print(dict(seen))
