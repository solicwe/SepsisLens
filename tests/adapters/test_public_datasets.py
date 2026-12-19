"""MIMIC-IV demo and eICU-CRD demo adapters (skipped when the open demos are not downloaded)."""
import numpy as np
import pytest

from sepsislens.adapters.datasets.antibiotics import AntibioticMatcher
from sepsislens.infrastructure.config import PROJECT_ROOT, load_dataset_adapter

HAS_MIMIC = (PROJECT_ROOT / "data" / "mimic-iv-clinical-database-demo-2.2" / "hosp" / "prescriptions.csv.gz").is_file()
HAS_EICU = (PROJECT_ROOT / "data" / "eicu-crd-demo-2.0.1" / "patient.csv.gz").is_file()


def test_antibiotic_matcher_finds_systemic_antibacterials_only():
    import pandas as pd
    m = AntibioticMatcher.load(PROJECT_ROOT / "configs" / "datasets")
    drugs = pd.Series(["Vancomycin", "PIPERACILLIN-TAZOBACTAM", "Ceftriaxone", "Acetaminophen", "Erythromycin Ophth Oint",
                       "Bacitracin cream", "Ciprofloxacin"])
    routes = pd.Series(["IV", "IV", "IV", "PO", "OU", "TP", "OU"])
    assert m.matches(drugs, routes).tolist() == [True, True, True, False, False, False, False]


@pytest.mark.skipif(not HAS_MIMIC, reason="MIMIC-IV demo not downloaded")
def test_mimic_demo_frames_and_label_inputs():
    adapter = load_dataset_adapter("datasets/mimic_iv.yaml")
    labels = adapter.verify_item_labels()
    assert (labels["label"] != "NOT FOUND").all()
    ref = adapter.list_patients()[0]
    frame = adapter.load_patient(ref)
    inputs = adapter.label_inputs(ref, frame)
    assert len(inputs.hourly) == len(frame) and list(inputs.ventilated.index) == frame["ICULOS"].tolist()
    label = adapter.load_labels(ref)
    assert set(np.unique(label)) <= {0.0, 1.0} and len(label) == len(frame)


@pytest.mark.skipif(not HAS_EICU, reason="eICU-CRD demo not downloaded")
def test_eicu_demo_frames_use_canonical_units_and_hours():
    adapter = load_dataset_adapter("datasets/eicu_demo.yaml")
    refs = adapter.list_patients()
    assert len(refs) > 2000
    frame = adapter.load_patient(refs[0])
    assert frame["ICULOS"].iloc[0] == 1 and frame["ICULOS"].is_monotonic_increasing
    assert frame["HR"].dropna().between(20, 250).all() and frame["Temp"].dropna().between(30, 43).all()
    assert frame["HospAdmTime"].iloc[0] <= 0
    inputs = adapter.label_inputs(refs[0], frame)
    assert set(inputs.vasopressors.columns) <= {"norepinephrine", "epinephrine", "dopamine", "dobutamine"}


@pytest.mark.skipif(not HAS_EICU, reason="eICU-CRD demo not downloaded")
def test_eicu_culture_charting_hospitals_are_a_proper_subset():
    adapter = load_dataset_adapter("datasets/eicu_demo.yaml")
    every = {r.patient_id for r in adapter.list_patients()}
    charted = adapter.culture_charting_stays()
    assert 0 < len(charted & every) < len(every)
    assert adapter.culture_charting_stays(min_share=0.0) >= every   # share 0 keeps every hospital
