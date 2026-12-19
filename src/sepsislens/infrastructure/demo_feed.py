"""Write a FHIR R4 inbox from canonical hourly records, timed against the real clock.

For demonstrations and tests of the live mode without a hospital: each completed ICU hour of a
record becomes one Bundle file of Observations (LOINC codes from the live dataset YAML, UCUM
units), stamped 20 minutes into the hour. Only hours whose measurement time has passed are
written, so the inbox never contains the future. Care events (antimicrobial, fluid, culture) can
be added as MedicationAdministration / Specimen resources.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Optional

import pandas as pd

UCUM = {
    "HR": "/min", "Resp": "/min", "O2Sat": "%", "SaO2": "%", "Temp": "Cel", "SBP": "mm[Hg]", "DBP": "mm[Hg]",
    "MAP": "mm[Hg]", "PaCO2": "mm[Hg]", "PaO2": "mm[Hg]", "FiO2": "1", "GCS": "{score}", "WBC": "10*3/uL",
    "Platelets": "10*3/uL", "Hgb": "g/dL", "Hct": "%", "Creatinine": "mg/dL", "BUN": "mg/dL", "Lactate": "mmol/L",
    "Bilirubin_total": "mg/dL", "Bilirubin_direct": "mg/dL", "Glucose": "mg/dL", "Potassium": "mmol/L",
    "Chloride": "mmol/L", "HCO3": "mmol/L", "BaseExcess": "mmol/L", "Calcium": "mg/dL", "Magnesium": "mg/dL",
    "Phosphate": "mg/dL", "pH": "[pH]", "AST": "U/L", "Alkalinephos": "U/L", "PTT": "s", "Fibrinogen": "mg/dL",
    "TroponinI": "ng/mL",
}
MINUTE_IN_HOUR = 20


def _iso(moment: datetime) -> str:
    return moment.replace(microsecond=0).isoformat() + "Z"


def loinc_of(codes: Mapping) -> dict:
    """Canonical variable -> first configured code (from the dataset YAML `codes:`)."""
    return {name: str(spec["codes"][0]) for name, spec in codes.items() if spec.get("codes")}


def header_bundle(patient_id: str, admit: datetime, *, age: Optional[float], gender: Optional[float],
                  bed: Optional[str] = None) -> dict:
    entries = [{"resource": {"resourceType": "Patient", "id": patient_id,
                             **({"gender": "male" if gender == 1 else "female"} if gender in (0, 1) else {}),
                             **({"birthDate": (admit - timedelta(days=365.25 * age + 30)).date().isoformat()}
                                if age is not None and not math.isnan(age) else {})}},
               {"resource": {"resourceType": "Encounter", "id": f"enc-{patient_id}", "status": "in-progress",
                             "subject": {"reference": f"Patient/{patient_id}"}, "period": {"start": _iso(admit)},
                             **({"location": [{"location": {"display": bed}}]} if bed else {})}}]
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


def hour_bundle(patient_id: str, admit: datetime, hour: int, row: Mapping, loinc: Mapping) -> dict:
    when = _iso(admit + timedelta(hours=hour - 1, minutes=MINUTE_IN_HOUR))
    entries = []
    for name, code in loinc.items():
        value = row.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)) or name not in UCUM:
            continue
        entries.append({"resource": {
            "resourceType": "Observation", "id": f"{patient_id}-h{hour}-{name}", "status": "final",
            "subject": {"reference": f"Patient/{patient_id}"}, "effectiveDateTime": when,
            "code": {"coding": [{"system": "http://loinc.org", "code": code}]},
            "valueQuantity": {"value": float(value), "code": UCUM[name], "system": "http://unitsofmeasure.org"}}})
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


def care_bundle(patient_id: str, events: Iterable[tuple]) -> dict:
    """events: (kind, time, value_ml or None, code) with kind antibiotic | fluid | vasopressor | culture."""
    entries = []
    for index, (kind, when, value, code) in enumerate(events):
        rid = f"{patient_id}-care-{index}"
        if kind == "culture":
            entries.append({"resource": {"resourceType": "Specimen", "id": rid, "subject": {"reference": f"Patient/{patient_id}"},
                                         "type": {"coding": [{"system": "http://loinc.org", "code": code}]},
                                         "collection": {"collectedDateTime": _iso(when)}}})
            continue
        resource = {"resourceType": "MedicationAdministration", "id": rid, "status": "completed",
                    "subject": {"reference": f"Patient/{patient_id}"}, "effectiveDateTime": _iso(when),
                    "medicationCodeableConcept": {"coding": [{"system": "http://www.whocc.no/atc", "code": code}]}}
        if value is not None:
            resource["dosage"] = {"dose": {"value": float(value), "unit": "mL"}}
        entries.append({"resource": resource})
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


def write_patient(inbox: Path, patient_id: str, frame: pd.DataFrame, admit: datetime, now: datetime,
                  loinc: Mapping, *, bed: Optional[str] = None, care: Iterable[tuple] = ()) -> int:
    """Write the header and every hour whose measurement time is not after `now`. Returns hours written."""
    inbox = Path(inbox)
    inbox.mkdir(parents=True, exist_ok=True)
    first = frame.iloc[0]
    header = inbox / f"{patient_id}_h000.json"
    if not header.exists():
        header.write_text(json.dumps(header_bundle(patient_id, admit, age=first.get("Age"), gender=first.get("Gender"),
                                                   bed=bed)), encoding="utf-8")
    written = 0
    for _, row in frame.iterrows():
        hour = int(row["ICULOS"])
        if admit + timedelta(hours=hour - 1, minutes=MINUTE_IN_HOUR) > now:
            break
        path = inbox / f"{patient_id}_h{hour:03d}.json"
        if not path.exists():
            path.write_text(json.dumps(hour_bundle(patient_id, admit, hour, row.to_dict(), loinc)), encoding="utf-8")
            written += 1
    due = [event for event in care if event[1] <= now]
    if due:
        (inbox / f"{patient_id}_care.json").write_text(json.dumps(care_bundle(patient_id, due)), encoding="utf-8")
    return written
