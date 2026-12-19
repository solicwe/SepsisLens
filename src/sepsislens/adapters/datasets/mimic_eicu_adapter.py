"""MIMIC-IV adapter (works on the open-access MIMIC-IV Clinical Database Demo).

Why it exists: PhysioNet 2019 has no GCS, urine output or PaO2. MIMIC-IV does, so it
is the open dataset on which Pillar 1 (neurological status) and renal SOFA can be
exercised with real data before Thai hospital data arrives.

Expected folder layout (as distributed by PhysioNet):
    <root>/icu/icustays.csv[.gz]  icu/chartevents.csv[.gz]  icu/outputevents.csv[.gz]
    <root>/hosp/patients.csv[.gz] hosp/admissions.csv[.gz]  hosp/labevents.csv[.gz]

Item IDs live in `configs/datasets/mimic_iv.yaml`, not in code. They follow the
MIT-LCP mimic-code concepts and MUST be checked against `d_items` / `d_labitems` of
the release in use: call `verify_item_labels()`.

eICU-CRD uses different tables (vitalPeriodic, lab, nurseCharting). It is not
implemented; map it by exporting to the long_csv shape of the Thai hospital adapter.

Labels (evaluation only): `load_labels` builds PhysioNet-2019-style Sepsis-3 labels with
`ml.training.sepsis3` from prescriptions (antibiotics), microbiologyevents (cultures), inputevents
(vasopressor doses), procedureevents (invasive ventilation) and outputevents (urine). The item IDs
for those are in the `labels:` section of the YAML and are checked like the others.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from sepsislens.domain.variables import CATALOGUE, MODEL_FEATURES

from . import units
from .base_adapter import (DatasetAdapter, DatasetError, PatientRef, ValidationReport, fill_static,
                           hourly_from_events, to_canonical)

GCS_PARTS = ("gcs_eye", "gcs_verbal", "gcs_motor")


def _table(root: Path, relative: str) -> Path:
    for suffix in ("", ".gz"):
        candidate = root / f"{relative}.csv{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"MIMIC-IV table not found: {root / relative}.csv[.gz]")


class MimicIVAdapter(DatasetAdapter):
    name = "mimic_iv"

    def __init__(self, config: Mapping, project_root: Path = Path(".")):
        self.config = dict(config)
        root = Path(self.config.get("root", ""))
        self.root = root if root.is_absolute() else Path(project_root) / root
        self.site = str(self.config.get("site", "MIMIC"))
        self.aggregate = self.config.get("aggregate", "last")
        self.chart_items = self._index(self.config.get("chartevents", {}))
        self.lab_items = self._index(self.config.get("labevents", {}))
        self.urine_items = {int(i) for i in self.config.get("urine_output_itemids", [])}
        self.weight_items = {int(i) for i in self.config.get("weight_itemids", [])}
        self.unit_flags = dict(self.config.get("care_units", {}))
        self.reports: dict[str, ValidationReport] = {}
        self._cache: dict = {}

    @classmethod
    def from_config(cls, config: Mapping, project_root: Path) -> "MimicIVAdapter":
        return cls(config, project_root)

    @staticmethod
    def _index(section: Mapping) -> dict[int, tuple[str, str]]:
        """itemid -> (variable, unit). A variable may list several specs with different units
        (MIMIC charts temperature in °C and in °F under different item IDs)."""
        index = {}
        for name, specs in section.items():
            if name not in CATALOGUE and name not in GCS_PARTS:
                raise DatasetError(f"{name} is not a canonical variable")
            for spec in (specs if isinstance(specs, list) else [specs]):
                for item in spec.get("itemids", []):
                    index[int(item)] = (name, spec.get("unit", ""))
        return index

    # ------------------------------------------------------------------ tables
    def _read(self, relative: str, columns: list[str], dates: list[str], items: Optional[set] = None) -> pd.DataFrame:
        key = (relative, tuple(columns))
        if key not in self._cache:
            frame = pd.read_csv(_table(self.root, relative), usecols=columns, parse_dates=dates, low_memory=False)
            if items is not None:
                frame = frame[frame["itemid"].isin(items)]
            self._cache[key] = frame
        return self._cache[key]

    def _stays(self) -> pd.DataFrame:
        return self._read("icu/icustays", ["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime"],
                          ["intime", "outtime"]).sort_values("stay_id")

    def verify_item_labels(self) -> pd.DataFrame:
        """Join configured item IDs to the release's own dictionaries for a human to review."""
        rows = []
        for relative, index in (("icu/d_items", self.chart_items), ("hosp/d_labitems", self.lab_items)):
            dictionary = pd.read_csv(_table(self.root, relative), usecols=["itemid", "label"])
            labels = dict(zip(dictionary.itemid, dictionary.label))
            rows += [dict(table=relative, itemid=item, mapped_to=name, label=labels.get(item, "NOT FOUND"))
                     for item, (name, _) in index.items()]
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ port
    def sites(self) -> tuple[str, ...]:
        return (self.site,)

    def list_patients(self, site: Optional[str] = None, limit: Optional[int] = None) -> list[PatientRef]:
        ids = [str(s) for s in self._stays()["stay_id"]]
        return [PatientRef(i, self.site) for i in (ids if limit is None else ids[:limit])]

    def load_patient(self, ref: PatientRef) -> pd.DataFrame:
        stays = self._stays()
        stay = stays[stays["stay_id"].astype(str) == ref.patient_id]
        if stay.empty:
            raise FileNotFoundError(f"No ICU stay {ref.patient_id}")
        stay = stay.iloc[0]
        intime, outtime = stay["intime"], stay["outtime"]

        chart = self._read("icu/chartevents", ["stay_id", "charttime", "itemid", "valuenum"], ["charttime"],
                           set(self.chart_items) | self.weight_items)
        chart = chart[chart["stay_id"] == stay["stay_id"]]
        labs = self._read("hosp/labevents", ["subject_id", "hadm_id", "charttime", "itemid", "valuenum"],
                          ["charttime"], set(self.lab_items))
        labs = labs[(labs["subject_id"] == stay["subject_id"]) & (labs["charttime"] >= intime)
                    & (labs["charttime"] <= outtime)]

        parts = []
        for source, index in ((chart, self.chart_items), (labs, self.lab_items)):
            for item, group in source[source["itemid"].isin(index)].groupby("itemid"):
                name, unit = index[int(item)]
                values = group["valuenum"] if name in GCS_PARTS else units.convert(name, group["valuenum"], unit)
                parts.append(pd.DataFrame({"time": group["charttime"], "variable": name, "value": values}))
        if not parts:
            raise DatasetError(f"ICU stay {ref.patient_id} has no mapped measurements")
        events = pd.concat(parts, ignore_index=True)

        weight = chart[chart["itemid"].isin(self.weight_items)]["valuenum"].dropna()
        weight_kg = float(weight.iloc[0]) if not weight.empty else None
        hourly = hourly_from_events(events, start=intime, aggregate=self.aggregate)
        if all(part in hourly.columns for part in GCS_PARTS):
            hourly["GCS"] = hourly[list(GCS_PARTS)].sum(axis=1, min_count=3)   # only when all three were charted
        hourly = hourly.drop(columns=[p for p in GCS_PARTS if p in hourly.columns])
        hourly = self._add_urine(hourly, stay, weight_kg)
        if weight_kg is not None:
            hourly["Weight"] = weight_kg

        hourly = fill_static(hourly, self._static(stay))
        for name in MODEL_FEATURES:
            if name not in hourly.columns:
                hourly[name] = np.nan
        report = ValidationReport()
        frame = to_canonical(hourly, reject_implausible=True, report=report)
        self.reports[ref.patient_id] = report
        return frame

    def _add_urine(self, hourly: pd.DataFrame, stay, weight_kg: Optional[float]) -> pd.DataFrame:
        if not self.urine_items or weight_kg is None:
            return hourly
        try:
            out = self._read("icu/outputevents", ["stay_id", "charttime", "itemid", "value"], ["charttime"],
                             self.urine_items)
        except FileNotFoundError:
            return hourly
        out = out[out["stay_id"] == stay["stay_id"]]
        if out.empty:
            return hourly
        hour = np.floor((out["charttime"] - stay["intime"]) / pd.Timedelta(hours=1)).astype(int) + 1
        per_hour = out.groupby(hour)["value"].sum() / weight_kg
        hourly["UrineOutput"] = hourly["ICULOS"].map(per_hour)
        return hourly

    def _static(self, stay) -> dict:
        values: dict = {}
        patients = self._read("hosp/patients", ["subject_id", "gender", "anchor_age"], [])
        row = patients[patients["subject_id"] == stay["subject_id"]]
        if not row.empty:
            values["Age"] = float(row.iloc[0]["anchor_age"])
            values["Gender"] = {"M": 1.0, "F": 0.0}.get(str(row.iloc[0]["gender"]))
        # PhysioNet 2019 codes a medical ICU as Unit1 and a surgical ICU as Unit2, never both, and
        # leaves other units missing. `care_units` lists the exact first_careunit names for each.
        unit = str(stay["first_careunit"]).strip().lower()
        hits = {name: any(unit == str(k).strip().lower() for k in self.unit_flags.get(name, []))
                for name in ("Unit1", "Unit2")}
        if any(hits.values()):
            values.update({name: 1.0 if hit else 0.0 for name, hit in hits.items()})
        try:
            admissions = self._read("hosp/admissions", ["hadm_id", "admittime"], ["admittime"])
            admit = admissions[admissions["hadm_id"] == stay["hadm_id"]]
            if not admit.empty:
                values["HospAdmTime"] = float((admit.iloc[0]["admittime"] - stay["intime"]) / pd.Timedelta(hours=1))
        except FileNotFoundError:
            pass
        return values

    # ------------------------------------------------------------------ Sepsis-3 labels (evaluation only)
    def label_inputs(self, ref: PatientRef, frame: Optional[pd.DataFrame] = None):
        from sepsislens.ml.training import sepsis3
        from .antibiotics import AntibioticMatcher
        spec = self.config.get("labels", {})
        stays = self._stays()
        stay = stays[stays["stay_id"].astype(str) == ref.patient_id].iloc[0]
        intime = stay["intime"]
        frame = self.load_patient(ref) if frame is None else frame
        hours = frame["ICULOS"]

        def icu_hour(times):
            return (np.floor((pd.to_datetime(times) - intime) / pd.Timedelta(hours=1)) + 1).astype(float)

        rx = self._read("hosp/prescriptions", ["subject_id", "hadm_id", "starttime", "drug", "route"], ["starttime"])
        rx = rx[(rx["hadm_id"] == stay["hadm_id"]) & AntibioticMatcher.load(self._config_dir()).matches(rx["drug"], rx["route"])]
        micro = self._read("hosp/microbiologyevents", ["subject_id", "hadm_id", "chartdate", "charttime"],
                           ["chartdate", "charttime"])
        micro = micro[micro["hadm_id"] == stay["hadm_id"]]
        culture_times = micro["charttime"].fillna(micro["chartdate"])
        drugs = {int(k): v for k, v in (spec.get("vasopressor_itemids") or {}).items()}
        inputs = self._read("icu/inputevents", ["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom"],
                            ["starttime", "endtime"], set(drugs))
        inputs = inputs[inputs["stay_id"] == stay["stay_id"]]
        vaso = pd.DataFrame(index=hours)
        for item, group in inputs.groupby("itemid"):
            name = drugs[int(item)]
            rates = pd.Series(np.nan, index=hours)
            for _, row in group.iterrows():
                dose = row["rate"] if str(row["rateuom"]).strip().lower() == "mcg/kg/min" else -1.0
                covered = (hours >= icu_hour([row["starttime"]])[0]) & (hours <= icu_hour([row["endtime"]])[0])
                rates[covered.to_numpy()] = np.fmax(rates[covered.to_numpy()].to_numpy(), dose)
            vaso[name] = rates
        vent_items = {int(i) for i in spec.get("ventilation_itemids", [])}
        procedures = self._read("icu/procedureevents", ["stay_id", "starttime", "endtime", "itemid"],
                                ["starttime", "endtime"], vent_items)
        procedures = procedures[procedures["stay_id"] == stay["stay_id"]]
        ventilated = pd.Series(False, index=hours)
        for _, row in procedures.iterrows():
            ventilated |= ((hours >= icu_hour([row["starttime"]])[0]) & (hours <= icu_hour([row["endtime"]])[0])).to_numpy()
        urine = pd.Series(np.nan, index=hours)
        if self.urine_items:
            out = self._read("icu/outputevents", ["stay_id", "charttime", "itemid", "value"], ["charttime"], self.urine_items)
            out = out[out["stay_id"] == stay["stay_id"]]
            if len(out):
                per_hour = out.groupby(icu_hour(out["charttime"]).to_numpy())["value"].sum()
                urine = pd.Series(hours.map(per_hour).to_numpy(), index=hours)
        hourly = frame.reindex(columns=["ICULOS", "PaO2", "FiO2", "Platelets", "Bilirubin_total", "MAP", "GCS", "Creatinine"])
        return sepsis3.LabelInputs(hourly, ventilated, vaso, urine, icu_hour(rx["starttime"]).tolist(),
                                   icu_hour(culture_times).tolist())

    def load_labels(self, ref: PatientRef) -> Optional[pd.Series]:
        if "labels" not in self.config:
            return None
        from sepsislens.ml.training import sepsis3
        frame = self.load_patient(ref)
        label, _ = sepsis3.label_stay(self.label_inputs(ref, frame))
        return pd.Series(label, index=frame.index, name="SepsisLabel")

    def _config_dir(self) -> Path:
        return Path(self.config.get("_config_dir", Path(__file__).resolve().parents[4] / "configs" / "datasets"))

    def describe(self) -> dict:
        return dict(adapter=self.name, root=str(self.root), site=self.site,
                    chart_variables=sorted({n for n, _ in self.chart_items.values()}),
                    lab_variables=sorted({n for n, _ in self.lab_items.values()}))
