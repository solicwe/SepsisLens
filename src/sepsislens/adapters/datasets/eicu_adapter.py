"""eICU Collaborative Research Database adapter (works on the open-access eICU-CRD Demo).

eICU (Pollard 2018) holds ICU stays from many US hospitals; times are minutes from ICU admission
("offsets"). This adapter turns one ICU stay into the canonical hourly frame (hour h covers offsets
[60(h-1), 60h)) and, for evaluation only, builds Sepsis-3 label inputs.

Sources (names from the release; mapping in configs/datasets/eicu_demo.yaml):
  vital signs   vitalPeriodic (5-minute: HR, SpO2 'sao2', RR, temperature, invasive BP, EtCO2) and
                vitalAperiodic (non-invasive BP); nurseCharting 'Temperature (C)' and 'GCS Total'
  FiO2          respiratoryCharting ('FiO2', 'FIO2 (%)', 'O2 Percentage') and lab 'FiO2'; values > 1 are %
  labs          lab (labname -> canonical variable; US conventional units, as PhysioNet 2019)
  static        patient: age ('> 89' -> 90), gender, unittype (MICU -> Unit1, SICU -> Unit2, other units
                unknown), hospitaladmitoffset -> HospAdmTime (hours, negative = before the ICU)
  labels        antibiotics: medication (name match, not cancelled) and treatment '...antibacterials...';
                cultures: microLab and treatment '...|cultures|...'; vasopressors: infusiondrug
                (mcg/kg/min, mcg/min / weight, mg/hr; other units = dose unknown); ventilation:
                respiratoryCharting ventilator settings (carried 8 h); urine: intakeOutput output rows
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from sepsislens.domain.variables import MODEL_FEATURES

from . import units
from .base_adapter import DatasetAdapter, DatasetError, PatientRef, ValidationReport, fill_static, hourly_from_events, to_canonical

EPOCH = pd.Timestamp("2000-01-01")
VENT_LABELS = {"Tidal Volume (set)", "Vent Rate", "PEEP", "Pressure Support", "Mean Airway Pressure",
               "Peak Insp. Pressure", "Plateau Pressure", "Pressure Control", "Exhaled TV (machine)"}
CULTURE_TREATMENT = re.compile(r"\|cultures(?:\||$)")


class EICUAdapter(DatasetAdapter):
    name = "eicu"

    def __init__(self, config: Mapping, project_root: Path = Path(".")):
        self.config = dict(config)
        root = Path(self.config.get("root", ""))
        self.root = root if root.is_absolute() else Path(project_root) / root
        self.project_root = Path(project_root)
        self.site = str(self.config.get("site", "EICU"))
        self.aggregate = self.config.get("aggregate", "last")
        self.max_hours = int(self.config.get("max_hours", 336))
        self.labs = {name: [str(n) for n in names] for name, names in self.config.get("labs", {}).items()}
        self.lab_units = dict(self.config.get("lab_units", {}))
        self.unit_flags = dict(self.config.get("care_units", {}))
        self._cache: dict = {}
        self._groups: dict = {}
        self.reports: dict[str, ValidationReport] = {}

    @classmethod
    def from_config(cls, config: Mapping, project_root: Path) -> "EICUAdapter":
        return cls(config, project_root)

    # ------------------------------------------------------------------ tables
    def _table(self, name: str, columns=None) -> pd.DataFrame:
        if name not in self._cache:
            path = next((self.root / f"{name}{s}" for s in (".csv.gz", ".csv") if (self.root / f"{name}{s}").is_file()), None)
            if path is None:
                raise FileNotFoundError(f"eICU table not found: {self.root / name}.csv[.gz]")
            self._cache[name] = pd.read_csv(path, usecols=columns, low_memory=False)
        return self._cache[name]

    def _of(self, name: str, stay: int, columns=None) -> pd.DataFrame:
        """Rows of one ICU stay (tables are grouped once, then looked up per stay)."""
        if name not in self._groups:
            self._groups[name] = {k: g for k, g in self._table(name, columns).groupby("patientunitstayid")}
        return self._groups[name].get(stay, self._table(name, columns).iloc[0:0])

    def _patients(self) -> pd.DataFrame:
        return self._table("patient").sort_values("patientunitstayid")

    def _stay(self, ref: PatientRef):
        patients = self._patients()
        row = patients[patients["patientunitstayid"].astype(str) == ref.patient_id]
        if row.empty:
            raise FileNotFoundError(f"No ICU stay {ref.patient_id}")
        return row.iloc[0]

    # ------------------------------------------------------------------ port
    def sites(self) -> tuple[str, ...]:
        return (self.site,)

    def list_patients(self, site: Optional[str] = None, limit: Optional[int] = None) -> list[PatientRef]:
        patients = self._patients()
        adults = patients[pd.to_numeric(patients["age"].replace("> 89", "90"), errors="coerce") >= 18]
        ids = [str(i) for i in adults["patientunitstayid"]]
        return [PatientRef(i, self.site) for i in (ids if limit is None else ids[:limit])]

    def _window(self, frame: pd.DataFrame, offset: str, stay) -> pd.DataFrame:
        end = min(float(stay["unitdischargeoffset"]), 60.0 * self.max_hours)
        return frame[(frame[offset] >= 0) & (frame[offset] < end)]

    @staticmethod
    def _events(frame: pd.DataFrame, offset: str, mapping: Mapping[str, str]) -> list[pd.DataFrame]:
        parts = []
        for column, name in mapping.items():
            values = pd.to_numeric(frame[column], errors="coerce")
            keep = values.notna()
            if keep.any():
                parts.append(pd.DataFrame({"time": EPOCH + pd.to_timedelta(frame.loc[keep, offset], unit="m"),
                                           "variable": name, "value": values[keep]}))
        return parts

    def load_patient(self, ref: PatientRef) -> pd.DataFrame:
        stay = self._stay(ref)
        sid = int(stay["patientunitstayid"])
        parts = []
        vp = self._window(self._of("vitalPeriodic", sid), "observationoffset", stay)
        parts += self._events(vp, "observationoffset", {"heartrate": "HR", "sao2": "O2Sat", "respiration": "Resp",
                                                        "temperature": "Temp", "systemicsystolic": "SBP",
                                                        "systemicdiastolic": "DBP", "systemicmean": "MAP", "etco2": "EtCO2"})
        va = self._window(self._of("vitalAperiodic", sid), "observationoffset", stay)
        parts += self._events(va, "observationoffset", {"noninvasivesystolic": "SBP", "noninvasivediastolic": "DBP",
                                                        "noninvasivemean": "MAP"})
        nc = self._window(self._of("nurseCharting", sid), "nursingchartoffset", stay)
        temp = nc[nc["nursingchartcelltypevalname"] == "Temperature (C)"]
        parts += self._events(temp.assign(v=temp["nursingchartvalue"]), "nursingchartoffset", {"v": "Temp"})
        gcs = nc[nc["nursingchartcelltypevalname"] == "GCS Total"]
        parts += self._events(gcs.assign(v=gcs["nursingchartvalue"]), "nursingchartoffset", {"v": "GCS"})
        rc = self._window(self._of("respiratoryCharting", sid), "respchartoffset", stay)
        fio2 = rc[rc["respchartvaluelabel"].isin(["FiO2", "FIO2 (%)", "O2 Percentage"])]
        values = pd.to_numeric(fio2["respchartvalue"].astype(str).str.rstrip("%"), errors="coerce")
        parts += self._events(fio2.assign(v=np.where(values > 1, values / 100.0, values)), "respchartoffset", {"v": "FiO2"})
        lab = self._window(self._of("lab", sid), "labresultoffset", stay)
        for name, labnames in self.labs.items():
            rows = lab[lab["labname"].isin(labnames)]
            if rows.empty:
                continue
            values = pd.to_numeric(rows["labresult"], errors="coerce")
            if name == "FiO2":
                values = np.where(values > 1, values / 100.0, values)
            else:
                values = units.convert(name, values, self.lab_units.get(name, ""))
            parts += self._events(rows.assign(v=values), "labresultoffset", {"v": name})
        parts = [p for p in parts if len(p)]
        if not parts:
            raise DatasetError(f"ICU stay {ref.patient_id} has no mapped measurements")
        events = pd.concat(parts, ignore_index=True)
        hourly = hourly_from_events(events, start=EPOCH, aggregate=self.aggregate)
        hourly = fill_static(hourly, self._static(stay))
        for name in MODEL_FEATURES:
            if name not in hourly.columns:
                hourly[name] = np.nan
        report = ValidationReport()
        frame = to_canonical(hourly, reject_implausible=True, report=report)
        self.reports[ref.patient_id] = report
        return frame

    def _static(self, stay) -> dict:
        age = pd.to_numeric(str(stay["age"]).replace("> 89", "90"), errors="coerce")
        values = {"Age": float(age) if pd.notna(age) else np.nan,
                  "Gender": {"Male": 1.0, "Female": 0.0}.get(str(stay["gender"]), np.nan),
                  "HospAdmTime": float(stay["hospitaladmitoffset"]) / 60.0}
        unit = str(stay["unittype"])
        flagged = {name: any(k.lower() == unit.lower() for k in keys) for name, keys in self.unit_flags.items()}
        if any(flagged.values()):
            values.update({name: 1.0 if hit else 0.0 for name, hit in flagged.items()})
        return values

    def describe(self) -> dict:
        return dict(adapter=self.name, root=str(self.root), site=self.site, labs=sorted(self.labs))

    # ------------------------------------------------------------------ Sepsis-3 labels (evaluation only)
    def culture_charting_stays(self, min_share: float = 0.10) -> set[str]:
        """Stay ids from hospitals where at least `min_share` of stays have a culture record.

        Many eICU hospitals never use the microbiology or treatment modules, so Sepsis-3 suspicion
        of infection can never be found there and their septic patients are labelled 0. This set is
        the sensitivity cohort; the 10 % share was fixed before any model was scored on eICU."""
        patients = self._patients()[["patientunitstayid", "hospitalid"]]
        treatment = self._table("treatment")
        text = treatment["treatmentstring"].astype(str).str.lower()
        cultured = set(self._table("microLab")["patientunitstayid"]) | \
            set(treatment.loc[text.str.contains(CULTURE_TREATMENT), "patientunitstayid"])
        share = patients["patientunitstayid"].isin(cultured).groupby(patients["hospitalid"]).mean()
        keep = patients[patients["hospitalid"].isin(share[share >= min_share].index)]
        return {str(i) for i in keep["patientunitstayid"]}

    def label_inputs(self, ref: PatientRef, frame: Optional[pd.DataFrame] = None):
        from sepsislens.ml.training import sepsis3
        from .antibiotics import AntibioticMatcher
        stay = self._stay(ref)
        sid = int(stay["patientunitstayid"])
        frame = self.load_patient(ref) if frame is None else frame
        hours = frame["ICULOS"]

        def icu_hour(offsets):
            return (np.floor(pd.to_numeric(offsets, errors="coerce") / 60.0) + 1).astype(float)

        matcher = AntibioticMatcher.load(self.project_root / "configs" / "datasets")
        med = self._of("medication", sid)
        med = med[(med["drugordercancelled"].astype(str) != "Yes")
                  & matcher.matches(med["drugname"], med["routeadmin"])]
        treatment = self._of("treatment", sid)
        text = treatment["treatmentstring"].astype(str).str.lower()
        abx_hours = icu_hour(med["drugstartoffset"]).tolist() + icu_hour(treatment.loc[text.str.contains("antibacterial"),
                                                                                        "treatmentoffset"]).tolist()
        culture_hours = icu_hour(self._of("microLab", sid)["culturetakenoffset"]).tolist() + \
            icu_hour(treatment.loc[text.str.contains(CULTURE_TREATMENT), "treatmentoffset"]).tolist()
        weight = pd.to_numeric(stay.get("admissionweight"), errors="coerce")
        drips = self._of("infusiondrug", sid)
        vaso = pd.DataFrame(index=hours)
        names = drips["drugname"].astype(str).str.lower()
        for drug, mask in (("norepinephrine", names.str.contains("norepinephrine")),
                           ("epinephrine", names.str.contains("epinephrine") & ~names.str.contains("norepinephrine")),
                           ("dopamine", names.str.contains("dopamine")), ("dobutamine", names.str.contains("dobutamine"))):
            rows = drips[mask]
            if rows.empty:
                continue
            rate = pd.to_numeric(rows["drugrate"], errors="coerce")
            w = pd.to_numeric(rows["patientweight"], errors="coerce").fillna(weight)
            label = rows["drugname"].astype(str).str.lower()
            dose = np.where(label.str.contains(r"mcg/kg/min"), rate,
                            np.where(label.str.contains(r"\(mcg/min\)"), rate / w,
                                     np.where(label.str.contains(r"\(mg/hr\)"), rate * 1000 / 60 / w, -1.0)))
            dose = np.where(np.isnan(dose), -1.0, dose)
            given = rate.fillna(1) > 0                                   # a charted rate of 0 means stopped
            per_hour = pd.Series(dose[given.to_numpy()], index=icu_hour(rows.loc[given, "infusionoffset"]).to_numpy())
            per_hour = per_hour.groupby(level=0).max()
            vaso[drug] = hours.map(per_hour).to_numpy()
        rc = self._of("respiratoryCharting", sid)
        vent_hours = set(icu_hour(rc.loc[rc["respchartvaluelabel"].isin(VENT_LABELS), "respchartoffset"]).dropna().astype(int))
        ventilated = pd.Series([h in vent_hours for h in hours], index=hours).astype(float)
        ventilated = ventilated.replace(0, np.nan).ffill(limit=8).fillna(0).astype(bool)
        io = self._of("intakeOutput", sid)
        is_urine = io["celllabel"].astype(str).str.lower().str.contains("urine") & \
            io["cellpath"].astype(str).str.lower().str.contains("output") & \
            ~io["celllabel"].astype(str).str.lower().str.contains("count|occurrence|stool")
        urine_rows = io[is_urine]
        per_hour = pd.to_numeric(urine_rows["cellvaluenumeric"], errors="coerce").groupby(
            icu_hour(urine_rows["intakeoutputoffset"]).to_numpy()).sum()
        urine = pd.Series(hours.map(per_hour).to_numpy(), index=hours)
        hourly = frame.reindex(columns=["ICULOS", "PaO2", "FiO2", "Platelets", "Bilirubin_total", "MAP", "GCS", "Creatinine"])
        return sepsis3.LabelInputs(hourly, ventilated, vaso, urine, abx_hours, culture_hours)

    def load_labels(self, ref: PatientRef) -> Optional[pd.Series]:
        from sepsislens.ml.training import sepsis3
        frame = self.load_patient(ref)
        label, _ = sepsis3.label_stay(self.label_inputs(ref, frame))
        return pd.Series(label, index=frame.index, name="SepsisLabel")
