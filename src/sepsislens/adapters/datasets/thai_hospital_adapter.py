"""Thai hospital adapter: plug a hospital export in by editing YAML only.

Supported source shapes (set `format` in the dataset YAML):

  wide_csv     one row per charting time, one column per measurement (typical HIS export)
  long_csv     one row per result: patient, time, item code, value, unit (typical LIS export)
  fhir_bundle  HL7 FHIR R4 Bundle JSON with Observation / Patient / Encounter resources
  hl7v2        HL7 v2.x files: ORU^R01 results (OBX), RAS^O17 administrations (RXA), PID/PV1
  auto         a folder of mixed files: *.json read as FHIR, *.hl7 / *.txt as HL7 v2 (live inbox)

Care events (V3): with `care_codes` in the YAML, FHIR MedicationAdministration / Procedure /
Specimen and HL7 RXA / OBR are turned into care events (antibiotic, vasopressor, fluid volume,
blood culture) for `load_care_events`. A unit the table does not know rejects that one value
(counted in `unit_rejections`); it is never replaced by a default unit.

What the adapter does for every shape:
  1. maps local column names or item codes (including LOINC) to canonical variables
  2. converts units (µmol/L, cells/µL, FiO2 %, °F ...) through `units.convert`
  3. converts Buddhist-era years (พ.ศ.) to the Gregorian calendar when `calendar: buddhist`
  4. bins results into ICU hours counted from the ICU admission time
  5. blanks physically impossible values and reports how many were rejected

Live HIS/LIS SQL views and bedside-monitor Wi-Fi gateways are not read directly:
export or stream them into one of the three shapes above (see
docs/THAI_DATASET_INTEGRATION_GUIDE.md). That keeps credentials and network code
out of the clinical core.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from sepsislens.domain.variables import CATALOGUE, MODEL_FEATURES, STATIC_FEATURES

from . import hl7v2, units
from .base_adapter import (HOUR, DatasetAdapter, DatasetError, PatientRef, ValidationReport,
                           fill_static, hourly_from_events, require_columns, to_canonical)

FORMATS = ("wide_csv", "long_csv", "fhir_bundle", "hl7v2", "auto")
CARE_KINDS = ("antibiotic", "vasopressor", "fluid", "culture")
VOLUME_ML = {"ml": 1.0, "l": 1000.0, "cc": 1.0}
_BE_YEAR = re.compile(r"(?<!\d)(2[4-9]\d{2})(?!\d)")       # 2400-2999: a Buddhist-era year


def buddhist_to_gregorian(text: str) -> str:
    """'10/11/2569 08:30' -> '10/11/2026 08:30'. Text without a B.E. year is unchanged."""
    return _BE_YEAR.sub(lambda m: str(int(m.group(1)) - 543), str(text), count=1)


def parse_times(series: pd.Series, *, calendar: str = "gregorian", fmt: Optional[str] = None,
                dayfirst: bool = True) -> pd.Series:
    if calendar not in ("gregorian", "buddhist"):
        raise DatasetError(f"Unknown calendar: {calendar}")
    text = series.astype("string")
    if calendar == "buddhist":
        text = text.map(lambda v: v if pd.isna(v) else buddhist_to_gregorian(v))
    parsed = pd.to_datetime(text, format=fmt, dayfirst=dayfirst if fmt is None else False, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed


class ThaiHospitalAdapter(DatasetAdapter):
    name = "thai_hospital"

    def __init__(self, config: Mapping, project_root: Path = Path(".")):
        self.config = dict(config)
        self.format = self.config.get("format", "wide_csv")
        if self.format not in FORMATS:
            raise DatasetError(f"format must be one of {FORMATS}")
        self.site = str(self.config.get("site", "LOCAL"))
        path = Path(self.config.get("path", ""))
        self.project_root = Path(project_root)
        self.path = path if path.is_absolute() else Path(project_root) / path
        self.aggregate = self.config.get("aggregate", "last")
        self.reject_implausible = bool(self.config.get("reject_implausible", True))
        self.time_cfg = dict(self.config.get("time", {}))
        self.mapping = dict(self.config.get("columns" if self.format == "wide_csv" else "codes", {}))
        self.care_codes = dict(self.config.get("care_codes") or {})
        unknown_care = sorted(set(self.care_codes) - set(CARE_KINDS))
        if unknown_care:
            raise DatasetError(f"care_codes keys must be {CARE_KINDS}; unknown {unknown_care}")
        self.assume_offset = self.time_cfg.get("assume_offset")
        self.unit_rejections: dict[str, int] = {}
        self._care_rows: list = []
        self._beds: dict[str, str] = {}
        unknown = [name for name in self.mapping if name not in CATALOGUE]
        if unknown:
            raise DatasetError(f"Mapping uses names that are not canonical variables: {unknown}")
        if not self.mapping:
            raise DatasetError("Dataset config maps no variables")
        self.reports: dict[str, ValidationReport] = {}
        self._events: Optional[pd.DataFrame] = None
        self._static: dict[str, dict] = {}
        self._admit: dict[str, pd.Timestamp] = {}

    @classmethod
    def from_config(cls, config: Mapping, project_root: Path) -> "ThaiHospitalAdapter":
        return cls(config, project_root)

    # ------------------------------------------------------------------ port
    def sites(self) -> tuple[str, ...]:
        return (self.site,)

    def list_patients(self, site: Optional[str] = None, limit: Optional[int] = None) -> list[PatientRef]:
        if site not in (None, self.site):
            raise DatasetError(f"Unknown site {site!r}")
        ids = sorted(self._load()["patient_id"].unique())
        return [PatientRef(pid, self.site) for pid in (ids if limit is None else ids[:limit])]

    def load_patient(self, ref: PatientRef) -> pd.DataFrame:
        events = self._load()
        mine = events[events["patient_id"] == ref.patient_id]
        if mine.empty:
            raise FileNotFoundError(f"No data for patient {ref.patient_id}")
        hourly = hourly_from_events(mine, start=self._admit[ref.patient_id], aggregate=self.aggregate)
        hourly = fill_static(hourly, self._static.get(ref.patient_id, {}))
        for name in MODEL_FEATURES:
            if name not in hourly.columns:
                hourly[name] = np.nan
        report = ValidationReport()
        frame = to_canonical(hourly, reject_implausible=self.reject_implausible, report=report)
        self.reports[ref.patient_id] = report
        return frame

    def load_labels(self, ref: PatientRef) -> Optional[pd.Series]:
        """Hourly outcome label for evaluation only (never reaches the engine or the screen).

        `labels:` in the YAML names a SEPARATE file with one row per admission that had sepsis:
            labels: {path: data/thai/sepsis_onset.csv, patient_column: an, onset_column: onset_time,
                     shift_hours: 6}
        The onset time is the hospital's agreed Sepsis-3 time (a clinical definition chosen with the
        clinicians). Like PhysioNet 2019, hour h is labelled 1 from `shift_hours` before the onset hour
        on (t >= t_sepsis - 6); admissions not in the file are 0 for every hour. Returns None when no
        label file is configured.
        """
        spec = self.config.get("labels")
        if not spec:
            return None
        frame = self.load_patient(ref)
        onset = self._onsets(spec).get(ref.patient_id)
        if onset is None:
            return pd.Series(0.0, index=frame.index, name="SepsisLabel")
        onset_hour = int(np.floor((onset - self._admit[ref.patient_id]) / pd.Timedelta(hours=1))) + 1
        first_positive = onset_hour - int(spec.get("shift_hours", 6))
        return pd.Series((frame[HOUR] >= first_positive).astype(float).to_numpy(), index=frame.index, name="SepsisLabel")

    def _onsets(self, spec: Mapping) -> dict:
        if getattr(self, "_onset_cache", None) is None:
            path = Path(spec["path"])
            path = path if path.is_absolute() else self.project_root / path
            raw = pd.read_csv(path, dtype=str, encoding=self.config.get("encoding", "utf-8-sig"))
            require_columns(raw, [spec["patient_column"], spec["onset_column"]], "labels")
            times = self._times(raw[spec["onset_column"]])
            if times.isna().any():
                raise DatasetError("labels: some onset times could not be read")
            self._onset_cache = dict(zip(raw[spec["patient_column"]].astype(str), times))
        return self._onset_cache

    def admission_time(self, ref: PatientRef) -> pd.Timestamp:
        self._load()
        return self._admit[ref.patient_id]

    def bed_of(self, ref: PatientRef) -> Optional[str]:
        self._load()
        return self._beds.get(ref.patient_id)

    def load_care_events(self, ref: PatientRef) -> pd.DataFrame:
        """Care events of one admission from the source: time, kind, value (mL for fluid), source id."""
        self._load()
        rows = [r for r in self._care_rows if r[0] == ref.patient_id]
        frame = pd.DataFrame(rows, columns=["patient_id", "time", "kind", "value", "source_id"])
        frame["time"] = self._times(frame["time"]) if len(frame) else pd.Series([], dtype="datetime64[ns]")
        return frame.drop(columns="patient_id").sort_values("time", kind="mergesort").reset_index(drop=True)

    def describe(self) -> dict:
        return dict(adapter=self.name, site=self.site, format=self.format, path=str(self.path),
                    mapped_variables=sorted(self.mapping),
                    unmapped_model_features=[n for n in MODEL_FEATURES
                                             if n not in self.mapping and n not in STATIC_FEATURES and n != HOUR])

    # ------------------------------------------------------------------ loading
    def _load(self) -> pd.DataFrame:
        if self._events is None:
            loader = {"wide_csv": self._load_wide, "long_csv": self._load_long, "fhir_bundle": self._load_fhir,
                      "hl7v2": self._load_hl7, "auto": self._load_auto}[self.format]
            events = loader()
            events = events.dropna(subset=["time", "value"])
            if events.empty:
                raise DatasetError("The source contains no usable measurements")
            for pid, group in events.groupby("patient_id"):
                self._admit.setdefault(pid, group["time"].min())
            self._events = events
        return self._events

    def _files(self) -> list[Path]:
        if self.path.is_file():
            return [self.path]
        matches = sorted(self.path.parent.glob(self.path.name))
        if not matches:
            raise FileNotFoundError(f"No source file matches {self.path}")
        return matches

    def _read_csv(self) -> pd.DataFrame:
        encoding = self.config.get("encoding", "utf-8-sig")
        return pd.concat([pd.read_csv(p, dtype=str, encoding=encoding) for p in self._files()],
                         ignore_index=True)

    def _times(self, series: pd.Series) -> pd.Series:
        return parse_times(series, calendar=self.time_cfg.get("calendar", "gregorian"),
                           fmt=self.time_cfg.get("format"), dayfirst=self.time_cfg.get("dayfirst", True))

    def _collect_static_csv(self, raw: pd.DataFrame, id_column: str) -> None:
        static_cfg = self.config.get("static", {})
        admit_column = self.time_cfg.get("icu_admit_column")
        for pid, group in raw.groupby(id_column):
            values = {}
            for name, spec in static_cfg.items():
                if name not in STATIC_FEATURES:
                    raise DatasetError(f"static.{name} is not a static canonical variable")
                if "value" in spec:
                    values[name] = float(spec["value"])
                    continue
                require_columns(raw, [spec["column"]], f"static.{name}")
                first = group[spec["column"]].dropna()
                if first.empty:
                    continue
                item = first.iloc[0]
                if "map" in spec:
                    key = str(item).strip()
                    if key not in spec["map"]:
                        raise DatasetError(f"static.{name}: value {key!r} is not in the configured map")
                    values[name] = float(spec["map"][key])
                else:
                    values[name] = units.convert(name, float(item), spec.get("unit", ""))
            self._static[str(pid)] = values
            if admit_column:
                require_columns(raw, [admit_column], "time.icu_admit_column")
                admit = self._times(group[admit_column]).dropna()
                if not admit.empty:
                    self._admit[str(pid)] = admit.iloc[0]

    def _load_wide(self) -> pd.DataFrame:
        raw = self._read_csv()
        id_column, time_column = self.config["patient_id"]["column"], self.time_cfg["column"]
        require_columns(raw, [id_column, time_column] + [s["column"] for s in self.mapping.values()], "wide_csv")
        self._collect_static_csv(raw, id_column)
        times = self._times(raw[time_column])
        parts = []
        for name, spec in self.mapping.items():
            values = units.convert(name, raw[spec["column"]], spec.get("unit", ""))
            parts.append(pd.DataFrame({"patient_id": raw[id_column].astype(str), "time": times,
                                       "variable": name, "value": values}))
        return pd.concat(parts, ignore_index=True)

    def _code_index(self) -> dict[str, tuple[str, str]]:
        index = {}
        for name, spec in self.mapping.items():
            for code in spec.get("codes", []):
                if str(code) in index:
                    raise DatasetError(f"Code {code} is mapped to two variables")
                index[str(code)] = (name, spec.get("unit", ""))
        return index

    def _load_long(self) -> pd.DataFrame:
        raw = self._read_csv()
        long_cfg = self.config.get("long", {})
        id_column, time_column = self.config["patient_id"]["column"], self.time_cfg["column"]
        code_column = long_cfg.get("code_column", "code")
        value_column = long_cfg.get("value_column", "value")
        unit_column = long_cfg.get("unit_column")
        require_columns(raw, [id_column, time_column, code_column, value_column], "long_csv")
        self._collect_static_csv(raw, id_column)
        index = self._code_index()
        raw = raw[raw[code_column].astype(str).isin(index)].copy()
        raw["time"] = self._times(raw[time_column])
        rows = []
        for (code, unit), group in raw.groupby(
                [raw[code_column].astype(str), raw[unit_column].fillna("") if unit_column else pd.Series("", index=raw.index)]):
            name, default_unit = index[code]
            values = units.convert(name, group[value_column], unit or default_unit)
            rows.append(pd.DataFrame({"patient_id": group[id_column].astype(str), "time": group["time"],
                                      "variable": name, "value": values}))
        if not rows:
            raise DatasetError("No rows match the configured item codes")
        return pd.concat(rows, ignore_index=True)

    # ------------------------------------------------------------------ care events and units
    def _convert(self, name: str, value, unit: str, default_unit: str):
        """Convert one value; an unknown unit rejects it (never a silent default)."""
        try:
            return units.convert(name, value, unit if unit not in (None, "") else default_unit)
        except DatasetError:
            key = f"{name} [{unit}]"
            self.unit_rejections[key] = self.unit_rejections.get(key, 0) + 1
            return None

    def _care_kind(self, code: str) -> Optional[str]:
        code = str(code or "").strip()
        for kind, spec in self.care_codes.items():
            if code in [str(c) for c in spec.get("codes", [])]:
                return kind
            if any(code.startswith(str(prefix)) for prefix in spec.get("code_prefixes", [])):
                return kind
        return None

    def _add_care(self, patient: str, when, code: str, amount, unit: str, source_id: str) -> None:
        kind = self._care_kind(code)
        if kind is None or when is None:
            return
        value = None
        if kind == "fluid":
            factor = VOLUME_ML.get(str(unit or "").strip().lower())
            if amount is None or factor is None:
                key = f"fluid [{unit}]"
                self.unit_rejections[key] = self.unit_rejections.get(key, 0) + 1
                return
            value = float(amount) * factor
        self._care_rows.append((str(patient), str(when), kind, value, source_id))

    def _load_auto(self) -> pd.DataFrame:
        files = self._files()
        fhir = [f for f in files if f.suffix.lower() == ".json"]
        hl7 = [f for f in files if f.suffix.lower() in (".hl7", ".txt")]
        parts = []
        if fhir:
            parts.append(self._load_fhir(fhir))
        if hl7:
            parts.append(self._load_hl7(hl7))
        if not parts:
            raise DatasetError("The inbox has no .json (FHIR) or .hl7 (HL7 v2) files")
        return pd.concat(parts, ignore_index=True)

    def _load_hl7(self, files=None) -> pd.DataFrame:
        index = self._code_index()
        messages = []
        for path in files or self._files():
            messages += hl7v2.parse(Path(path).read_text(encoding=self.config.get("encoding", "utf-8-sig")))
        rows = []
        for result in hl7v2.iter_results(messages, self.assume_offset):
            match = index.get(result["code"])
            if match:
                name, default_unit = match
                value = self._convert(name, result["value"], result["unit"], default_unit)
                if value is not None:
                    rows.append((result["patient_id"], result["time"].isoformat(), name, value))
        for order in hl7v2.iter_orders(messages, self.assume_offset):
            if self._care_kind(order["code"]) == "culture":
                self._add_care(order["patient_id"], order["time"].isoformat(), order["code"], None, "", order["source_id"])
        for given in hl7v2.iter_administrations(messages, self.assume_offset):
            self._add_care(given["patient_id"], given["time"].isoformat(), given["code"], given["amount"], given["unit"],
                           given["source_id"])
        events = pd.DataFrame(rows, columns=["patient_id", "time", "variable", "value"])
        if events.empty:
            return events
        events["time"] = self._times(events["time"])
        static_cfg = self.config.get("static", {})
        for pid, info in hl7v2.patient_info(messages, self.assume_offset).items():
            values = {name: float(spec["value"]) for name, spec in static_cfg.items() if "value" in spec}
            if info.get("sex") in ("M", "F"):
                values["Gender"] = 1.0 if info["sex"] == "M" else 0.0
            if info.get("admit") is not None:
                self._admit[pid] = pd.Timestamp(info["admit"])
            if info.get("birth") is not None:
                reference = self._admit.get(pid, events.loc[events.patient_id == pid, "time"].min())
                if pd.notna(reference):
                    values["Age"] = float(np.floor((reference - pd.Timestamp(info["birth"])).days / 365.25))
            if info.get("bed"):
                self._beds[pid] = info["bed"]
            self._static.setdefault(pid, {}).update(values)
        return events

    def _load_fhir(self, files=None) -> pd.DataFrame:
        index = self._code_index()
        rows, births, genders, encounters = [], {}, {}, {}

        def subject(resource) -> Optional[str]:
            reference = (resource.get("subject") or {}).get("reference", "")
            return reference.split("/")[-1] or None

        def observe(pid, when, coding_holder, quantity_holder):
            quantity = quantity_holder.get("valueQuantity") or {}
            if "value" not in quantity:
                return
            for coding in (coding_holder.get("code") or {}).get("coding", []):
                match = index.get(str(coding.get("code")))
                if match:
                    name, default_unit = match
                    value = self._convert(name, quantity["value"], quantity.get("code") or quantity.get("unit") or "",
                                          default_unit)
                    if value is not None:
                        rows.append((pid, when, name, value))
                    return

        def codes(concept) -> list:
            return [str(c.get("code")) for c in (concept or {}).get("coding", []) if c.get("code")]

        for path in files or self._files():
            bundle = json.loads(Path(path).read_text(encoding="utf-8"))
            for entry in bundle.get("entry", []):
                resource = entry.get("resource", {})
                kind = resource.get("resourceType")
                if kind == "Patient":
                    births[resource.get("id")] = resource.get("birthDate")
                    genders[resource.get("id")] = resource.get("gender")
                elif kind == "Encounter":
                    start = (resource.get("period") or {}).get("start")
                    if subject(resource) and start:
                        encounters.setdefault(subject(resource), start)
                    for location in resource.get("location", []):
                        bed = (location.get("location") or {}).get("display")
                        if subject(resource) and bed:
                            self._beds.setdefault(subject(resource), str(bed))
                elif kind == "MedicationAdministration" and resource.get("status") not in ("not-done", "entered-in-error"):
                    when = resource.get("effectiveDateTime") or (resource.get("effectivePeriod") or {}).get("start")
                    dose = (resource.get("dosage") or {}).get("dose") or {}
                    for code in codes(resource.get("medicationCodeableConcept")):
                        if self._care_kind(code):
                            self._add_care(subject(resource), when, code, dose.get("value"),
                                           dose.get("code") or dose.get("unit"), f"MedicationAdministration/{resource.get('id')}")
                            break
                elif kind in ("Procedure", "Specimen") and resource.get("status") != "entered-in-error":
                    when = (resource.get("performedDateTime") or ((resource.get("collection") or {}).get("collectedDateTime")))
                    concept = resource.get("code") if kind == "Procedure" else resource.get("type")
                    for code in codes(concept):
                        if self._care_kind(code) == "culture":
                            self._add_care(subject(resource), when, code, None, "", f"{kind}/{resource.get('id')}")
                            break
                elif kind == "Observation":
                    pid = subject(resource)
                    when = resource.get("effectiveDateTime") or (resource.get("effectivePeriod") or {}).get("start")
                    if not pid or not when:
                        continue
                    observe(pid, when, resource, resource)
                    for component in resource.get("component", []):
                        observe(pid, when, component, component)
        events = pd.DataFrame(rows, columns=["patient_id", "time", "variable", "value"])
        if events.empty:
            return events
        events["time"] = self._times(events["time"])
        gender_map = {"male": 1.0, "female": 0.0}
        static_cfg = self.config.get("static", {})
        for pid in events["patient_id"].unique():
            values = {name: float(spec["value"]) for name, spec in static_cfg.items() if "value" in spec}
            if genders.get(pid) in gender_map:
                values["Gender"] = gender_map[genders[pid]]
            start = encounters.get(pid)
            if start:
                self._admit[pid] = self._times(pd.Series([start])).iloc[0]
            if births.get(pid):
                born = pd.to_datetime(births[pid], errors="coerce")
                reference = self._admit.get(pid, events.loc[events.patient_id == pid, "time"].min())
                if pd.notna(born) and pd.notna(reference):
                    values["Age"] = float(np.floor((reference - born).days / 365.25))
            self._static.setdefault(pid, {}).update(values)
        return events
