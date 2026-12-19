"""Minimal HL7 v2.x reader for results (ORU^R01) and administrations (RAS^O17 / RXA).

Only what SepsisLens needs is read; everything else is ignored:
  MSH-9 message type, MSH-10 control id (source id), MSH-7 message time
  PID-3 patient identifier (first repetition, first component), PID-7 birth date, PID-8 sex
  PV1-3 assigned location (point of care ^ room ^ bed), PV1-44 admit time
  OBR-4 universal service id, OBR-7 observation (collection) time
  OBX-3 code ^ text ^ coding system, OBX-5 value, OBX-6 units, OBX-11 result status, OBX-14 time
  RXA-3 administration start, RXA-5 code ^ text ^ system, RXA-6 amount, RXA-7 units,
  RXA-20 completion status, RXA-21 action code
Encoding characters are taken from MSH-1/MSH-2 of each message. Segments may be separated by
CR, LF or CRLF. Timestamps are YYYY[MM[DD[HH[MM[SS[.S+]]]]]][+/-ZZZZ]; a timestamp without an
offset gets `assume_offset` (for example "+0700") when one is configured, otherwise stays naive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterator, Optional

_TS = re.compile(r"^(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(?:\.\d+)?([+-]\d{4})?$")
FINAL_STATUSES = {"F", "C", "P", "R", ""}           # final, corrected, preliminary, not verified, blank


@dataclass
class Segment:
    name: str
    fields: list                                       # fields[i] is HL7 field i (1-based like the standard)
    component_sep: str = "^"
    repetition_sep: str = "~"

    def get(self, index: int, component: int = 1) -> str:
        if index >= len(self.fields):
            return ""
        value = self.fields[index].split(self.repetition_sep)[0]
        parts = value.split(self.component_sep)
        return parts[component - 1].strip() if component - 1 < len(parts) else ""


@dataclass
class Message:
    segments: list = field(default_factory=list)

    def first(self, name: str) -> Optional[Segment]:
        return next((s for s in self.segments if s.name == name), None)

    def all(self, name: str) -> list:
        return [s for s in self.segments if s.name == name]

    @property
    def control_id(self) -> str:
        msh = self.first("MSH")
        return msh.get(10) if msh else ""

    @property
    def kind(self) -> str:
        msh = self.first("MSH")
        return f"{msh.get(9, 1)}^{msh.get(9, 2)}" if msh else ""


def parse(text: str) -> list[Message]:
    """Split a file into messages and segments."""
    messages, current = [], None
    for raw in re.split(r"\r\n|\r|\n", text or ""):
        line = raw.strip("\x0b\x1c ")                   # MLLP framing characters, if a file kept them
        if not line:
            continue
        if line.startswith("MSH"):
            field_sep = line[3]
            encoding = line[4:8]
            current = Message()
            messages.append(current)
            parts = line.split(field_sep)
            fields = ["MSH", field_sep] + parts[1:]      # MSH-1 is the separator itself
            current.segments.append(Segment("MSH", fields, encoding[0], encoding[1] if len(encoding) > 1 else "~"))
            continue
        if current is None:
            continue
        msh = current.segments[0]
        fields = line.split(msh.fields[1])
        current.segments.append(Segment(fields[0], fields, msh.component_sep, msh.repetition_sep))
    return messages


def parse_time(value: str, assume_offset: Optional[str] = None) -> Optional[datetime]:
    """HL7 TS/DTM -> UTC-naive datetime when an offset is known, else naive as written."""
    match = _TS.match((value or "").strip())
    if not match:
        return None
    year, month, day, hour, minute, second, offset = match.groups()
    moment = datetime(int(year), int(month or 1), int(day or 1), int(hour or 0), int(minute or 0), int(second or 0))
    offset = offset or (assume_offset.replace(":", "") if assume_offset else None)
    if offset:
        sign = 1 if offset[0] == "+" else -1
        delta = timedelta(hours=int(offset[1:3]), minutes=int(offset[3:5]))
        moment = (moment.replace(tzinfo=timezone(sign * delta))).astimezone(timezone.utc).replace(tzinfo=None)
    return moment


def number(value: str) -> Optional[float]:
    """Numeric OBX-5 / RXA-6. Values such as '<0.5', '>1000' or text are not numbers here."""
    try:
        return float((value or "").strip())
    except ValueError:
        return None


def iter_results(messages: list[Message], assume_offset: Optional[str] = None) -> Iterator[dict]:
    """One dict per numeric OBX: patient, time, code, value, unit, status, source id."""
    for message in messages:
        pid = message.first("PID")
        if pid is None:
            continue
        patient = pid.get(3)
        obr_time = None
        for index, segment in enumerate(message.segments):
            if segment.name == "OBR":
                obr_time = parse_time(segment.get(7), assume_offset)
            elif segment.name == "OBX":
                status = segment.get(11)
                value = number(segment.get(5))
                when = parse_time(segment.get(14), assume_offset) or obr_time
                if status not in FINAL_STATUSES or value is None or when is None:
                    continue
                yield dict(patient_id=patient, time=when, code=segment.get(3, 1), system=segment.get(3, 3),
                           value=value, unit=segment.get(6, 1), source_id=f"{message.control_id}#{index}")


def iter_orders(messages: list[Message], assume_offset: Optional[str] = None) -> Iterator[dict]:
    """One dict per OBR: patient, collection time, service code (blood cultures are matched by code)."""
    for message in messages:
        pid = message.first("PID")
        if pid is None:
            continue
        for index, segment in enumerate(message.segments):
            if segment.name == "OBR":
                when = parse_time(segment.get(7), assume_offset)
                if when is not None:
                    yield dict(patient_id=pid.get(3), time=when, code=segment.get(4, 1),
                               source_id=f"{message.control_id}#{index}")


def iter_administrations(messages: list[Message], assume_offset: Optional[str] = None) -> Iterator[dict]:
    """One dict per given RXA (not 'not administered' or 'refused', not a deletion)."""
    for message in messages:
        pid = message.first("PID")
        if pid is None:
            continue
        for index, segment in enumerate(message.segments):
            if segment.name != "RXA":
                continue
            if segment.get(20) in ("NA", "RE") or segment.get(21) == "D":
                continue
            when = parse_time(segment.get(3), assume_offset)
            if when is None:
                continue
            yield dict(patient_id=pid.get(3), time=when, code=segment.get(5, 1), amount=number(segment.get(6)),
                       unit=segment.get(7, 1), source_id=f"{message.control_id}#{index}")


def patient_info(messages: list[Message], assume_offset: Optional[str] = None) -> dict:
    """Per patient id: birth date, sex, admit time (PV1-44) and bed (PV1-3), first seen wins."""
    info: dict = {}
    for message in messages:
        pid = message.first("PID")
        if pid is None:
            continue
        entry = info.setdefault(pid.get(3), {})
        entry.setdefault("birth", parse_time(pid.get(7)))
        entry.setdefault("sex", pid.get(8))
        pv1 = message.first("PV1")
        if pv1 is not None:
            admit = parse_time(pv1.get(44), assume_offset)
            if admit and entry.get("admit") is None:
                entry["admit"] = admit
            bed = pv1.get(3, 3)
            if bed and not entry.get("bed"):
                entry["bed"] = bed
    return info
