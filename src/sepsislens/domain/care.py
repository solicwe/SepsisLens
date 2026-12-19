"""What has already been done for the patient, and the sepsis bundle clock.

Added in V3 after the red-team audit: without a record of care given, the treatment
advice re-issued "30 mL/kg" every hour the pressure dipped (8 times in 14 h for one test
patient). Care events are entered by staff (or set automatically when the doctor ticks
"suspected infection" or acknowledges an alert as "treating sepsis"), stored append-only
and audited. Times are ICU hours, the resolution of the data.

Bundle targets, each with its source:
  cultures before antimicrobials               SSC 2026 Rec 7
  antimicrobials within 1 h (shock, probable)  SSC 2026 Rec 16, 17
                 within 3 h (possible)         SSC 2026 Rec 18
  lactate measured                             SSC 2026 Rec 8
  >= 30 mL/kg crystalloid within 3 h when
  hypoperfusion is present                     SSC 2026 Rec 10
  vasopressor when hypotension persists        SSC 2026 Rec 11, 53
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

CARE_KINDS = {
    "time_zero": "เริ่มนับเวลา sepsis (time zero)",
    "culture": "เก็บ hemoculture",
    "antibiotic": "ให้ยาปฏิชีวนะ",
    "fluid": "ให้สารน้ำ crystalloid",
    "vasopressor": "เริ่ม vasopressor",
    "lactate": "ส่งตรวจ lactate",
}
FLUID_ML_PER_KG = 30
DONE, DUE, OVERDUE, LATE, NOT_NEEDED, INDIVIDUAL = "done", "due", "overdue", "late", "not_needed", "individual"
STATUS_TH = {DONE: "ทำแล้ว", DUE: "ยังไม่ได้ทำ", OVERDUE: "เลยกำหนด", LATE: "ทำแล้ว (ช้ากว่าเป้า)",
             NOT_NEEDED: "ยังไม่มีข้อบ่งชี้", INDIVIDUAL: "แพทย์กำหนดเป็นรายบุคคล"}


@dataclass(frozen=True)
class CareEvent:
    kind: str
    hour: int
    value: Optional[float] = None       # mL for fluid; otherwise unused
    actor: str = ""
    note: str = ""
    id: Optional[int] = None            # database row id (for corrections)

    def __post_init__(self):
        if self.kind not in CARE_KINDS:
            raise ValueError(f"Unknown care event {self.kind!r}")
        if isinstance(self.hour, bool) or int(self.hour) != self.hour or self.hour < 1:
            raise ValueError("A care event needs a positive whole ICU hour")
        if self.kind == "fluid":
            if self.value is None or not 0 < float(self.value) <= 10000:
                raise ValueError("A fluid event needs a volume between 1 and 10,000 mL")
        elif self.value is not None:
            raise ValueError(f"A {self.kind} event takes no value")

    def to_dict(self) -> dict:
        return dict(kind=self.kind, hour=self.hour, value=self.value, actor=self.actor, note=self.note, id=self.id)


@dataclass(frozen=True)
class CareState:
    events: tuple = ()

    @classmethod
    def of(cls, events: Iterable[CareEvent]) -> "CareState":
        return cls(tuple(sorted(events, key=lambda e: e.hour)))

    def first(self, kind: str) -> Optional[CareEvent]:
        return next((e for e in self.events if e.kind == kind), None)

    @property
    def time_zero(self) -> Optional[int]:
        event = self.first("time_zero")
        return None if event is None else event.hour

    def fluid_ml(self, since: Optional[int] = None) -> float:
        return float(sum(e.value for e in self.events if e.kind == "fluid" and (since is None or e.hour >= since)))

    def fluid_before(self, hour: Optional[int]) -> float:
        """Fluid recorded before `hour` (e.g. before time zero): shown, not counted toward the target."""
        return 0.0 if hour is None else float(sum(e.value for e in self.events if e.kind == "fluid" and e.hour < hour))

    def fluid_first_hour(self, since: Optional[int] = None) -> Optional[int]:
        return next((e.hour for e in self.events if e.kind == "fluid" and (since is None or e.hour >= since)), None)

    @property
    def is_empty(self) -> bool:
        return not self.events


EMPTY_CARE = CareState()


@dataclass(frozen=True)
class BundleItem:
    code: str
    label_th: str
    status: str
    detail_th: str
    source: str
    due_hour: Optional[int] = None

    @property
    def status_th(self) -> str:
        return STATUS_TH[self.status]

    @property
    def needs_action(self) -> bool:
        return self.status in (DUE, OVERDUE)


@dataclass(frozen=True)
class Bundle:
    time_zero: Optional[int]
    hour: int
    items: tuple = ()

    @property
    def elapsed(self) -> Optional[int]:
        return None if self.time_zero is None else self.hour - self.time_zero

    @property
    def overdue(self) -> tuple:
        return tuple(i for i in self.items if i.status == OVERDUE)

    @property
    def next_action(self) -> Optional[BundleItem]:
        """Most urgent open item: overdue first, then the one due soonest."""
        open_items = [i for i in self.items if i.needs_action]
        open_items.sort(key=lambda i: (i.status != OVERDUE, i.due_hour if i.due_hour is not None else 10 ** 6))
        return open_items[0] if open_items else None


def _timed(code, label, source, done: Optional[CareEvent], due: Optional[int], hour: int, extra: str = "") -> BundleItem:
    if done is not None:
        late = due is not None and done.hour > due
        detail = f"ICU ชม.ที่ {done.hour}" + (f" (เป้าภายใน ชม.ที่ {due})" if late else "")
        return BundleItem(code, label, LATE if late else DONE, (detail + " " + extra).strip(), source, due)
    if due is None:
        return BundleItem(code, label, DUE, extra, source)
    if hour > due:
        return BundleItem(code, label, OVERDUE, f"เลยเป้า ICU ชม.ที่ {due} มาแล้ว {hour - due} ชม. {extra}".strip(), source, due)
    left = due - hour
    return BundleItem(code, label, DUE, (f"ภายใน ICU ชม.ที่ {due}" + (f" (เหลือ {left} ชม.)" if left else " (ชั่วโมงนี้)")
                                         + (" " + extra if extra else "")), source, due)


def bundle(care: CareState, *, hour: int, pathway: str, hypoperfusion: bool, hypotension: bool,
           lactate_hour: Optional[int], weight_kg: Optional[float], fluid_caution: tuple = (),
           on_vasopressor: Optional[bool] = None) -> Bundle:
    """Bundle checklist from time zero. `pathway` is the treatment pathway: shock, probable, possible."""
    t0 = care.time_zero
    if t0 is None:
        return Bundle(None, hour, ())
    items = []
    culture, antibiotic = care.first("culture"), care.first("antibiotic")
    culture_item = _timed("culture", "เก็บ hemoculture ก่อนให้ยาปฏิชีวนะ", "SSC 2026 Rec 7", culture, None, hour,
                          "" if culture else "ก่อนให้ยาปฏิชีวนะ")
    if culture is not None and antibiotic is not None and culture.hour > antibiotic.hour:
        culture_item = BundleItem("culture", culture_item.label_th, LATE,
                                  f"เก็บหลังให้ยาปฏิชีวนะ (ICU ชม.ที่ {culture.hour})", culture_item.source)
    elif culture is None and antibiotic is not None:
        culture_item = BundleItem("culture", culture_item.label_th, OVERDUE,
                                  f"ให้ยาปฏิชีวนะแล้วเมื่อ ICU ชม.ที่ {antibiotic.hour} โดยยังไม่ได้บันทึกการเก็บ hemoculture",
                                  culture_item.source)
    items.append(culture_item)
    window, source = (1, "SSC 2026 Rec 16, 17") if pathway in ("shock", "probable") else (3, "SSC 2026 Rec 18")
    items.append(_timed("antibiotic", f"ให้ยาปฏิชีวนะภายใน {window} ชม.", source, antibiotic, t0 + window, hour))
    lactate_event = care.first("lactate")
    lactate_done = lactate_event if lactate_event is not None else (
        CareEvent("lactate", lactate_hour) if lactate_hour is not None and lactate_hour >= t0 else None)
    items.append(_timed("lactate", "ตรวจ lactate", "SSC 2026 Rec 8", lactate_done, None, hour))
    given = care.fluid_ml(since=t0)
    earlier = care.fluid_before(t0)
    note_before = f" · ก่อน time zero อีก {earlier:,.0f} mL (ไม่นับรวม)" if earlier else ""
    if hypoperfusion or given:
        target = None if weight_kg is None else FLUID_ML_PER_KG * weight_kg
        label = "สารน้ำ crystalloid ≥30 mL/kg ภายใน 3 ชม."
        if fluid_caution:
            items.append(BundleItem("fluid", label, INDIVIDUAL,
                                    f"มีความเสี่ยงน้ำเกิน ({', '.join(fluid_caution)}) · ให้แล้ว {given:,.0f} mL{note_before}",
                                    "SSC 2026 Rec 10, 49"))
        elif target is None:
            items.append(BundleItem("fluid", label, DUE, f"ให้แล้ว {given:,.0f} mL{note_before} · กรอกน้ำหนักเพื่อคำนวณเป้า",
                                    "SSC 2026 Rec 10", t0 + 3))
        elif given >= target:
            reached = max(e.hour for e in care.events if e.kind == "fluid" and e.hour >= t0)
            items.append(_timed("fluid", label, "SSC 2026 Rec 10", CareEvent("fluid", reached, given), t0 + 3, hour,
                                f"รวม {given:,.0f} mL"))
        else:
            status = OVERDUE if hour > t0 + 3 else DUE
            detail = f"ให้แล้ว {given:,.0f} จาก {target:,.0f} mL (เหลือ {target - given:,.0f} mL){note_before}"
            items.append(BundleItem("fluid", label, status, detail, "SSC 2026 Rec 10", t0 + 3))
    if hypotension:
        vasopressor = care.first("vasopressor")
        if vasopressor is None and on_vasopressor:
            vasopressor = CareEvent("vasopressor", hour)
        fluids_done = given > 0 and (weight_kg is None or given >= FLUID_ML_PER_KG * weight_kg)
        if vasopressor is not None:
            items.append(_timed("vasopressor", "เริ่ม norepinephrine เมื่อความดันยังต่ำ", "SSC 2026 Rec 11, 53",
                                vasopressor, None, hour))
        elif fluids_done or fluid_caution:
            items.append(BundleItem("vasopressor", "เริ่ม norepinephrine เมื่อความดันยังต่ำ", DUE,
                                    "ความดันยังต่ำหลังให้สารน้ำ" if given else "ความดันต่ำ และมีความเสี่ยงน้ำเกิน",
                                    "SSC 2026 Rec 11, 53", hour))
    return Bundle(t0, hour, tuple(items))
