"""HTML fragments of the monitor. Pure string builders: every dynamic value is escaped."""
from __future__ import annotations

from html import escape
from typing import Optional, Sequence

from sepsislens import DISCLAIMER_TH, RESEARCH_NOTICE
from sepsislens.cdss.treatment_recommender import STRENGTH_TH, TreatmentPlan
from sepsislens.cdss.workup_recommender import URGENCY_LABEL_TH
from sepsislens.domain import qsofa as qsofa_rules, sirs as sirs_rules
from sepsislens.domain.alert_policy import TIER_PRIORITY, Tier
from sepsislens.domain.pillars import Status
from sepsislens.domain.sofa import ORGAN_LABEL_TH, ORGANS

from . import theme
from sepsislens.domain import care as care_rules

from .viewmodel import (ENDED, GAP, PILLAR_TITLE_TH, SIM_STATUS_TH, DataStatus, PatientScreen, VitalTile, WallCard,
                        alert_stamp)

E = escape


def brand(hospital: str, ward: str, model_label: str, css: str = "") -> str:
    """Product line of the top bar. `css` carries per-render styles (bed colours)."""
    return (f'{css}<div class="sl-brand"><b>SepsisLens</b>'
            f'<span title="{E(hospital)} · {E(ward)} · {E(model_label)}">{E(hospital)} · {E(ward)} · {E(model_label)}</span>'
            f'<span class="sl-research">{E(RESEARCH_NOTICE)}</span></div>')


def clock(state: dict, counts: dict) -> str:
    chips = []
    for tier, key in ((Tier.CRITICAL, "critical"), (Tier.WARNING, "warning"), (Tier.WATCH, "watch")):
        if counts[key]:
            chips.append(f'<span class="sl-chip" title="จำนวนเตียงระดับนี้" '
                         f'style="background:{theme.TIER_COLOR[tier]};color:{theme.TIER_INK[tier]}">'
                         f'{theme.TIER_GLYPH[tier]} {counts[key]}</span>')
    status = SIM_STATUS_TH[state["status"]]
    if counts["pending"]:
        status += f" · รอรับทราบ {counts['pending']}"
    return (f'<div class="sl-clock"><span class="chips">{"".join(chips)}</span>'
            f'<span class="status">{E(status)}</span>'
            f'<span class="hour"><small>{"เวลา" if state["status"] == "live" else "ชั่วโมงที่"}</small>'
            f'<b>{state["current_hour"]}</b></span></div>')


def bed_label(tile) -> str:
    if tile.vacant:
        return f"{tile.bed}\nว่าง"
    mark = "‖" if tile.status.code == ENDED else theme.TIER_GLYPH[tile.tier]
    return f"{mark} {tile.bed}\n{tile.risk_text}"


def freshness(status: DataStatus) -> str:
    icon = {"current": "●", "gap": "◌", "waiting": "◌", "ended": "■"}[status.code]
    detail = status.lab_note_th
    if status.expected:
        detail = (detail + " · " if detail else "") + f"ข้อมูลหลักที่ยังใช้ได้ {status.available}/{status.expected}"
    small = f"<small>{E(detail)}</small>" if detail else ""
    return (f'<div class="sl-fresh {status.code}" role="status"><span>{icon}</span>'
            f'<span>{E(status.label_th)}{small}</span></div>')


def patient_header(screen: PatientScreen) -> str:
    bed = screen.bed
    meta = [E(bed["patient_id"]), f'รพ. {E(bed["site"])}']
    if screen.age is not None:
        meta.append(f"อายุ {screen.age:.0f} ปี")
    if screen.sex_th:
        meta.append(screen.sex_th)
    hour = bed["current_icu_hour"]
    meta.append("รอข้อมูล" if hour is None else f"ICU ชม.ที่ {hour}")
    return (f'<div class="sl-patient"><span class="bed">เตียง {E(bed["bed"])}</span>'
            f'<span class="meta">{" · ".join(meta)}</span></div>')


def sparkline(series: Sequence[Optional[float]], color: str) -> str:
    known = [v for v in series if v is not None]
    if len(known) < 2:
        return '<svg viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true"></svg>'
    low, high = min(known), max(known)
    span = (high - low) or 1.0
    step = 100.0 / max(len(series) - 1, 1)
    paths, current = [], []
    for index, value in enumerate(series):
        if value is None:
            if current:
                paths.append(current)
            current = []
        else:
            current.append(f"{index * step:.1f},{22 - (value - low) / span * 20:.1f}")
    if current:
        paths.append(current)
    lines = "".join(
        f'<polyline points="{" ".join(p)}" fill="none" stroke="{color}" stroke-width="1.6" '
        f'vector-effect="non-scaling-stroke" stroke-linejoin="round"/>' if len(p) > 1 else
        f'<circle cx="{p[0].split(",")[0]}" cy="{p[0].split(",")[1]}" r="1.4" fill="{color}"/>' for p in paths)
    return f'<svg viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true">{lines}</svg>'


def vitals(tiles: Sequence[VitalTile]) -> str:
    cells = []
    for tile in tiles:
        color = theme.PARAM_COLOR[tile.name]
        if tile.age_hours is None:
            age = "ยังไม่มีค่า"
        elif tile.expired:
            age = f"ค่าเก่า {tile.age_hours} ชม. เกินช่วงที่ใช้ได้"
        elif tile.age_hours:
            age = f"วัดเมื่อ {tile.age_hours} ชม.ก่อน"
        else:
            age = ""
        flag = '<span class="flag">ผิดปกติ</span>' if tile.abnormal else ""
        secondary = f"<small>{E(tile.secondary)}</small>" if tile.secondary else ""
        cells.append(
            f'<div class="sl-vital{" expired" if tile.expired else ""}" style="color:{color}">'
            f'<div class="top"><span>{E(tile.label)}</span><span class="unit">{E(tile.unit)}</span></div>'
            f'<div class="val">{E(tile.value_text)}{secondary}{flag}</div>'
            f'{sparkline(tile.spark, color)}<div class="age">{E(age)}</div></div>')
    return f'<div class="sl-vitals">{"".join(cells)}</div>'


def _dots(components: dict, labels: dict) -> str:
    out = []
    for key, value in components.items():
        css, mark = ("yes", "✓") if value is True else ("unknown", "?") if value is None else ("", "–")
        out.append(f'<span class="sl-dot {css}" title="{E(labels[key])}">{mark} {E(labels[key].split(" ")[0])}</span>')
    return f'<div class="sl-dots">{"".join(out)}</div>'


def scores(screen: PatientScreen) -> str:
    a = screen.assessment

    def bounded(lower, upper):
        return f"{lower}" if lower == upper else f"{lower}–{upper}"

    sofa_dots = "".join(
        f'<span class="sl-dot {"yes" if (s.score or 0) >= 1 else "unknown" if s.score is None else ""}" '
        f'title="{E(s.basis or s.note)}">{E(ORGAN_LABEL_TH[o])} {"?" if s.score is None else s.score}'
        f'{"+" if s.is_lower_bound and s.score is not None else ""}</span>'
        for o, s in ((o, a.sofa.organs[o]) for o in ORGANS))
    decision = {"MET": "เข้าเกณฑ์", "NOT_MET": "ไม่เข้าเกณฑ์", "UNKNOWN": "ข้อมูลไม่พอตัดสิน"}
    return (
        '<div class="sl-scores">'
        f'<div class="sl-score {"met" if a.sirs.decision == "MET" else ""}"><div class="name"><b>SIRS</b>'
        f'<span>{decision[a.sirs.decision]}</span></div><div class="n">{bounded(a.sirs.score_lower, a.sirs.score_upper)}'
        f'<small>/4</small></div>{_dots(a.sirs.components, sirs_rules.COMPONENT_LABEL_TH)}</div>'
        f'<div class="sl-score {"met" if a.qsofa.decision == "MET" else ""}"><div class="name"><b>qSOFA</b>'
        f'<span>{decision[a.qsofa.decision]}</span></div><div class="n">{bounded(a.qsofa.score_lower, a.qsofa.score_upper)}'
        f'<small>/3</small></div>{_dots(a.qsofa.components, qsofa_rules.COMPONENT_LABEL_TH)}</div>'
        f'<div class="sl-score {"met" if a.sofa.at_least_two else ""}"><div class="name"><b>SOFA เท่าที่ทราบ</b>'
        f'<span>{len(a.sofa.known)}/6 ระบบ</span></div><div class="n">≥{a.sofa.total_known}</div>'
        f'<div class="sl-dots">{sofa_dots}</div></div></div>')


def pillars(screen: PatientScreen) -> str:
    columns = []
    for pillar, title in PILLAR_TITLE_TH.items():
        rows = []
        for finding in screen.pillars.get(pillar, ()):
            mark = {Status.PRESENT: "●", Status.ABSENT: "–", Status.UNKNOWN: "?"}[finding.status]
            detail = finding.detail
            if finding.status is Status.PRESENT and finding.age_hours:
                detail += f" ({finding.age_hours} ชม.ก่อน)"
            if finding.status is Status.UNKNOWN and not detail:
                detail = "ยังไม่ได้ประเมิน"
            small = f" <small>{E(detail)}</small>" if detail else ""
            rows.append(f'<div class="sl-find {finding.status.value} {finding.severity.value}" title="{E(finding.source)}">'
                        f'<span class="mark">{mark}</span><span>{E(finding.label_th)}{small}</span></div>')
        columns.append(f'<div class="sl-pillar"><h4>{E(title)}</h4>{"".join(rows)}</div>')
    return f'<div class="sl-pillars">{"".join(columns)}</div>'


def banner(screen: PatientScreen) -> str:
    tier = screen.tier
    color, ink = theme.TIER_COLOR[tier], theme.TIER_INK[tier]
    style = (f"background:{color};color:{ink}" if tier is not Tier.NORMAL
             else f"border:1px solid {theme.LINE};color:{theme.INK}")
    label = screen.assessment.tier.label_th if screen.assessment else "รอข้อมูล"
    risk, bed = screen.risk, screen.bed
    if screen.silent:
        right, gauge = '<div class="risk" style="font-size:1.4rem">เงียบ</div>', ""
        caption = "โหมดเงียบ: AI คำนวณและบันทึกเบื้องหลัง ไม่แสดงคะแนนหรือการเตือนของ AI"
    elif risk is None:
        right, gauge, caption = '<div class="risk">—</div>', "", "ยังไม่มีคะแนน AI"
    else:
        right = f'<div class="risk">{E(risk.value_text)}</div>'
        gauge = (f'<div class="sl-gauge" aria-hidden="true"><i style="width:{risk.fraction * 100:.1f}%"></i>'
                 f'<b style="left:{risk.threshold_fraction * 100:.1f}%"></b></div>')
        caption = f"{risk.caption_th} · {risk.relation_th}"
        if risk.relative_th:
            caption += f" · {risk.relative_th}"
    if screen.status.code in (ENDED, GAP):
        caption = f"ค่าของ ICU ชม.ที่ {bed['current_icu_hour']} ไม่ใช่ค่าปัจจุบัน · " + caption
    stamps = []
    if alert_stamp(bed):
        stamps.append(alert_stamp(bed))
    sirs = bed.get("sirs_alert")
    if sirs:
        state = {"active": "รอรับทราบ", "acknowledged": "รับทราบแล้ว", "expired": "หมดอายุ"}.get(sirs["state"], "")
        stamps.append(f"SIRS เข้าเกณฑ์ ชม.ที่ {sirs['raised_iculos']} · {state}")
    reasons = " · ".join(screen.assessment.tier.reasons[:4]) if screen.assessment else ""
    why = f'<div class="sl-why">{E(reasons)}</div>' if reasons else ""
    stamp = f'<div class="cap">{E(" · ".join(stamps))}</div>' if stamps else ""
    return (f'<div class="sl-banner {TIER_PRIORITY[tier]}" style="{style}" role="status">'
            f'<div class="row"><div><div class="tier">{theme.TIER_GLYPH[tier]} {E(label)}</div>{stamp}</div>{right}</div>'
            f'{gauge}<div class="cap">{E(caption)}</div>{why}</div>')


def next_action(screen: PatientScreen) -> str:
    """The single most urgent thing to do, in large type (empty when there is nothing)."""
    action = screen.next_action
    if action is None:
        return ""
    label = {"overdue": "เลยกำหนด", "now": "ทำตอนนี้", "soon": "ถัดไป"}[action.urgency]
    return (f'<div class="sl-next {action.urgency}" role="status"><span class="lbl">{label}</span>'
            f'<b>{E(action.text_th)}</b><small>{E(action.detail_th)} · {E(action.source)}</small></div>')


def bundle(screen: PatientScreen) -> str:
    """Sepsis bundle checklist counted from time zero."""
    b = screen.bundle
    if b is None:
        return ('<div class="sl-off">ยังไม่ได้เริ่มนับเวลา sepsis: ระบบเริ่มนับเมื่อแพทย์ติ๊ก “สงสัยการติดเชื้อ”, '
                'รับทราบการเตือนว่า “เริ่มรักษา” หรือกด “บันทึกการรักษา → เริ่มนับ time zero”</div>')
    marks = {care_rules.DONE: "✓", care_rules.LATE: "✓", care_rules.DUE: "○", care_rules.OVERDUE: "!",
             care_rules.INDIVIDUAL: "◐", care_rules.NOT_NEEDED: "–"}
    rows = "".join(
        f'<li class="{item.status}"><span class="mk">{marks[item.status]}</span>'
        f'<span>{E(item.label_th)} <em>{E(item.status_th)}</em><small>{E(item.detail_th)} · {E(item.source)}</small></span></li>'
        for item in b.items)
    return (f'<div class="sl-bundle"><div class="t0">time zero ICU ชม.ที่ {b.time_zero} · '
            f'ผ่านไป {b.elapsed} ชม.</div><ul>{rows}</ul></div>')


WALL_LARGE = 6


def wall(cards: Sequence[WallCard]) -> str:
    """Wall display, most severe first. Up to six beds that need attention get large cards (>= 36 px
    on a 1080p screen); with more beds the others are shown compact, so 20 beds fit one screen."""
    order = sorted(cards, key=lambda c: (-int(c.tier), c.action_urgency != "overdue", c.bed))
    if len(order) <= WALL_LARGE:
        return _wall_grid(order, 2 if len(order) <= 4 else 3)
    large = [c for c in order if c.tier is not Tier.NORMAL or c.action_th][:WALL_LARGE]
    rest = [c for c in order if c not in large]
    compact = "".join(
        f'<div class="sl-mini" style="{_card_style(c)}"><b>{"‖" if c.status.code == ENDED else theme.TIER_GLYPH[c.tier]} '
        f'{E(c.bed)}</b><span>{E(c.risk_text)}</span><small>{E(c.tier_label_th)}</small></div>' for c in rest)
    return _wall_grid(large, 3) + (f'<div class="sl-wall-rest">{compact}</div>' if rest else "")


def _card_style(card: WallCard) -> str:
    color, ink = theme.TIER_COLOR[card.tier], theme.TIER_INK[card.tier]
    return (f"background:{color};color:{ink}" if card.tier is not Tier.NORMAL
            else f"border:2px solid {theme.LINE};color:{theme.INK}")


def _wall_grid(order: Sequence[WallCard], columns: int) -> str:
    out = []
    for card in order:
        color, ink = theme.TIER_COLOR[card.tier], theme.TIER_INK[card.tier]
        style = (f"background:{color};color:{ink}" if card.tier is not Tier.NORMAL
                 else f"border:2px solid {theme.LINE};color:{theme.INK}")
        ended = card.status.code == ENDED
        action = f'<div class="act {E(card.action_urgency)}">{E(card.action_th)}</div>' if card.action_th else ""
        clock = f'<div class="clk">{E(card.clock_th)}</div>' if card.clock_th else ""
        risk = f'<span class="risk">{E(card.risk_text)}</span>' if card.risk_text else ""
        out.append(f'<div class="sl-card{" ended" if ended else ""}" style="{style}">'
                   f'<div class="top"><span class="bed">{"‖" if ended else theme.TIER_GLYPH[card.tier]} {E(card.bed)}</span>'
                   f'{risk}</div><div class="tier">{E(card.tier_label_th)}</div>{action}{clock}'
                   f'<div class="pid">{E(card.patient_id)} · {E(card.status.label_th)}</div></div>')
    return f'<div class="sl-wall" style="grid-template-columns:repeat({columns}, minmax(0, 1fr))">{"".join(out)}</div>'


def summary(screen: PatientScreen) -> str:
    if screen.summary is None:
        return '<div class="sl-off">เริ่มรับข้อมูลเพื่อดูสรุปผู้ป่วย</div>'
    lines = "".join(f"<p>{E(line)}</p>" for line in screen.summary.lines)
    source = "สรุปตามกฎจากค่าของผู้ป่วย" if screen.summary.source == "rule" else "สรุปโดย LLM (ตรวจตัวเลขแล้ว)"
    note = f" · {E(screen.summary.note_th)}" if screen.summary.note_th else ""
    return f'<div class="sl-summary">{lines}</div><div class="sl-note">{source}{note}</div>'


def explanation(screen: PatientScreen) -> str:
    if screen.explanation is None:
        return f'<div class="sl-off">{E(screen.explanation_error or "ยังไม่มีคำอธิบายโมเดล")}</div>'
    return f'<div class="sl-why">{E(screen.explanation.headline_th)}</div>'


def _stale_notice(screen: PatientScreen) -> str:
    return (f'<div class="sl-off">ไม่แสดงคำแนะนำ เพราะข้อมูลไม่เป็นปัจจุบัน ({E(screen.status.label_th)}) '
            'กรุณาประเมินผู้ป่วยที่ข้างเตียง</div>')


def workup(screen: PatientScreen, limit: int = 6) -> str:
    if not screen.advice_is_current:
        return _stale_notice(screen)
    if not screen.workup:
        return '<div class="sl-off">ยังไม่มีรายการส่งตรวจเพิ่มเติม</div>'
    rows = []
    for item in screen.workup[:limit]:
        color = theme.URGENCY_COLOR[item.urgency]
        ink = "#fff" if item.urgency == "now" else "#1A1500" if item.urgency == "soon" else "#000"
        reason = f"{item.reason_th} · {item.source}"
        rows.append(f'<li><span class="sl-tag" style="background:{color};color:{ink}">{URGENCY_LABEL_TH[item.urgency]}</span>'
                    f'<span>{E(item.text_th)}</span><small title="{E(reason)}">{E(reason)}</small></li>')
    more = len(screen.workup) - limit
    extra = f'<div class="sl-note">และอีก {more} รายการ (ดูทั้งหมดใน “รายละเอียด”)</div>' if more > 0 else ""
    return f'<ul class="sl-list">{"".join(rows)}</ul>{extra}'


def treatment(plan: Optional[TreatmentPlan], screen: PatientScreen) -> str:
    if not screen.advice_is_current:
        return _stale_notice(screen)
    if plan is None or not plan.applicable:
        return f'<div class="sl-off">{E(plan.headline_th if plan else "ยังไม่มีข้อบ่งชี้เริ่มแนวทาง sepsis")}</div>'
    steps = "".join(
        f'<details{" class=done" if step.done_hour is not None else ""}><summary>'
        f'<span class="no">{"✓" if step.done_hour is not None else index}</span><span>{E(step.title_th)}'
        f'<small>{E(step.source)} · {E(STRENGTH_TH[step.strength])}</small></span></summary>'
        f'<div>{E(step.detail_th)}</div></details>'
        for index, step in enumerate(plan.steps, 1))
    return (f'<div class="sl-why" style="font-weight:700">{E(plan.headline_th)}</div>'
            f'<div class="sl-steps">{steps}</div>'
            '<div class="sl-note">แตะแต่ละขั้นเพื่อดูรายละเอียด</div>')


def disclaimer() -> str:
    return f'<div class="sl-disclaimer">{E(DISCLAIMER_TH)} · {E(RESEARCH_NOTICE)}</div>'


def heading(text: str) -> str:
    return f'<div class="sl-h">{E(text)}</div>'
