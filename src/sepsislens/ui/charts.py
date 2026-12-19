"""Clinical timeline: AI risk, SIRS count and key lab results on one shared hour axis.

One job per row and no legend. Labels are placed where they cannot collide:
row titles sit in the left margin as axis titles, the threshold label at the right end
of its line, the first-alert label at the top of its marker, and lab values are written
only for the latest result of each test (every result is in the hover text).
Only revealed hours are plotted.
"""
from __future__ import annotations

from typing import Mapping, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sepsislens.domain import sofa as sofa_rules
from sepsislens.domain.alert_policy import Tier
from sepsislens.domain.thresholds import DEFAULT_THRESHOLDS, ClinicalThresholds

from . import theme

RISK_LINE = "#F2F5F7"
WARNING_COLOR, WATCH_COLOR = theme.TIER_COLOR[Tier.WARNING], theme.TIER_COLOR[Tier.WATCH]
LAB_LANES = ("Lactate", "WBC", "Creatinine")
LAB_UNITS = {"Lactate": "mmol/L", "WBC": "×10³/µL", "Creatinine": "mg/dL"}


def lab_is_abnormal(name: str, value: float, t: ClinicalThresholds = DEFAULT_THRESHOLDS) -> bool:
    if name == "Lactate":
        return value > t.lactate_elevated
    if name == "WBC":
        return value > t.sirs_wbc_high or value < t.sirs_wbc_low
    if name == "Creatinine":
        return value >= sofa_rules.CREATININE_CUTS[0]
    return False


def timeline_figure(frames: Mapping[str, pd.DataFrame], bed: Mapping, *, calibrated: bool,
                    threshold_value: float, thresholds: ClinicalThresholds = DEFAULT_THRESHOLDS,
                    height: Optional[int] = None) -> go.Figure:
    """`height=None` lets the chart fill its container (the monitor sizes it to the screen)."""
    scores, screens, labs = frames["scores"], frames["screens"], frames["labs"]
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.52, 0.2, 0.28])
    last_hour = int(max([1] + scores["iculos"].tolist() + screens["iculos"].tolist()))
    unit = "%" if calibrated else ""

    # ---- row 1: AI risk against its alert threshold
    top = threshold_value * 1.6
    if not scores.empty:
        y = scores["p_calibrated"] * 100 if calibrated else scores["score_raw"]
        figure.add_trace(go.Scatter(
            x=scores["iculos"], y=y, mode="lines", line=dict(color=RISK_LINE, width=2),
            fill="tozeroy", fillcolor="rgba(242,245,247,0.07)",
            hovertemplate="ชม.ที่ %{x}<br>ความเสี่ยง %{y:.2f}" + unit + "<extra></extra>"), row=1, col=1)
        top = max(float(y.max()) * 1.15, top)
    figure.update_yaxes(range=[0, top], ticksuffix=unit, nticks=4, row=1, col=1)
    figure.add_hline(y=threshold_value, line=dict(color=WARNING_COLOR, width=1.2, dash="dash"), row=1, col=1)
    figure.add_annotation(text="เกณฑ์แจ้งเตือน", x=1, xref="x domain", xanchor="right", y=threshold_value, yref="y",
                          yanchor="bottom", showarrow=False, font=dict(color=WARNING_COLOR, size=11),
                          bgcolor="rgba(0,0,0,0.75)")
    if bed.get("first_alert_hour") is not None:
        figure.add_vline(x=bed["first_alert_hour"], line=dict(color=WARNING_COLOR, width=1, dash="dot"), row=1, col=1)
        figure.add_annotation(text="AI เตือนครั้งแรก", x=bed["first_alert_hour"], xref="x", xanchor="left", xshift=3,
                              y=1, yref="y domain", yanchor="top", showarrow=False,
                              font=dict(color=WARNING_COLOR, size=11), bgcolor="rgba(0,0,0,0.75)")

    # ---- row 2: SIRS criteria met (solid) and still unknown (outline)
    if not screens.empty:
        met = screens["sirs_lower"] >= thresholds.sirs_required
        figure.add_trace(go.Bar(
            x=screens["iculos"], y=screens["sirs_lower"], width=0.8,
            marker=dict(color=[WATCH_COLOR if m else "#3A4955" for m in met], line=dict(width=0)),
            hovertemplate="ชม.ที่ %{x}<br>SIRS เข้าเกณฑ์ %{y} ข้อ<extra></extra>"), row=2, col=1)
        figure.add_trace(go.Bar(
            x=screens["iculos"], y=screens["sirs_upper"] - screens["sirs_lower"], width=0.8,
            marker=dict(color="rgba(0,0,0,0)", line=dict(color="#3A4955", width=1)),
            hovertemplate="ชม.ที่ %{x}<br>ยังไม่ทราบอีก %{y} ข้อ<extra></extra>"), row=2, col=1)
    figure.add_hline(y=thresholds.sirs_required, line=dict(color=theme.MUTED, width=1, dash="dot"), row=2, col=1)
    figure.update_yaxes(range=[0, 4.3], tickvals=[0, 2, 4], row=2, col=1)

    # ---- row 3: lab results as events, one lane per test; value written for the latest result only
    lanes = {name: index for index, name in enumerate(reversed(LAB_LANES))}
    if not labs.empty:
        labs = labs[labs["lab"].isin(lanes)].sort_values("iculos", kind="mergesort")
        latest = labs.groupby("lab").tail(1).index
        abnormal = [lab_is_abnormal(n, v, thresholds) for n, v in zip(labs["lab"], labs["value"])]
        figure.add_trace(go.Scatter(
            x=labs["iculos"], y=[lanes[n] for n in labs["lab"]], mode="markers+text",
            marker=dict(size=8, symbol=["diamond" if a else "circle" for a in abnormal],
                        color=[WARNING_COLOR if a else theme.MUTED for a in abnormal]),
            text=[f"{v:g}" if i in latest else "" for i, v in zip(labs.index, labs["value"])],
            textposition="middle right", textfont=dict(size=11, color=theme.INK),
            customdata=[[n, f"{v:g}", LAB_UNITS[n]] for n, v in zip(labs["lab"], labs["value"])], cliponaxis=False,
            hovertemplate="%{customdata[0]} %{customdata[1]} %{customdata[2]}<br>ชม.ที่ %{x}<extra></extra>"),
            row=3, col=1)
    figure.update_yaxes(range=[-0.6, len(lanes) - 0.4], tickvals=list(lanes.values()), ticktext=list(lanes),
                        row=3, col=1)

    figure.update_xaxes(range=[0.4, max(last_hour, 12) + 2.5], showgrid=False, zeroline=False,
                        linecolor=theme.LINE, tickfont=dict(color=theme.MUTED, size=11))
    figure.update_xaxes(title_text="ชั่วโมงใน ICU", title_font=dict(size=11, color=theme.MUTED),
                        title_standoff=4, row=3, col=1)
    figure.update_yaxes(showgrid=True, gridcolor="#141C22", zeroline=False, tickfont=dict(color=theme.MUTED, size=11),
                        fixedrange=True)
    for row, title in ((1, "AI"), (2, "SIRS"), (3, "")):
        if title:
            figure.update_yaxes(title_text=title, title_font=dict(size=11, color=theme.MUTED), title_standoff=2,
                                row=row, col=1)
    layout = dict(margin=dict(l=58, r=12, t=8, b=34), barmode="stack", showlegend=False, autosize=True,
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  font=dict(family=theme.FONT_TEXT, color=theme.INK), hovermode="closest",
                  hoverlabel=dict(bgcolor=theme.RAISED, font=dict(color=theme.INK, family=theme.FONT_TEXT)),
                  uirevision=f"{bed.get('patient_id')}-{bed.get('admission_id')}")
    if height is not None:
        layout["height"] = height
    figure.update_layout(**layout)
    return figure
