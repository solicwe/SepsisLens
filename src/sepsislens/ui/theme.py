"""Visual language of the monitor.

Borrowed from bedside patient monitors, because that is what ICU staff already read
without thinking: a true-black screen, one conventional colour per parameter
(heart rate green, SpO2 cyan, pressure red, respiration yellow, temperature amber),
large condensed numerals, and filled colour blocks only for alarms.

Alarm colours follow the IEC 60601-1-8 priority convention: high = red,
medium = yellow, low = cyan. Each tier also has its own glyph and wording, so the
state is readable without colour vision. This is a research display, not a certified
alarm system.

Fonts are local system fonts only (Leelawadee UI and Bahnschrift ship with Windows 10/11;
the fallbacks cover macOS), so the screen looks the same without an internet connection.
"""
from __future__ import annotations

from sepsislens.domain.alert_policy import Tier

INK = "#E6EDF2"
MUTED = "#8A9BA8"
LINE = "#1F2A33"
SCREEN = "#000000"
RAISED = "#0C1319"

PARAM_COLOR = {"HR": "#46E08A", "O2Sat": "#4FD1FF", "MAP": "#FF7A7A", "SBP": "#FF7A7A",
               "Resp": "#FFE066", "Temp": "#FFB36B"}
TIER_COLOR = {Tier.NORMAL: "#5F7382", Tier.WATCH: "#5AC8FA", Tier.WARNING: "#FFD60A", Tier.CRITICAL: "#FF3B30"}
TIER_INK = {Tier.NORMAL: INK, Tier.WATCH: "#00131C", Tier.WARNING: "#1A1500", Tier.CRITICAL: "#FFFFFF"}
TIER_GLYPH = {Tier.NORMAL: "○", Tier.WATCH: "◔", Tier.WARNING: "▲", Tier.CRITICAL: "◆"}
URGENCY_COLOR = {"now": "#FF3B30", "soon": "#FFD60A", "routine": MUTED}

FONT_TEXT = "'Leelawadee UI', 'Sukhumvit Set', 'Thonburi', 'Noto Sans Thai', Tahoma, 'Segoe UI', sans-serif"
FONT_NUMERAL = "'Bahnschrift', 'DIN Condensed', 'Arial Narrow', 'Leelawadee UI', sans-serif"
ICON_FONT = "'Material Symbols Rounded'"

# Desktop layout: the page never scrolls; the three columns scroll inside themselves if needed.
DESKTOP = "(min-width: 1100px) and (min-height: 600px)"

CSS = f"""
<style>
/* ---------- base ---------------------------------------------------------------- */
html {{ font-size: clamp(12px, min(0.55vw + 6px, 1.25vh + 3px), 16px); }}
.stApp {{ background:{SCREEN}; color:{INK}; font-family:{FONT_TEXT}; }}
/* Streamlit icons are ligatures: never let a text font replace their icon font. */
.stApp [data-testid="stIconMaterial"], .stApp .material-symbols-rounded,
.stApp span[translate="no"][aria-hidden="true"] {{ font-family:{ICON_FONT} !important; }}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
#MainMenu, footer {{ display:none !important; }}
/* A monitor redraws every hour: do not fade the old frame while the next one is computed.
   Safe only while the same patient is redrawn; a bed switch adds SWITCH_CSS (below). */
[data-stale="true"] {{ opacity:1 !important; transition:none !important; }}
[data-testid="stMainBlockContainer"] {{ padding:0.4rem 0.8rem 0.4rem !important; max-width:100vw !important; }}
[data-testid="stVerticalBlock"] {{ gap:0.4rem; }}
[data-testid="stHorizontalBlock"] {{ gap:0.6rem; }}
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > style:only-child) {{ display:none; }}
* {{ scrollbar-width:thin; scrollbar-color:#2A3945 transparent; }}

/* ---------- buttons: quiet; colour on this screen belongs to patient data --------- */
.stButton button, [data-testid="stPopover"] > div > button, [data-testid="stPopoverButton"] {{
  background:{RAISED}; color:{INK}; border:1px solid #2A3945; border-radius:4px; min-height:2.2rem;
  padding:0.1rem 0.7rem; font-family:{FONT_TEXT}; white-space:nowrap; }}
.stButton button p, [data-testid="stPopover"] button p {{ font-size:0.92rem; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis; }}
.stButton button:hover:not(:disabled) {{ border-color:{MUTED}; color:#fff; }}
.stButton button:focus-visible, [data-testid="stPopover"] button:focus-visible {{ outline:2px solid #4FD1FF; outline-offset:1px; }}
.stButton button:disabled {{ opacity:0.3; }}
.stButton button[kind="primary"] {{ background:#0E3A4F; border-color:#4FD1FF; color:#fff; }}
[data-testid="stPopoverBody"] {{ background:{RAISED}; border:1px solid #2A3945; }}
[data-testid="stPopoverBody"] [data-testid="stWidgetLabel"] p {{ font-size:0.9rem; color:{INK}; }}

/* ---------- top bar --------------------------------------------------------------- */
.st-key-topbar {{ border-bottom:1px solid {LINE}; padding-bottom:0.35rem; }}
.st-key-topbar [data-testid="stHorizontalBlock"] {{ flex-wrap:nowrap; align-items:center; }}
.st-key-topbar [data-testid="stColumn"] {{ min-width:0; overflow:hidden; }}
.sl-brand {{ display:flex; align-items:baseline; gap:0.6rem; min-width:0; }}
.sl-brand b {{ font-size:1.15rem; font-weight:700; letter-spacing:0.01em; flex:none; }}
.sl-brand span {{ color:{MUTED}; font-size:0.85rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; min-width:0; }}
.sl-brand .sl-research {{ color:#FFD9A0; border:1px solid #5C4718; border-radius:3px; padding:0 0.35rem; flex:none; font-size:0.75rem; }}
.sl-clock {{ display:flex; align-items:center; gap:0.6rem; justify-content:flex-end; min-width:0; }}
.sl-clock .chips {{ display:flex; gap:0.3rem; flex:none; }}
.sl-chip {{ display:inline-flex; align-items:center; gap:0.2rem; padding:0.05rem 0.45rem; border-radius:3px;
  font-weight:700; font-size:0.85rem; }}
.sl-clock .status {{ color:{MUTED}; font-size:0.85rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; min-width:0; }}
.sl-clock .hour {{ display:flex; align-items:baseline; gap:0.3rem; flex:none; }}
.sl-clock .hour small {{ color:{MUTED}; font-size:0.8rem; }}
.sl-clock .hour b {{ font-family:{FONT_NUMERAL}; font-size:1.9rem; font-weight:600; line-height:1; font-variant-numeric:tabular-nums; }}

/* ---------- bed strip ------------------------------------------------------------- */
.st-key-bedstrip {{ border-bottom:1px solid {LINE}; padding-bottom:0.35rem; }}
.st-key-bedstrip [data-testid="stHorizontalBlock"] {{ gap:0.3rem; flex-wrap:nowrap; }}
.st-key-bedstrip [data-testid="stColumn"] {{ min-width:0; }}
.st-key-bedstrip .stButton button {{ width:100%; min-height:3.1rem; padding:0.1rem 0.15rem; border-radius:3px; }}
.st-key-bedstrip .stButton button p {{ font-family:{FONT_NUMERAL}; font-size:1.05rem; font-weight:600; line-height:1.15;
  white-space:pre-line; overflow:hidden; }}

/* ---------- workspace: fills the screen below the bed strip ------------------------ */
.sl-h {{ color:{MUTED}; font-size:0.82rem; font-weight:600; margin:0.35rem 0 0.15rem; }}
@media {DESKTOP} {{
  [data-testid="stMain"] {{ overflow:hidden; }}
  [data-testid="stMainBlockContainer"] {{ height:100vh; box-sizing:border-box; display:flex; flex-direction:column; }}
  [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
  [data-testid="stVerticalBlock"]:has(.st-key-workspace), [data-testid="stLayoutWrapper"]:has(.st-key-workspace) {{
    flex:1 1 auto; min-height:0; display:flex; flex-direction:column; }}
  .st-key-workspace {{ flex:1 1 auto; min-height:0; display:flex; flex-direction:column; }}
  .st-key-workspace > [data-testid="stLayoutWrapper"], .st-key-workspace [data-testid="stHorizontalBlock"] {{
    flex:1 1 auto; min-height:0; height:100%; }}
  .st-key-workspace [data-testid="stColumn"] {{ height:100%; min-height:0; }}
  .st-key-workspace [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has(.st-key-col-left, .st-key-col-center, .st-key-col-right),
  .st-key-workspace [data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has(.st-key-col-left, .st-key-col-center, .st-key-col-right) {{
    height:100%; min-height:0; }}
  .st-key-col-left, .st-key-col-center, .st-key-col-right {{ height:100%; min-height:0; overflow-y:auto; overflow-x:hidden;
    padding-right:0.3rem; }}
  .st-key-col-center, .st-key-col-right {{ border-left:1px solid {LINE}; padding-left:0.7rem; }}
}}
@media not all and {DESKTOP} {{
  .st-key-topbar [data-testid="stHorizontalBlock"], .st-key-bedstrip [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap; }}
  .st-key-topbar [data-testid="stColumn"] {{ flex:1 1 auto !important; width:auto !important; }}
  .st-key-bedstrip [data-testid="stColumn"] {{ flex:0 0 4.6rem !important; width:4.6rem !important; }}
  .sl-pillars, .sl-scores {{ grid-template-columns:1fr !important; }}
}}

/* ---------- patient header and freshness ------------------------------------------ */
.sl-patient {{ display:flex; align-items:baseline; gap:0.6rem; flex-wrap:wrap; }}
.sl-patient .bed {{ font-family:{FONT_NUMERAL}; font-size:2.2rem; font-weight:600; line-height:1; }}
.sl-patient .meta {{ color:{MUTED}; font-size:0.9rem; }}
.sl-fresh {{ display:flex; gap:0.45rem; align-items:flex-start; font-size:0.88rem; padding:0.25rem 0.5rem; border-radius:3px;
  border:1px solid {LINE}; line-height:1.35; margin-top:0.25rem; }}
.sl-fresh.current {{ color:#9BE7B8; border-color:#1E4A33; }}
.sl-fresh.gap, .sl-fresh.waiting {{ color:#FFE38A; border-color:#5C4E12; }}
.sl-fresh.ended {{ color:#fff; background:#5A1A16; border-color:#FF3B30; font-weight:600; }}
.sl-fresh small {{ display:block; color:{MUTED}; font-weight:400; font-size:0.8rem; }}
.sl-fresh.ended small {{ color:#FFD0CC; }}

/* ---------- vital sign numerics --------------------------------------------------- */
.sl-vitals {{ display:grid; grid-template-columns:1fr 1fr; gap:0 0.9rem; margin-top:0.2rem; }}
.sl-vital {{ border-top:1px solid {LINE}; padding:0.2rem 0 0.15rem; min-width:0; }}
.sl-vital .top {{ display:flex; justify-content:space-between; align-items:baseline; font-size:0.85rem; font-weight:600; }}
.sl-vital .top .unit {{ color:{MUTED}; font-weight:400; }}
.sl-vital .val {{ font-family:{FONT_NUMERAL}; font-weight:600; font-size:calc(1.4rem + 2.6vh); line-height:1;
  font-variant-numeric:tabular-nums; display:flex; align-items:baseline; gap:0.35rem; white-space:nowrap; }}
.sl-vital .val small {{ font-size:0.5em; opacity:0.85; }}
.sl-vital .flag {{ font-family:{FONT_TEXT}; font-size:0.72rem; font-weight:700; padding:0.05rem 0.35rem; border-radius:2px;
  background:#FFD60A; color:#1A1500; align-self:center; }}
.sl-vital .age {{ color:{MUTED}; font-size:0.75rem; min-height:1.05rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sl-vital.expired .val {{ opacity:0.38; }}
.sl-vital.expired .age {{ color:#FFE38A; }}
.sl-vital svg {{ display:block; width:100%; height:calc(0.8rem + 2.2vh); }}

/* ---------- screening scores ------------------------------------------------------ */
.sl-scores {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:0.8rem; }}
.sl-score {{ border-top:2px solid {LINE}; padding-top:0.2rem; min-width:0; }}
.sl-score.met {{ border-top-color:#5AC8FA; }}
.sl-score .name {{ font-size:0.85rem; color:{MUTED}; display:flex; justify-content:space-between; gap:0.4rem; }}
.sl-score .name b {{ color:{INK}; }}
.sl-score .name span {{ white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sl-score .n {{ font-family:{FONT_NUMERAL}; font-size:2rem; font-weight:600; line-height:1.05; }}
.sl-score .n small {{ font-size:0.5em; color:{MUTED}; }}
.sl-dots {{ display:flex; flex-wrap:wrap; gap:0.25rem; margin-top:0.2rem; }}
.sl-dot {{ font-size:0.75rem; padding:0 0.35rem; border-radius:2px; border:1px solid {LINE}; color:{MUTED}; white-space:nowrap; line-height:1.5; }}
.sl-dot.yes {{ background:#12313F; border-color:#5AC8FA; color:#D6F1FF; }}
.sl-dot.unknown {{ border-style:dashed; }}

/* ---------- timeline chart: height follows the screen ------------------------------ */
.st-key-chartbox {{ height:clamp(14rem, 33vh, 30rem); }}
.st-key-chartbox [data-testid="stElementContainer"], .st-key-chartbox [data-testid="stPlotlyChart"],
.st-key-chartbox [data-testid="stFullScreenFrame"] {{ height:100%; }}

/* ---------- three pillars --------------------------------------------------------- */
.sl-pillars {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:0.8rem; }}
.sl-pillar {{ min-width:0; }}
.sl-pillar h4 {{ font-size:0.86rem; font-weight:700; margin:0 0 0.2rem; padding:0.15rem 0; border-bottom:1px solid {LINE}; color:{INK}; }}
.sl-find {{ display:flex; gap:0.4rem; font-size:0.92rem; line-height:1.35; padding:0.08rem 0; }}
.sl-find .mark {{ width:0.9rem; flex:none; text-align:center; }}
.sl-find > span:last-child {{ min-width:0; overflow-wrap:anywhere; }}
.sl-find.present {{ color:{INK}; }}
.sl-find.present .mark {{ color:#FFD60A; }}
.sl-find.present.critical .mark {{ color:#FF3B30; }}
.sl-find.absent {{ color:#5F7382; }}
.sl-find.unknown {{ color:{MUTED}; font-style:italic; }}
.sl-find small {{ color:{MUTED}; font-style:normal; }}

/* ---------- AI co-pilot ----------------------------------------------------------- */
.sl-banner {{ border-radius:4px; padding:0.5rem 0.7rem; }}
.sl-banner .row {{ display:flex; justify-content:space-between; align-items:flex-start; gap:0.8rem; }}
.sl-banner .row > div:first-child {{ min-width:0; }}
.sl-banner .tier {{ font-size:1.15rem; font-weight:700; line-height:1.25; }}
.sl-banner .risk {{ font-family:{FONT_NUMERAL}; font-size:2.8rem; font-weight:600; line-height:0.95; text-align:right; white-space:nowrap; }}
.sl-banner .cap {{ font-size:0.9rem; opacity:0.92; line-height:1.35; }}
.sl-gauge {{ position:relative; height:0.45rem; border-radius:2px; background:rgba(127,127,127,0.35); margin:0.4rem 0 0.25rem; }}
.sl-gauge i {{ position:absolute; left:0; top:0; bottom:0; border-radius:2px; background:currentColor; }}
.sl-gauge b {{ position:absolute; top:-0.25rem; bottom:-0.25rem; width:2px; background:currentColor; }}
.sl-why {{ font-size:0.95rem; line-height:1.4; margin-top:0.2rem; }}
.sl-summary {{ border-left:3px solid #4FD1FF; padding:0.1rem 0 0.1rem 0.55rem; }}
.sl-summary p {{ font-size:0.95rem; line-height:1.45; margin:0 0 0.2rem !important; }}
.sl-summary p:first-child {{ font-weight:700; }}
.sl-note {{ color:{MUTED}; font-size:0.76rem; line-height:1.35; }}
.sl-list {{ margin:0; padding:0; list-style:none; }}
.sl-list li {{ display:grid; grid-template-columns:auto minmax(0, 1fr); gap:0.05rem 0.5rem; padding:0.22rem 0;
  border-top:1px solid {LINE}; font-size:1rem; line-height:1.35; }}
.sl-list li small {{ grid-column:2; color:{MUTED}; font-size:0.84rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sl-tag {{ font-size:0.7rem; font-weight:700; padding:0 0.35rem; border-radius:2px; align-self:start; margin-top:0.12rem; white-space:nowrap; }}
.sl-steps {{ margin:0; padding:0; }}
.sl-steps details {{ border-top:1px solid {LINE}; padding:0.22rem 0; font-size:1rem; line-height:1.35; }}
.sl-steps details.done {{ color:{MUTED}; }}
.sl-steps details.done summary .no {{ color:#46E08A; }}
.sl-steps summary {{ display:grid; grid-template-columns:1.4rem minmax(0, 1fr); gap:0.4rem; cursor:pointer; list-style:none; }}
.sl-steps summary::-webkit-details-marker {{ display:none; }}
.sl-steps summary .no {{ font-family:{FONT_NUMERAL}; font-size:1.05rem; font-weight:600; color:{MUTED}; text-align:right; line-height:1.2; }}
.sl-steps summary small {{ display:block; color:{MUTED}; font-size:0.84rem; }}
.sl-steps details[open] summary .no {{ color:#4FD1FF; }}
.sl-steps details > div {{ margin:0.2rem 0 0.1rem 1.8rem; color:#C7D2DA; font-size:0.92rem; }}
.sl-off {{ color:{MUTED}; font-size:0.86rem; padding:0.2rem 0; }}
.sl-disclaimer {{ color:{MUTED}; font-size:0.74rem; border-top:1px solid {LINE}; padding-top:0.3rem; margin-top:0.3rem; }}

/* ---------- next action, bundle clock ---------------------------------------------- */
.sl-next {{ border-radius:4px; padding:0.45rem 0.7rem; border:2px solid #4FD1FF; background:#06202B; }}
.sl-next.overdue {{ border-color:#FF3B30; background:#3A0D0A; }}
.sl-next .lbl {{ display:inline-block; font-size:0.8rem; font-weight:700; letter-spacing:0.02em; color:#4FD1FF; margin-right:0.5rem; }}
.sl-next.overdue .lbl {{ color:#FF8A80; }}
.sl-next b {{ display:block; font-size:1.55rem; line-height:1.25; color:#fff; }}
.sl-next small {{ display:block; color:#C7D2DA; font-size:0.86rem; line-height:1.35; margin-top:0.15rem; }}
.sl-bundle .t0 {{ font-size:0.95rem; font-weight:700; margin-bottom:0.15rem; }}
.sl-bundle ul {{ margin:0; padding:0; list-style:none; }}
.sl-bundle li {{ display:flex; gap:0.5rem; border-top:1px solid {LINE}; padding:0.2rem 0; font-size:1rem; line-height:1.35; }}
.sl-bundle li .mk {{ width:1.1rem; flex:none; text-align:center; font-weight:700; }}
.sl-bundle li em {{ font-style:normal; font-size:0.84rem; color:{MUTED}; margin-left:0.3rem; }}
.sl-bundle li small {{ display:block; color:{MUTED}; font-size:0.84rem; }}
.sl-bundle li.done .mk, .sl-bundle li.late .mk {{ color:#46E08A; }}
.sl-bundle li.overdue {{ color:#FFB3AD; }}
.sl-bundle li.overdue .mk, .sl-bundle li.overdue em {{ color:#FF3B30; font-weight:700; }}
.sl-bundle li.due .mk {{ color:#FFD60A; }}
.sl-bundle li.individual .mk {{ color:#5AC8FA; }}

/* ---------- wall display: read from 1.5 m (16 arcmin ≈ 36 px characters on a 24" 1080p screen) */
.sl-wall {{ display:grid; gap:0.8rem; }}
.sl-card {{ border-radius:6px; padding:0.7rem 0.9rem; min-width:0; }}
.sl-card .top {{ display:flex; justify-content:space-between; align-items:baseline; gap:0.6rem; }}
.sl-card .bed {{ font-family:{FONT_NUMERAL}; font-size:3.4rem; font-weight:600; line-height:1; }}
.sl-card .risk {{ font-family:{FONT_NUMERAL}; font-size:2.6rem; font-weight:600; line-height:1; }}
.sl-card .tier {{ font-size:2.3rem; font-weight:700; line-height:1.2; margin-top:0.2rem; }}
.sl-card .act {{ font-size:2.3rem; font-weight:700; line-height:1.2; margin-top:0.3rem; overflow-wrap:anywhere;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }}
.sl-wall-rest {{ display:grid; grid-template-columns:repeat(7, minmax(0, 1fr)); gap:0.5rem; margin-top:0.6rem; }}
.sl-mini {{ border-radius:4px; padding:0.3rem 0.5rem; display:flex; flex-wrap:wrap; align-items:baseline; gap:0 0.5rem; min-width:0; }}
.sl-mini b {{ font-family:{FONT_NUMERAL}; font-size:1.6rem; font-weight:600; }}
.sl-mini span {{ font-family:{FONT_NUMERAL}; font-size:1.3rem; }}
.sl-mini small {{ flex-basis:100%; font-size:0.95rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sl-card .act.overdue {{ text-decoration:underline; text-decoration-thickness:3px; }}
.sl-card .clk {{ font-family:{FONT_NUMERAL}; font-size:2.3rem; font-weight:600; margin-top:0.2rem; }}
.sl-card .pid {{ font-size:1.1rem; opacity:0.85; margin-top:0.3rem; }}
.sl-card.ended {{ opacity:0.6; border-style:dotted !important; }}
.st-key-wallview {{ overflow-y:auto; }}
@media {DESKTOP} {{ .st-key-wallview {{ flex:1 1 auto; min-height:0; }} }}

/* ---------- bedside input --------------------------------------------------------- */
.st-key-bedside {{ border-top:1px solid {LINE}; padding-top:0.3rem; margin-top:0.2rem; }}
.st-key-bedside [data-testid="stWidgetLabel"] p {{ font-size:0.82rem; color:{MUTED}; font-weight:600; }}
.st-key-bedside [data-testid="stButtonGroup"] button {{ min-height:1.8rem; padding:0.05rem 0.6rem; }}
.st-key-bedside [data-testid="stButtonGroup"] button p {{ font-size:0.84rem; }}
.st-key-bedside [data-testid="stCheckbox"] p {{ font-size:0.82rem; }}

@media (prefers-reduced-motion: no-preference) {{
  .sl-banner.high {{ animation:sl-pulse 1.1s steps(2, jump-none) infinite; }}
}}
@keyframes sl-pulse {{ 50% {{ box-shadow:0 0 0 2px #FF3B30; }} }}
</style>
"""


# Emitted at the top of the render pass in which the displayed patient or admission changes.
# Streamlit replaces the workspace element by element; until an element is redrawn it still
# holds the previous patient's content (marked data-stale). Hiding stale elements during that
# pass means no frame can show one patient's name next to another patient's alarm.
SWITCH_CSS = ('<style>.st-key-workspace [data-stale="true"] '
              '{ visibility:hidden !important; }</style>')


def bed_strip_css(tiles, selected_patient: str) -> str:
    """Per-bed button colours. The tier is also in the button text as a glyph."""
    rules = []
    for tile in tiles:
        # Two classes beat the generic `.stButton button` rule whatever the order of the style blocks.
        selector = f".st-key-bedstrip .st-key-bed-{tile.bed} button"
        if tile.vacant:
            rules.append(f"{selector} {{ border-style:dashed; color:{MUTED}; }}")
            continue
        color = TIER_COLOR[tile.tier]
        if tile.tier is Tier.NORMAL:
            rules.append(f"{selector} {{ border-color:#2A3945; }}")
        else:
            rules.append(f"{selector} {{ background:{color}; border-color:{color}; }} "
                         f"{selector} p {{ color:{TIER_INK[tile.tier]}; }}")
        if not tile.status.is_live and tile.status.code != "waiting":
            rules.append(f"{selector} {{ opacity:0.55; border-style:dotted; }}")
        if tile.patient_id == selected_patient:
            rules.append(f"{selector} {{ outline:2px solid #FFFFFF; outline-offset:1px; opacity:1; }}")
    return "<style>" + "\n".join(rules) + "</style>"
