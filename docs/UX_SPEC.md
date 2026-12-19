# Smart ICU monitor: screen specification

Research Prototype — Not for Clinical Use.

## Who reads it and what they need in three seconds

An intern or ICU nurse glancing at a wall screen or a bedside PC: which bed needs me, is the data
live, why is it flagged, what do I send and do next.

## Layout (16:9; on desktops the page never scrolls, the three columns scroll inside themselves)

```
┌ SepsisLens · ward · model │ ▶เริ่ม ⏸หยุด ⏭+1 ชม. ↻เริ่มใหม่ │ ⚙ 4 เตียง · v2 ▾ │ ⋯ เพิ่มเติม ▾ │ ◆1 ▲1 ◔1 · ชั่วโมงที่ 9 ┐
├ bed strip: one button per bed (glyph + bed number + risk); colour = tier; ‖ and dimmed = data ended  ┤
├ LEFT 26 %               │ CENTRE 41 %                         │ RIGHT 33 %  AI co-pilot                 ┤
│ เตียง 01 · id · age     │ SIRS 3–4/4  qSOFA 2/3  SOFA ≥1      │ tier banner: label, risk %, gauge,      │
│ data-freshness badge    │ (criteria chips: ✓ met, ? unknown)  │   first-alert stamp, reasons            │
│ HR      MAP             │ timeline (height follows screen):   │ [รับทราบ AI] [รับทราบ SIRS] [รายละเอียด] │
│ SBP/DBP RR              │   AI risk vs threshold, SIRS count, │ สรุปส่งเวร (3 lines)                     │
│ SpO₂    Temp            │   lab events (latest value labelled)│ ทำไมโมเดลจึงให้คะแนนนี้                  │
│ (numerals + 24 h spark) │ three pillars of findings           │ ส่งตรวจเพิ่มเติม (by urgency)            │
│ bedside pills, GCS, kg  │   ● present  ? not assessed  – no   │ SSC 2026 steps (tap a step for detail)  │
└─────────────────────────┴─────────────────────────────────────┴ disclaimer ─────────────────────────────┘
```

**Ward set-up menu (⚙):** bed count 4 / 8 / 12 / 20 or a custom 1–20; the AI model (v2 high
sensitivity, v2 strict false-alarm budget, V1 frozen reference) with each one's test-set detection
and false-alert rates; "เริ่มหอผู้ป่วยใหม่"; seconds per ICU hour; auto-advance. "เริ่มใหม่" in the top
bar does the same as the menu button: a clean ward from the set-up choices, every bed from hour 1,
the same curated patients in the same beds (`simulation.demo_roster`). Earlier wards stay in the
database. "+1 ชม." works while paused or before starting, so a presenter can walk hour by hour.

**More menu (⋯):** discharge / admit (bed management), recorder name for the audit log, model
fingerprint and threshold, audit hash-chain check, a fresh database file, optional Gemini key.

Verified with `scripts/ui_audit.py` in Chrome at 1920×1080 and 1366×768 on 2026-11-12: no
overlapping text or blocks, no raw HTML or icon names shown as text, no clipped text, workspace
98.5–98.7 % of the width and within 5–6 px of the bottom edge, no page errors, and clicking beds while
the ward runs never advances the clock. Screenshots: `docs/screenshots/`. Below 1100 px wide the
columns stack and the page scrolls.

## Visual rules

- True black screen, thin dividers instead of cards, as on a patient monitor. Type scales with the
  screen (12–16 px base) so the same layout fills a laptop and a wall display.
- One colour per parameter: heart rate green, SpO₂ cyan, pressures red, respiration yellow,
  temperature amber. Numerals in Bahnschrift, text in Leelawadee UI: both ship with Windows, so the
  screen needs no internet (fallbacks cover macOS).
- Colour blocks are reserved for alert tiers:

  | Tier | Colour | Glyph | Thai label |
  | --- | --- | --- | --- |
  | Critical | red | ◆ | วิกฤต: สงสัย Septic shock |
  | Warning | yellow | ▲ | เตือน Sepsis ระยะเริ่มต้น |
  | Watch | cyan | ◔ | เฝ้าระวัง |
  | Normal | none | ○ | ปกติ |

  Every tier has its own glyph and wording, so it reads without colour vision. The critical banner
  pulses unless the system asks for reduced motion.
- Three states of a fact are always distinguishable: present (●), assessed and absent (–), not
  assessed or not measured (? in italics). Missing never looks normal.

## Data freshness (the p000009 lesson)

| State | Badge | What changes on screen |
| --- | --- | --- |
| Live | green "ข้อมูลเป็นปัจจุบัน" | — |
| Record ended | red "สิ้นสุดข้อมูล (End of Stream) · ข้อมูลล่าสุด ICU ชม.ที่ X" | bed button dotted and dimmed with ‖; banner says the value is not current; workup and treatment advice withheld |
| Gap | yellow "ไม่มีข้อมูลใหม่ N ชม." | same as ended |
| Waiting | yellow "รอข้อมูลชั่วโมงแรก" | no scores yet |

The badge also lists key labs that are older than 24 h or never measured, and how many monitored
values are still inside their validity window. A vital sign older than its window is drawn dimmed
with "ค่าเก่า N ชม.".

## The risk number

With a calibrator: the calibrated hourly probability (for example 3.9 %), its relation to the alert
threshold, and its ratio to the average rate in the calibration data. Without one: the raw score,
labelled "ยังไม่ใช่ความน่าจะเป็น". The gauge shows the value against a threshold tick.

## Bedside input

Pills for symptoms and findings (drowsy/confused, dyspnoea, worsening, oliguria, abnormal chest
X-ray, mottled skin) and for the clinician's judgement (suspected infection, respiratory support,
vasopressor); a tick "assessed: unselected means absent"; GCS, weight and height in a popover. Each
change is saved with the recorder's name, updates qSOFA, SOFA, pillars, tier, workup and treatment
at once, and never changes the AI score.

## Alert-fatigue choices

One AI alert and one SIRS alert per admission; acknowledging is one click and is audited; no
pop-ups or sound; nothing is recommended for a patient with no signal; treatment steps appear only
after a positive screen.

## Not done

No user study with doctors or nurses has been run. Sound alarms, a multi-ward overview, a
print/export of the handover summary and an English interface do not exist yet. With 20 beds one
simulated hour takes about 1 s to compute, so speeds below about 1.5 s per hour will lag.
