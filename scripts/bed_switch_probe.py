"""Bed-switch safety probe: no frame may show two patients at once.

    python scripts/bed_switch_probe.py [out_dir]

Starts the monitor on a scratch database in Chrome (Playwright), advances a 4-bed ward,
then clicks from bed to bed and samples the screen every 25 ms for 2.5 s after each click.
For each sample it reads only what is VISIBLE: patient header, data-status badge, alert
banner and handover summary. A frame is "mixed" when at least one visible part still shows
the previous patient while another part already shows the new one.

Found by the red-team audit (2026-11-12): before the fix, every switch showed the new
patient's header above the previous patient's shock banner for 0.16-0.43 s.
Exit code 1 if any mixed frame is seen.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui_audit as ua  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

PARTS = {"pid": ".sl-patient", "fresh": ".sl-fresh", "banner": ".sl-banner", "summary": ".sl-summary p"}
SAMPLE = """(parts) => {
  const out = {};
  for (const [key, selector] of Object.entries(parts)) {
    const el = [...document.querySelectorAll(selector)].find(e => e.checkVisibility({visibilityProperty: true, opacityProperty: true}));
    let text = el ? el.innerText.replace(/\\s+/g, ' ').trim() : null;
    if (text && key === 'pid') text = (text.match(/p\\d+/) || [text])[0];
    out[key] = text ? text.slice(0, 80) : null;
  }
  return out;
}"""


def classify(frame: dict, before: dict, after: dict) -> set:
    """Which patient each visible part belongs to: 'old', 'new' or nothing (equal/hidden)."""
    owners = set()
    for key in PARTS:
        value = frame[key]
        if value is None or before[key] == after[key]:
            continue
        if value == before[key]:
            owners.add("old")
        elif value == after[key]:
            owners.add("new")
    return owners


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp())
    port = ua.free_port()
    server = ua.start_server(port, work)
    results = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.goto(f"http://127.0.0.1:{port}/", wait_until="commit", timeout=120000)
            page.wait_for_selector(".sl-patient", timeout=60000)
            demo = ua.Demo(page, out, "switch", {})
            demo.idle()
            demo.advance_to(16)
            demo.select_bed("02")
            page.wait_for_timeout(1500)
            for target in ("03", "02", "04", "01", "02", "03"):
                before = page.evaluate(SAMPLE, PARTS)
                frames, start = [], time.perf_counter()
                page.locator(f".st-key-bed-{target} button:visible").first.click()
                while time.perf_counter() - start < 2.5:
                    sample = page.evaluate(SAMPLE, PARTS)
                    sample["t"] = round(time.perf_counter() - start, 3)
                    frames.append(sample)
                    page.wait_for_timeout(25)
                after = frames[-1]
                mixed = [f for f in frames if classify(f, before, after) == {"old", "new"}]
                blank = [f for f in frames if f["pid"] is None]
                results.append(dict(target=target, patient=after["pid"], frames=len(frames), mixed_frames=len(mixed),
                                    first_mixed=mixed[0] if mixed else None,
                                    blank_window_s=[blank[0]["t"], blank[-1]["t"]] if blank else None))
            browser.close()
    finally:
        server.kill()
    report = dict(switches=results, mixed_frames_total=sum(r["mixed_frames"] for r in results))
    (out / "bed_switch_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 1 if report["mixed_frames_total"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
