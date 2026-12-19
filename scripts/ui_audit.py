"""Real-browser audit of the monitor: layout, text collisions, icon leaks, load time, screenshots.

    python scripts/ui_audit.py                 # starts its own server on a scratch database
    python scripts/ui_audit.py --out docs/screenshots

Needs `pip install playwright` and an installed Chrome or Edge (no browser download).

What it does, at 1920x1080 and 1366x768:
  1. starts `run_monitor.py` with a copy of configs/ whose database lives in a temp folder
  2. measures time from navigation to a fully drawn screen (cold browser, warm server)
  3. walks a demo: ward set-up (4 and 20 beds) -> pre-alert -> critical sepsis alert ->
     bedside symptom ticked -> a patient whose record has ended
  4. at every step runs a DOM audit in the page and saves a screenshot:
       raw HTML tags or entities visible as text
       Material icon names visible as text (font fallback)
       visible text boxes overlapping other visible text boxes (DOM text and chart text)
       major blocks overlapping (top-bar items, bed buttons, the three columns, chart, pillars)
       text cut off without an ellipsis
       page scrolling on a desktop screen, workspace not filling >= 95 % width / to the bottom
  5. writes audit.json; exit code 1 if any issue was found
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWPORTS = ((1920, 1080), (1366, 768))

AUDIT_JS = r"""
() => {
  const vw = innerWidth, vh = innerHeight, issues = [], info = {};
  const app = document.querySelector('[data-testid="stApp"]');
  // Visible to a person: not display:none / hidden / transparent, not clipped to nothing (a11y skip links).
  const shown = el => {
      if (el.checkVisibility && !el.checkVisibility({contentVisibilityAuto: true, opacityProperty: true, visibilityProperty: true})) return false;
      if (el.closest('details:not([open])') && !el.closest('summary')) return false;
      for (let a = el; a && a !== document.body; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) < 0.05) return false;
      if (cs.position === 'absolute' && /rect\(0(px)?,? 0(px)?,? 0(px)?,? 0(px)?\)/.test(cs.clip)) return false; }
      const r = el.getBoundingClientRect(); return r.width > 1 && r.height > 1; };
  const clip = (el, b) => { let x1 = b.left, y1 = b.top, x2 = b.right, y2 = b.bottom;
      for (let a = el; a && a !== document.documentElement; a = a.parentElement) {
        const cs = getComputedStyle(a);
        if (/(auto|scroll|hidden|clip)/.test(cs.overflowX + cs.overflowY)) { const r = a.getBoundingClientRect();
          x1 = Math.max(x1, r.left); y1 = Math.max(y1, r.top); x2 = Math.min(x2, r.right); y2 = Math.min(y2, r.bottom); } }
      x1 = Math.max(x1, 0); y1 = Math.max(y1, 0); x2 = Math.min(x2, vw); y2 = Math.min(y2, vh);
      return (x2 - x1 > 1 && y2 - y1 > 1) ? {x1, y1, x2, y2} : null; };
  const label = el => (el.className && el.className.baseVal === undefined ? String(el.className) : el.tagName).slice(0, 60);

  // ---- visible text nodes outside charts
  const walker = document.createTreeWalker(app, NodeFilter.SHOW_TEXT);
  const texts = [];
  while (walker.nextNode()) {
    const n = walker.currentNode, s = n.textContent.trim(), el = n.parentElement;
    if (!s || !el || el.closest('style,script,noscript,svg,[data-testid="stTooltipContent"]')) continue;
    if (!shown(el)) continue;
    texts.push(n);
  }
  info.text_nodes = texts.length;

  // 1. raw HTML / entities shown as text
  for (const n of texts) if (/<\/?[a-zA-Z][\w-]*[\s>\/]|&(lt|gt|amp|nbsp|quot);/.test(n.textContent))
    issues.push({type: 'raw-html', text: n.textContent.trim().slice(0, 80)});

  // 2. icon names shown as text
  const iconName = /^[a-z][a-z0-9]*(_[a-z0-9]+)+$|^(info|done|tune|pause|check|close|menu|search)$/;
  for (const n of texts) { const s = n.textContent.trim();
    if (iconName.test(s) && !/Material/i.test(getComputedStyle(n.parentElement).fontFamily))
      issues.push({type: 'icon-leak', text: s, font: getComputedStyle(n.parentElement).fontFamily.slice(0, 40)}); }

  // 3. overlapping text boxes (each line box of each text node, clipped to scroll containers)
  const boxes = [];
  for (const n of texts) { const range = document.createRange(); range.selectNodeContents(n);
    for (const b of range.getClientRects()) { if (b.width < 2 || b.height < 2) continue;
      const c = clip(n.parentElement, b); if (c) boxes.push({c, el: n.parentElement, t: n.textContent.trim().slice(0, 40)}); } }
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
    const a = boxes[i], b = boxes[j]; if (a.el === b.el) continue;
    const w = Math.min(a.c.x2, b.c.x2) - Math.max(a.c.x1, b.c.x1), h = Math.min(a.c.y2, b.c.y2) - Math.max(a.c.y1, b.c.y1);
    if (w > 2 && h > 3) issues.push({type: 'text-overlap', a: a.t, b: b.t, w: Math.round(w), h: Math.round(h)}); }

  // 4. chart text (annotations, ticks, data labels) overlapping each other
  for (const plot of document.querySelectorAll('.js-plotly-plot')) {
    const items = [...plot.querySelectorAll('text')].filter(t => t.textContent.trim() && shown(t))
      .map(t => ({r: t.getBoundingClientRect(), t: t.textContent.trim().slice(0, 30)}));
    for (let i = 0; i < items.length; i++) for (let j = i + 1; j < items.length; j++) {
      const a = items[i].r, b = items[j].r;
      const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (w > 2 && h > 3) issues.push({type: 'chart-text-overlap', a: items[i].t, b: items[j].t}); } }

  // 5. major blocks overlapping siblings
  const groups = {
    topbar: [...document.querySelectorAll('.st-key-topbar [data-testid="stColumn"]')],
    beds: [...document.querySelectorAll('.st-key-bedstrip button')],
    columns: [...document.querySelectorAll('.st-key-col-left, .st-key-col-center, .st-key-col-right')],
    center: [...document.querySelectorAll('.st-key-col-center .sl-scores, .st-key-col-center .st-key-chartbox, .st-key-col-center .sl-pillars')],
    right: [...document.querySelectorAll('.st-key-col-right .sl-banner, .st-key-col-right [data-testid="stHorizontalBlock"], .st-key-col-right .sl-summary')],
    bars: [...document.querySelectorAll('.st-key-topbar, .st-key-bedstrip, .st-key-workspace')],
  };
  for (const [name, els] of Object.entries(groups)) {
    const rs = els.filter(shown).map(e => ({e, r: e.getBoundingClientRect()}));
    for (let i = 0; i < rs.length; i++) for (let j = i + 1; j < rs.length; j++) {
      const a = rs[i].r, b = rs[j].r;
      const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (w > 1 && h > 1) issues.push({type: 'block-overlap', group: name, a: label(rs[i].e), b: label(rs[j].e)}); } }

  // 6. text cut off without an ellipsis
  for (const el of app.querySelectorAll('p, span, div, b, small, li, summary')) {
    if (!shown(el) || el.closest('svg, [data-testid="stTooltipContent"]')) continue;
    const direct = [...el.childNodes].some(c => c.nodeType === 3 && c.textContent.trim());
    if (!direct) continue;
    const cs = getComputedStyle(el);
    if (/(hidden|clip)/.test(cs.overflowX) && el.scrollWidth > el.clientWidth + 1 && cs.textOverflow !== 'ellipsis')
      issues.push({type: 'clipped-text', text: el.textContent.trim().slice(0, 50), over: el.scrollWidth - el.clientWidth}); }

  // 7. screen fill
  const main = document.querySelector('[data-testid="stMain"]');
  info.page_scrolls = main ? main.scrollHeight > main.clientHeight + 1 : null;
  info.horizontal_scroll = document.documentElement.scrollWidth > vw + 1;
  const cols = ['.st-key-col-left', '.st-key-col-center', '.st-key-col-right'].map(s => document.querySelector(s));
  if (cols.every(Boolean)) {
    const l = cols[0].getBoundingClientRect(), r = cols[2].getBoundingClientRect();
    info.workspace_width_fraction = +((r.right - l.left) / vw).toFixed(3);
    info.workspace_bottom_gap_px = Math.round(vh - Math.max(...cols.map(c => c.getBoundingClientRect().bottom)));
    info.column_scroll = cols.map(c => c.scrollHeight > c.clientHeight + 1);
    const desktop = vw >= 1100 && vh >= 600;
    if (desktop && info.page_scrolls) issues.push({type: 'page-scrolls'});
    if (info.horizontal_scroll) issues.push({type: 'horizontal-scroll'});
    if (info.workspace_width_fraction < 0.95) issues.push({type: 'width-fill', value: info.workspace_width_fraction});
    if (desktop && (info.workspace_bottom_gap_px > 16 || info.workspace_bottom_gap_px < -1))
      issues.push({type: 'height-fill', gap_px: info.workspace_bottom_gap_px});
  }
  info.fonts = [...new Set([...document.fonts].filter(f => f.status === 'loaded').map(f => f.family))];
  return {issues, info};
}
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port: int, workdir: Path) -> subprocess.Popen:
    configs = workdir / "configs"
    shutil.copytree(ROOT / "configs", configs)
    app_yaml = configs / "app.yaml"
    text = app_yaml.read_text(encoding="utf-8")
    runs = (workdir / "runs").as_posix()
    text = re.sub(r"^database_dir:.*$", f"database_dir: \"{runs}\"", text, flags=re.M)
    app_yaml.write_text(text, encoding="utf-8")
    env = dict(os.environ, SEPSISLENS_CONFIG=str(app_yaml), PYTHONIOENCODING="utf-8")
    log = open(workdir / "server.log", "w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, str(ROOT / "run_monitor.py"), "--server.port", str(port),
                                "--server.headless", "true"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1)
            return process
        except Exception:
            if process.poll() is not None:
                raise RuntimeError((workdir / "server.log").read_text(encoding="utf-8"))
            time.sleep(0.5)
    process.kill()
    raise RuntimeError("server did not start")


class Demo:
    def __init__(self, page, out: Path, tag: str, report: dict):
        self.page, self.out, self.tag, self.report = page, out, tag, report

    def idle(self, extra_ms: int = 400) -> None:
        try:
            self.page.wait_for_selector('[data-testid="stApp"][data-test-script-state="notRunning"]', timeout=20000)
        except Exception:
            pass
        self.page.wait_for_timeout(extra_ms)

    def hour(self) -> int:
        return int(self.page.locator(".sl-clock .hour b").inner_text())

    def advance_to(self, target: int) -> None:
        while self.hour() < target:
            before = self.hour()
            self.page.locator(".st-key-sl-step button:visible").first.click()
            self.page.wait_for_function(f"() => +document.querySelector('.sl-clock .hour b').textContent > {before}",
                                        timeout=20000)
            self.idle(150)

    def select_bed(self, bed: str) -> None:
        self.page.locator(f".st-key-bed-{bed} button:visible").first.click()
        self.idle()

    def setup_ward(self, beds: str, model_label: str | None = None) -> None:
        self.page.get_by_role("button", name=re.compile(r"เตียง ·")).first.click()
        self.page.wait_for_selector('[data-testid="stPopoverBody"]')
        self.page.get_by_role("radio", name=f"{beds} เตียง", exact=True).click()
        self.idle()
        if model_label:
            self.page.get_by_text(model_label, exact=True).click()
            self.idle()

    def create_ward(self, beds: str) -> None:
        self.page.get_by_role("button", name=f"เริ่มหอผู้ป่วยใหม่ {beds} เตียง").click()
        self.idle()
        self.page.keyboard.press("Escape")
        self.page.wait_for_function(
            f"() => document.querySelectorAll('.st-key-bedstrip [data-testid=stElementContainer][class*=st-key-bed-]').length === {int(beds)}",
                                    timeout=30000)
        self.idle()

    def check(self, step: str, note: str) -> dict:
        result = self.page.evaluate(AUDIT_JS)
        path = self.out / f"{self.tag}_{step}.png"
        self.page.screenshot(path=str(path))
        entry = dict(step=step, note=note, hour=self.hour(), screenshot=path.name, **result)
        self.report.setdefault(self.tag, []).append(entry)
        print(f"  {step:<22} hour {entry['hour']:>3}  issues {len(result['issues'])}  "
              f"fill w={result['info'].get('workspace_width_fraction')} gap={result['info'].get('workspace_bottom_gap_px')}",
              flush=True)
        for issue in result["issues"][:6]:
            print("     ", json.dumps(issue, ensure_ascii=False), flush=True)
        return entry


def run(out: Path, channel: str) -> int:
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="sepsislens-audit-"))
    port = free_port()
    started = time.perf_counter()
    server = start_server(port, workdir)
    report = {"server_start_seconds": round(time.perf_counter() - started, 2)}
    url = f"http://127.0.0.1:{port}/"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=channel, headless=True)
            for width, height in VIEWPORTS:
                tag = f"{width}x{height}"
                print(f"{tag}:", flush=True)
                context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1)
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                t0 = time.perf_counter()
                page.goto(url, wait_until="commit")
                page.wait_for_selector(".sl-patient", timeout=60000)
                page.wait_for_selector(".st-key-bedstrip button", timeout=60000)
                report.setdefault("load_seconds", {})[tag] = round(time.perf_counter() - t0, 2)
                demo = Demo(page, out, tag, report)
                demo.idle()
                demo.setup_ward("20")
                demo.check("a1_setup_20_beds", "ward set-up open, 20 beds chosen")
                demo.create_ward("20")
                demo.check("a2_ward_20_beds", "20-bed ward created")
                demo.setup_ward("4")
                demo.create_ward("4")
                demo.check("a3_ward_4_beds_hour0", "clean 4-bed ward at hour 0")
                demo.advance_to(4)
                demo.select_bed("01")
                demo.check("b_pre_alert", "bed 01 before its first AI alert")
                demo.advance_to(9)
                demo.select_bed("01")
                demo.check("c_sepsis_alert", "bed 01 critical: alert, explanation, workup, SSC 2026 steps")
                page.locator(".st-key-bedside").get_by_role("button", name=re.compile("ซึมลง")).click()
                demo.idle(700)
                demo.check("d_bedside_tick", "bedside: drowsy/confused ticked on bed 01")
                page.locator(".sl-steps summary").first.click()
                demo.idle(200)
                demo.check("d2_treatment_detail", "first treatment step opened")
                demo.advance_to(16)
                demo.select_bed("02")
                demo.check("e_end_of_stream", "bed 02 record ended at hour 14")
                demo.select_bed("04")
                demo.check("f_long_stay_bed", "bed 04 long stay with early alert")
                report.setdefault("page_errors", {})[tag] = errors
                # click a bed while running: the clock must not move
                page.locator(".st-key-sl-start button:visible").first.click()
                demo.idle(300)
                page.locator(".st-key-sl-pause button:visible").first.click()
                demo.idle(300)
                before = demo.hour()
                for bed in ("01", "02", "03", "04", "01"):
                    demo.select_bed(bed)
                report.setdefault("bed_click_moves_clock", {})[tag] = demo.hour() != before
                context.close()
            browser.close()
    finally:
        server.kill()
        server.wait(timeout=10)
    issues = sum(len(entry["issues"]) for tag, _ in [(f"{w}x{h}", 0) for w, h in VIEWPORTS] for entry in report.get(tag, []))
    report["total_issues"] = issues
    (out / "audit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"load seconds {report.get('load_seconds')}  total issues {issues}  "
          f"bed click moved clock {report.get('bed_click_moves_clock')}  page errors {report.get('page_errors')}")
    shutil.rmtree(workdir, ignore_errors=True)
    return 1 if issues or any(report.get("bed_click_moves_clock", {}).values()) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "screenshots")
    parser.add_argument("--channel", default="chrome", help="installed browser: chrome or msedge")
    args = parser.parse_args()
    return run(args.out, args.channel)


if __name__ == "__main__":
    raise SystemExit(main())
