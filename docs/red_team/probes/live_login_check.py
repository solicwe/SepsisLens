"""Browser check of live mode + local login on scratch copies (test accounts generated here)."""
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import ui_audit as ua  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from sepsislens.adapters.datasets import build_adapter  # noqa: E402
from sepsislens.adapters.datasets.base_adapter import PatientRef  # noqa: E402
from sepsislens.infrastructure import demo_feed  # noqa: E402
from sepsislens.infrastructure.auth import UserStore  # noqa: E402
from sepsislens.infrastructure.config import load_app_config, load_yaml  # noqa: E402

work = Path(tempfile.mkdtemp())
configs = work / "configs"
shutil.copytree(ROOT / "configs", configs)
runs, inbox = work / "runs", work / "inbox"
app = configs / "app.yaml"
text = app.read_text(encoding="utf-8")
text = re.sub(r"^database_dir:.*$", f'database_dir: "{runs.as_posix()}"', text, flags=re.M)
text = text.replace("source: replay", "source: live").replace("mode: demo", "mode: local")
text = text.replace("refresh_seconds: 30", "refresh_seconds: 5")
app.write_text(text, encoding="utf-8")
live_yaml = configs / "datasets" / "live_inbox.yaml"
live_yaml.write_text(live_yaml.read_text(encoding="utf-8").replace("path: live_inbox/*", f'path: "{inbox.as_posix()}/*"'),
                     encoding="utf-8")

# test accounts (generated, never printed)
nurse_pw, doctor_pw = secrets.token_urlsafe(14), secrets.token_urlsafe(14)
store = UserStore(runs / "users.db")
store.add_user("nurse.a", "พว.ทดสอบ", "nurse", nurse_pw)
store.add_user("dr.b", "นพ.ทดสอบ", "doctor", doctor_pw)
store.close()

# demo inbox: 3 patients admitted 9-13 h ago
config = load_app_config()
source = build_adapter(config.dataset, config.root)
codes = demo_feed.loinc_of(load_yaml(live_yaml)["codes"])
now = datetime.now(timezone.utc).replace(tzinfo=None)
for index, entry in enumerate(config.demo_roster[:3]):
    frame = source.load_patient(PatientRef(entry["patient_id"], entry["site"]))
    admit = now - timedelta(hours=13 - 2 * index)
    care = [("antibiotic", admit + timedelta(hours=2), None, "J01DD04"), ("fluid", admit + timedelta(hours=2, minutes=10), 1000, "B05BB01")] if index == 0 else []
    demo_feed.write_patient(inbox, f"LIVE{index + 1}", frame, admit, now, codes, care=care)

port = ua.free_port()
env = dict(os.environ, SEPSISLENS_CONFIG=str(app), PYTHONIOENCODING="utf-8")
log = open(work / "server.log", "w", encoding="utf-8")
server = subprocess.Popen([sys.executable, str(ROOT / "run_monitor.py"), "--server.port", str(port), "--server.headless", "true"],
                          cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
result = {}
READ = r"""() => ({beds: [...document.querySelectorAll('.st-key-bedstrip button')].map(b => b.innerText.replace(/\n/g,' ')),
  header: document.querySelector('.sl-patient')?.innerText.replace(/\n/g,' '),
  clock: document.querySelector('.sl-clock')?.innerText.replace(/\n/g,' '),
  brand: document.querySelector('.sl-brand')?.innerText.replace(/\n/g,' '),
  bundle: document.querySelector('.sl-bundle')?.innerText.replace(/\n/g,' | ').slice(0, 300),
  alerts: [...document.querySelectorAll('[data-testid=stAlert]')].map(e => e.innerText),
  exc: [...document.querySelectorAll('[data-testid=stException]')].map(e => e.innerText.slice(0, 300))})"""
try:
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1)
            break
        except Exception:
            time.sleep(0.5)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(f"http://127.0.0.1:{port}/", wait_until="commit", timeout=120000)
        page.wait_for_selector("text=เข้าสู่ระบบ", timeout=60000)
        page.screenshot(path=str(OUT / "l1_login.png"))
        # wrong password first
        page.get_by_label("ชื่อผู้ใช้").fill("nurse.a")
        page.get_by_label("รหัสผ่าน").fill("wrong-" + secrets.token_hex(4))
        page.get_by_role("button", name="เข้าสู่ระบบ").click()
        page.wait_for_timeout(2500)
        result["wrong_password_message"] = page.locator('[data-testid=stAlert]').all_inner_texts()
        page.get_by_label("ชื่อผู้ใช้").fill("nurse.a")
        page.get_by_label("รหัสผ่าน").fill(nurse_pw)
        page.get_by_role("button", name="เข้าสู่ระบบ").click()
        page.wait_for_selector(".sl-patient", timeout=90000)
        page.wait_for_timeout(3000)
        result["nurse_view"] = page.evaluate(READ)
        result["nurse_suspected_infection_disabled"] = page.locator(".st-key-bedside").get_by_role(
            "button", name=re.compile("แพทย์สงสัยการติดเชื้อ")).first.is_disabled()
        result["nurse_symptom_enabled"] = not page.locator(".st-key-bedside").get_by_role(
            "button", name=re.compile("หอบเหนื่อย")).first.is_disabled()
        result["nurse_ward_setup_absent"] = page.get_by_role("button", name=re.compile("เริ่มใหม่")).count() == 0
        page.screenshot(path=str(OUT / "l2_live_nurse.png"))
        # logout via more menu
        page.locator(".st-key-topbar [data-testid=stPopover] button").filter(has_text="เพิ่มเติม").first.click()
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "l3_user_panel.png"))
        page.get_by_role("button", name="ออกจากระบบ").click()
        page.wait_for_selector("text=เข้าสู่ระบบ", timeout=30000)
        page.get_by_label("ชื่อผู้ใช้").fill("dr.b")
        page.get_by_label("รหัสผ่าน").fill(doctor_pw)
        page.get_by_role("button", name="เข้าสู่ระบบ").click()
        page.wait_for_selector(".sl-patient", timeout=90000)
        page.wait_for_timeout(2500)
        page.locator(".st-key-bedside").get_by_role("button", name=re.compile("แพทย์สงสัยการติดเชื้อ")).first.click()
        page.wait_for_timeout(2500)
        result["doctor_after_tick"] = page.evaluate(READ)
        page.screenshot(path=str(OUT / "l4_live_doctor.png"))
        page.locator(".st-key-sl-view-toggle button").first.click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "l5_live_wall.png"))
        browser.close()
finally:
    server.kill()
    store = UserStore(runs / "users.db")
    result["auth_log"] = [r["event"] for r in store.con.execute("SELECT event FROM auth_log ORDER BY seq")]
    store.close()
    tail = (work / "server.log").read_text(encoding="utf-8")[-1500:]
    result["server_errors"] = [line for line in tail.splitlines() if "Error" in line or "Traceback" in line]
    (OUT / "live_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
