"""Smart ICU single-screen monitor (Streamlit).

Screen map, top to bottom, left to right:
  top bar      product · start / pause / +1 h / restart · ward set-up (beds, model, speed) ·
               more (bed management, audit, Gemini) · tier counts and the ward clock
  bed strip    one button per bed, coloured and marked by tier; dotted when its data ended
  left         patient, data-freshness badge, six vital-sign numerics, bedside input
  centre       SIRS / qSOFA / SOFA, clinical timeline, the three pillars
  right        AI co-pilot: alert banner, the single next action, acknowledge (with a reason),
               care record, handover summary, sepsis bundle clock, why, workup, treatment
  wall view    one large card per bed for a wall screen (top-bar toggle)

Two sources (configs/app.yaml `source`): `replay` (PhysioNet demo, clock controlled by the presenter)
and `live` (the hospital inbox; hours are scored once they have ended, the screen refreshes itself).

Only the hourly timer advances the clock. Clicking a bed, ticking a symptom or opening a
menu never reveals a new hour. The timer is switched off whenever the ward is not running,
so menus stay open and inputs keep focus while paused.
"""
from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

from sepsislens.adapters.datasets import build_adapter
from sepsislens.adapters.datasets.base_adapter import CachedAdapter
from sepsislens.cdss.llm_gemini import DEFAULT_MODEL, GeminiProvider
from sepsislens.domain.alert_policy import ACK_REASON_TH
from sepsislens.domain.bedside import (FLAG_LABEL_TH, FLUID_RISK_FLAGS, INFECTION_SOURCE_TH, VASOPRESSOR_TH,
                                       BedsideAssessment)
from sepsislens.domain.care import CARE_KINDS
from sepsislens.infrastructure import database as db
from sepsislens.infrastructure.auth import ACTIONS, ROLE_TH, ROLES, AuthError, User, UserStore, demo_user
from sepsislens.infrastructure.config import load_app_config
from sepsislens.infrastructure.config import load_yaml
from sepsislens.infrastructure.engine import SepsisEngine
from sepsislens.infrastructure.live import LiveWard
from sepsislens.infrastructure.simulator import ReplaySimulator, demo_patient_specs, session_info, ward_policy
from sepsislens.ml import explainability
from sepsislens.ml.predictor_interface import ExplanationError
from sepsislens.ml.registry import load_predictor

from . import charts, components as html, theme, viewmodel as vm

SYMPTOM_FLAGS = ("altered_mental_status", "dyspnea", "clinical_worsening", "oliguria", "cxr_abnormal", "mottled_skin")
DOCTOR_FLAGS = ("suspected_infection",)
CLINICIAN_FLAGS = ("on_respiratory_support", "on_vasopressor")
RISK_FLAGS = FLUID_RISK_FLAGS
ALL_FLAGS = SYMPTOM_FLAGS + DOCTOR_FLAGS + CLINICIAN_FLAGS + RISK_FLAGS
CUSTOM = "กำหนดเอง"
MAX_BEDS = 20


# ------------------------------------------------------------------ process-wide resources
# Plain module-level caches (not st.cache_resource) so `run_monitor.py` can fill them before the
# server accepts its first browser: the first screen then appears without loading anything.
_LOCK = threading.RLock()
_BASE: dict = {}
_PREDICTORS: dict = {}


def base_resources():
    with _LOCK:
        if "config" not in _BASE:
            config = load_app_config()
            _BASE["adapter"] = CachedAdapter(build_adapter(config.dataset, config.root))
            _BASE["config"] = config
        return _BASE["config"], _BASE["adapter"]


_LIVE: dict = {}


def live_adapter(config):
    """The inbox adapter, re-read only when a file in the inbox was added or changed."""
    dataset = load_yaml(config.config_dir / config.live.get("dataset", "datasets/live_inbox.yaml"))
    pattern = Path(dataset["path"])
    pattern = pattern if pattern.is_absolute() else config.root / pattern
    files = sorted(pattern.parent.glob(pattern.name)) if pattern.parent.is_dir() else []
    signature = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    with _LOCK:
        if _LIVE.get("signature") != signature:
            from sepsislens.adapters.datasets import build_adapter as build
            _LIVE.update(signature=signature, adapter=build(dict(dataset, path=str(pattern)), config.root),
                         files=len(files))
        return _LIVE["adapter"]


def predictor_bundle(model_id: str):
    """Predictor (hash-verified once per process) + its threshold as a probability + base rate."""
    with _LOCK:
        if model_id not in _PREDICTORS:
            config, _ = base_resources()
            predictor = load_predictor(config.model, config.root, model_id)
            threshold_probability = base_rate = None
            if predictor.calibrator is not None:
                threshold_probability = float(predictor.calibrator.transform([predictor.threshold])[0])
                provenance = predictor.calibrator.provenance
                if provenance.get("n_rows"):
                    base_rate = provenance["n_positive_rows"] / provenance["n_rows"]
            _PREDICTORS[model_id] = (predictor, threshold_probability, base_rate)
        return _PREDICTORS[model_id]


def warm(all_models: bool = True) -> dict:
    """Load configuration, every configured model, the demo patients and the chart library.

    Returns timings in seconds. Safe to call more than once.
    """
    timings, start = {}, time.perf_counter()
    config, adapter = base_resources()
    timings["config"] = time.perf_counter() - start
    models = list(config.model.get("models", {})) if all_models else [config.model["active_model"]]
    for model_id in models:
        mark = time.perf_counter()
        predictor = predictor_bundle(model_id)[0]
        timings[f"model {model_id}"] = time.perf_counter() - mark
    mark = time.perf_counter()
    for spec in demo_patient_specs(adapter, MAX_BEDS, config.ward, config.demo_roster):
        from sepsislens.adapters.datasets.base_adapter import PatientRef
        history = adapter.load_patient(PatientRef(spec["patient_id"], spec["site"]))
    predictor.predict_latest(history.iloc[:3])
    timings["patients"] = time.perf_counter() - mark
    mark = time.perf_counter()
    empty = dict(scores=pd.DataFrame(columns=["iculos", "score_raw", "p_calibrated"]),
                 screens=pd.DataFrame(columns=["iculos", "sirs_lower", "sirs_upper"]),
                 labs=pd.DataFrame(columns=["iculos", "lab", "value"]))
    charts.timeline_figure(empty, {}, calibrated=True, threshold_value=3.0).to_plotly_json()
    timings["chart"] = time.perf_counter() - mark
    # Streamlit's first element of a process calls inspect.stack(), which resolves the file of every
    # loaded module (~2,400 here, ~3 s on Windows). Doing it now fills inspect's module-file cache.
    mark = time.perf_counter()
    import inspect

    import streamlit.emojis  # noqa: F401  (imported lazily by the first labelled widget)
    inspect.stack()
    timings["streamlit"] = time.perf_counter() - mark
    timings["total"] = time.perf_counter() - start
    return timings


def model_label(model_id: str) -> str:
    entry = base_resources()[0].model.get("models", {}).get(model_id, {})
    return entry.get("label_th", model_id)


def model_caption(model_id: str) -> str:
    """Test-set behaviour of a model choice, as recorded by the training pipeline."""
    try:
        test = predictor_bundle(model_id)[0].profile_info.get("test", {})
    except Exception:
        return "โหลดโมเดลไม่ได้"
    if not test:
        return ""
    return (f"ชุดทดสอบ: พบผู้ป่วย sepsis {test['patient_sensitivity_any_time'] * 100:.1f}% · "
            f"เตือนผิด {test['false_alert_patient_rate'] * 100:.1f}% ของผู้ไม่มี sepsis · "
            f"{test['false_alerts_per_100_negative_patient_hours']:.3f} ครั้งต่อ 100 ชม.")


# ------------------------------------------------------------------ session state
def init_state(config) -> None:
    ss = st.session_state
    live_db = config.database_dir / config.live.get("database", "sepsislens-live.db")
    ss.setdefault("sl-db", str(live_db if config.source == "live" else config.default_database))
    ss.setdefault("sl-actor", "ผู้ใช้สาธิต")
    ss.setdefault("sl-speed", float(config.seconds_per_hour))
    ss.setdefault("sl-auto", True)
    ss.setdefault("sl-beds-choice", str(config.default_beds) if config.default_beds in config.bed_counts else CUSTOM)
    ss.setdefault("sl-beds-custom", int(config.default_beds))
    ss.setdefault("sl-model", config.model["active_model"])
    ss.setdefault("sl-silent", False)
    ss.setdefault("sl-view", "patient")
    ss.setdefault("sl-demo-role", "demo")


def chosen_beds() -> int:
    choice = st.session_state.get("sl-beds-choice")
    if choice in (None, CUSTOM):
        return max(1, min(MAX_BEDS, int(st.session_state.get("sl-beds-custom") or 1)))
    return int(choice)


def _database() -> Path:
    return Path(st.session_state["sl-db"]).expanduser()


# ------------------------------------------------------------------ who is using the screen
def current_user() -> User | None:
    """The signed-in user (auth mode local) or the presenter (auth mode demo)."""
    config = base_resources()[0]
    ss = st.session_state
    if config.auth_mode == "demo":
        return demo_user(ss.get("sl-actor"), ss.get("sl-demo-role", "demo"))
    user = ss.get("sl-user")
    if user is not None and time.time() - ss.get("sl-login-at", 0.0) > config.session_hours * 3600:
        ss.pop("sl-user", None)
        ss["sl-login-message"] = "หมดเวลาการใช้งาน กรุณาเข้าสู่ระบบใหม่"
        return None
    return user


def allowed(action: str) -> bool:
    user = current_user()
    return user is not None and base_resources()[0].permissions.can(user.role, action)


def _permit(action: str) -> bool:
    """Callback guard: a control the role may not use is disabled, and refused here as well."""
    if allowed(action):
        return True
    st.session_state["sl-error"] = f"ไม่มีสิทธิ์: {ACTIONS[action]}"
    return False


def _actor() -> str:
    user = current_user()
    if user is None:
        raise AuthError("ยังไม่ได้เข้าสู่ระบบ")
    return user.actor


def _login() -> None:
    config = base_resources()[0]
    ss = st.session_state
    store = UserStore(config.user_db)
    try:
        ss["sl-user"] = store.authenticate(ss.get("sl-login-name", ""), ss.get("sl-login-password", ""))
        ss["sl-login-at"] = time.time()
        ss.pop("sl-login-message", None)
    except AuthError as exc:
        ss["sl-login-message"] = str(exc)
    finally:
        ss["sl-login-password"] = ""
        store.close()


def _logout() -> None:
    _hold()
    st.session_state["sl-full-rerun"] = True          # the whole page must switch to the login screen
    user = st.session_state.pop("sl-user", None)
    if user is not None:
        store = UserStore(base_resources()[0].user_db)
        store.log_logout(user.username)
        store.close()


def login_screen(config) -> None:
    store = UserStore(config.user_db)
    has_users = store.has_users()
    store.close()
    with st.container(key="login"):
        st.html(html.brand(config.hospital_name, config.ward, "เข้าสู่ระบบ"))
        if not has_users:
            st.warning("ยังไม่มีบัญชีผู้ใช้ สร้างได้ด้วยคำสั่ง  python scripts/manage_users.py add <ชื่อผู้ใช้> "
                       "--name \"ชื่อที่แสดง\" --role nurse|doctor|admin")
        with st.form("sl-login-form"):
            st.text_input("ชื่อผู้ใช้", key="sl-login-name")
            st.text_input("รหัสผ่าน", type="password", key="sl-login-password")
            st.form_submit_button("เข้าสู่ระบบ", on_click=_login, type="primary", disabled=not has_users)
        message = st.session_state.get("sl-login-message")
        if message:
            st.error(message)


def open_sim(database: Path, *, new: bool = False) -> ReplaySimulator:
    """Open the ward stored in `database`, or create one from the set-up choices."""
    config, adapter = base_resources()
    if config.source == "live":
        silent = bool(config.live.get("silent", False))
        engine = SepsisEngine(database, predictor_bundle(config.model["active_model"])[0], thresholds=config.thresholds,
                              policy=ward_policy(config.alert_policy, silent))
        try:
            return LiveWard(engine, live_adapter(config), ward=config.ward, silent=silent,
                            close_after_minutes=float(config.live.get("close_after_minutes", 60)))
        except BaseException:
            engine.close()
            raise
    saved, _ = session_info(database)
    model_id = st.session_state["sl-model"] if (new or saved is None) else saved["model_id"]
    silent = bool(st.session_state.get("sl-silent")) if (new or saved is None) else bool(saved.get("silent", False))
    if model_id not in config.model.get("models", {}):
        raise ValueError(f"หอผู้ป่วยนี้ใช้โมเดล {model_id} ซึ่งไม่มีใน configs/model.yaml แล้ว กรุณาเริ่มหอผู้ป่วยใหม่")
    predictor = predictor_bundle(model_id)[0]
    engine = SepsisEngine(database, predictor, thresholds=config.thresholds,
                          policy=ward_policy(config.alert_policy, silent))
    try:
        return ReplaySimulator(
            engine, adapter, new_session=new, silent=silent,
            initial_specs_factory=lambda: demo_patient_specs(adapter, chosen_beds(), config.ward, config.demo_roster))
    except BaseException:
        engine.close()
        raise


# ------------------------------------------------------------------ callbacks
# Every callback sets "sl-hold": the fragment run that follows a click must not reveal an hour.
def _hold() -> None:
    st.session_state["sl-hold"] = True


def _hold_and_reload() -> None:
    """For settings that change the timer itself (speed, auto-advance)."""
    st.session_state["sl-hold"] = True
    st.session_state["sl-full-rerun"] = True


def _lifecycle(method: str) -> None:
    _hold()
    if not _permit("ward_control"):
        return
    try:
        with closing(open_sim(_database())) as sim:
            getattr(sim, method)()
        st.session_state["sl-last-tick"] = time.monotonic()
    except Exception as exc:
        st.session_state["sl-error"] = f"ทำรายการไม่สำเร็จ: {exc}"


def _new_ward() -> None:
    """A clean ward from the set-up choices: same roster, every bed from hour 1. History stays in the file."""
    _hold()
    if not _permit("ward_setup"):
        return
    try:
        with closing(open_sim(_database(), new=True)):
            pass
        for key in ("sl-selected", "sl-explanations", "sl-narratives"):
            st.session_state.pop(key, None)
    except Exception as exc:
        st.session_state["sl-error"] = f"เริ่มหอผู้ป่วยใหม่ไม่สำเร็จ: {exc}"


def _new_database() -> None:
    _hold()
    if not _permit("system"):
        return
    base = base_resources()[0].default_database
    st.session_state["sl-db"] = str(base.with_name(f"{base.stem}-{uuid.uuid4().hex[:8]}.db"))
    st.session_state.pop("sl-selected", None)


def _select(patient_id: str) -> None:
    _hold()
    st.session_state["sl-selected"] = patient_id
    st.session_state["sl-view"] = "patient"


def _toggle_view() -> None:
    _hold()
    st.session_state["sl-view"] = "wall" if st.session_state.get("sl-view") != "wall" else "patient"


def _save_bedside(patient_id: str, admission_id: str) -> None:
    _hold()
    if not _permit("bedside"):
        return
    key = f"{patient_id}-{admission_id}"
    present = (set(st.session_state.get(f"sl-flags-{key}") or []) | set(st.session_state.get(f"sl-clin-{key}") or [])
               | set(st.session_state.get(f"sl-risk-{key}") or []) | set(st.session_state.get(f"sl-doc-{key}") or []))
    assessed = bool(st.session_state.get(f"sl-assessed-{key}"))
    values = {name: True if name in present else (False if assessed else None) for name in ALL_FLAGS}
    if not allowed("suspect_infection"):
        # Only a role with this right may change the doctor's judgement; keep what was recorded.
        values["suspected_infection"] = st.session_state.get(f"sl-prev-si-{key}")
    get = st.session_state.get
    drug = get(f"sl-vaso-{key}")
    if drug and values["on_vasopressor"] is not True:
        values["on_vasopressor"] = True
    try:
        components = [get(f"sl-gcs{c}-{key}") for c in "evm"]
        entry = BedsideAssessment(
            gcs=None if all(c is not None for c in components) else get(f"sl-gcs-{key}"),
            gcs_eye=components[0], gcs_verbal=components[1], gcs_motor=components[2],
            weight_kg=get(f"sl-weight-{key}"), height_cm=get(f"sl-height-{key}"),
            urine_ml=get(f"sl-urine-{key}"), urine_hours=get(f"sl-urineh-{key}") if get(f"sl-urine-{key}") is not None else None,
            crt_seconds=get(f"sl-crt-{key}"), vasopressor_drug=drug or None,
            vasopressor_dose=get(f"sl-vasodose-{key}") if drug else None,
            infection_source=get(f"sl-source-{key}") or None, **values)
        with closing(open_sim(_database())) as sim:
            sim.record_bedside(patient_id, entry, admission_id=admission_id, actor=_actor())
    except Exception as exc:
        st.session_state["sl-error"] = f"บันทึกข้อมูลข้างเตียงไม่สำเร็จ: {exc}"


def _acknowledge(patient_id: str, admission_id: str, reason: str) -> None:
    """One acknowledgement for every active alert (AI and SIRS) of the bed, with the reason given."""
    _hold()
    if not _permit(f"ack_{reason}"):
        return
    try:
        with closing(open_sim(_database())) as sim:
            sim.acknowledge_bed(patient_id, admission_id=admission_id, actor=_actor(), reason=reason,
                                note="รับทราบที่หน้าจอ")
    except Exception as exc:
        st.session_state["sl-error"] = f"รับทราบไม่สำเร็จ: {exc}"


def _void_care(patient_id: str, admission_id: str) -> None:
    """Void a wrongly recorded care entry (kept in the record with who and why)."""
    _hold()
    if not _permit("care_void"):
        return
    key = f"{patient_id}-{admission_id}"
    event_id, reason = st.session_state.get(f"sl-void-{key}"), (st.session_state.get(f"sl-void-reason-{key}") or "").strip()
    if event_id is None or not reason:
        st.session_state["sl-error"] = "เลือกรายการและใส่เหตุผลก่อนยกเลิก"
        return
    try:
        with closing(open_sim(_database())) as sim:
            sim.void_care(patient_id, int(event_id), admission_id=admission_id, actor=_actor(), reason=reason)
        st.session_state[f"sl-void-reason-{key}"] = ""
    except Exception as exc:
        st.session_state["sl-error"] = f"ยกเลิกรายการไม่สำเร็จ: {exc}"


def _record_care(patient_id: str, admission_id: str, kind: str, value_key: str = "") -> None:
    _hold()
    if not _permit("time_zero" if kind == "time_zero" else "care_record"):
        return
    value = st.session_state.get(value_key) if value_key else None
    if value_key and not value:
        st.session_state["sl-error"] = "กรุณาใส่ปริมาตรสารน้ำ (mL) ก่อนบันทึก"
        return
    try:
        with closing(open_sim(_database())) as sim:
            sim.record_care(patient_id, kind, admission_id=admission_id, actor=_actor(),
                            value=None if value is None else float(value))
        if value_key:
            st.session_state[value_key] = None
    except Exception as exc:
        st.session_state["sl-error"] = f"บันทึกการรักษาไม่สำเร็จ: {exc}"


# ------------------------------------------------------------------ optional LLM narrative
class _CachedNarrative:
    """Runs the provider in a worker thread so a slow API never blocks the monitor."""

    def __init__(self, provider):
        self.provider = provider

    def describe(self, facts):
        cache = st.session_state.setdefault("sl-narratives", {})
        key = tuple(sorted(facts.items()))
        if key not in cache:
            executor = st.session_state.setdefault("sl-executor", ThreadPoolExecutor(max_workers=1))
            cache[key] = executor.submit(self.provider.describe, dict(facts))
            if len(cache) > 40:
                cache.pop(next(iter(cache)))
        future = cache[key]
        if not future.done():
            raise RuntimeError("narrative pending")
        return future.result()


def _narrative_provider():
    settings = st.session_state.get("sl-gemini")
    return _CachedNarrative(GeminiProvider(settings["key"], settings["model"])) if settings else None


# ------------------------------------------------------------------ top bar
def ward_setup(config, snapshot: dict) -> None:
    beds_now = len(snapshot["beds"]) + len(snapshot.get("vacant_beds", []))
    label = f"{beds_now} เตียง · {model_label(snapshot['model_id'])}" + (" · โหมดเงียบ" if snapshot.get("silent") else "")
    with st.popover(label, icon=":material/tune:", width="stretch", disabled=not allowed("ward_setup")):
        st.markdown("**ตั้งค่าหอผู้ป่วยสาธิต**")
        options = [str(n) for n in config.bed_counts] + [CUSTOM]
        st.segmented_control("จำนวนเตียง", options, key="sl-beds-choice", on_change=_hold,
                             format_func=lambda o: o if o == CUSTOM else f"{o} เตียง")
        if st.session_state.get("sl-beds-choice") in (None, CUSTOM):
            st.number_input("จำนวนเตียง (1–20)", 1, MAX_BEDS, step=1, key="sl-beds-custom", on_change=_hold)
        models = list(config.model.get("models", {}))
        st.radio("โมเดล AI", models, key="sl-model", on_change=_hold, format_func=model_label,
                 captions=[model_caption(m) for m in models])
        st.checkbox("โหมดเงียบ (silent mode): AI คำนวณและบันทึกเบื้องหลัง ไม่แสดงคะแนนหรือการเตือนต่อผู้ใช้",
                    key="sl-silent", on_change=_hold,
                    help="สำหรับการศึกษาแบบ prospective: เทียบการเตือนที่บันทึกไว้กับการตัดสินใจของทีมภายหลัง")
        changed = (chosen_beds() != beds_now or st.session_state["sl-model"] != snapshot["model_id"]
                   or bool(st.session_state["sl-silent"]) != bool(snapshot.get("silent")))
        st.button(f"เริ่มหอผู้ป่วยใหม่ {chosen_beds()} เตียง", icon=":material/restart_alt:", type="primary",
                  on_click=_new_ward, width="stretch", key="sl-new-ward")
        st.caption(("การตั้งค่าใหม่มีผลเมื่อกดปุ่มด้านบนหรือ “เริ่มใหม่” · " if changed else "")
                   + "ทุกเตียงเริ่มจากชั่วโมงแรก ผู้ป่วยชุดเดิมทุกครั้ง ประวัติเดิมยังอยู่ในฐานข้อมูล")
        st.divider()
        st.number_input("วินาทีต่อ 1 ชั่วโมง ICU", 0.5, 60.0, step=0.5, key="sl-speed", on_change=_hold_and_reload)
        st.checkbox("เดินเวลาอัตโนมัติเมื่อกด “เริ่ม”", key="sl-auto", on_change=_hold_and_reload)


def more_menu(sim, snapshot: dict) -> None:
    with st.popover("เพิ่มเติม", icon=":material/more_horiz:", width="stretch"):
        tabs = st.tabs(["ผู้ใช้", "จัดการเตียง", "ระบบ", "Gemini"])
        with tabs[0]:
            user_panel()
        with tabs[1]:
            if not allowed("bed_manage"):
                st.caption(f"ไม่มีสิทธิ์: {ACTIONS['bed_manage']}")
            choices = {b["patient_id"]: b for b in snapshot["beds"]}
            with st.form(f"sl-discharge-{snapshot['session_id']}"):
                selected = st.selectbox("จำหน่ายผู้ป่วย", list(choices),
                                        format_func=lambda p: f"เตียง {choices[p]['bed']} · {p}")
                confirm = st.checkbox("ยืนยันจำหน่าย (ประวัติยังอยู่ในฐานข้อมูล)")
                if st.form_submit_button("จำหน่าย", disabled=not choices or not allowed("bed_manage"),
                                         on_click=_hold) and selected:
                    if confirm:
                        with closing(open_sim(_database())) as ward:
                            ward.discharge(selected, admission_id=choices[selected]["admission_id"],
                                           session_id=snapshot["session_id"], actor=_actor())
                        st.rerun(scope="fragment")
                    st.warning("กรุณาติ๊กยืนยันก่อน")
            vacant = [] if snapshot.get("live") else snapshot.get("vacant_beds", [])
            if vacant:
                with st.form(f"sl-admit-{snapshot['session_id']}"):
                    slot = st.selectbox("เตียงว่าง", vacant, format_func=lambda s: f"{s['ward']} · เตียง {s['bed']}")
                    site = st.selectbox("โรงพยาบาลต้นทาง", base_resources()[1].sites())
                    patient = st.text_input("รหัสผู้ป่วยในชุดข้อมูล", "p000010")
                    if st.form_submit_button("รับเข้าเตียง", on_click=_hold, disabled=not allowed("bed_manage")):
                        try:
                            with closing(open_sim(_database())) as ward:
                                ward.admit_to_bed(site, patient.strip(), slot["bed"], ward=slot["ward"],
                                                  session_id=snapshot["session_id"], actor=_actor())
                            st.rerun(scope="fragment")
                        except (ValueError, FileNotFoundError) as exc:
                            st.warning(f"รับเข้าไม่สำเร็จ: {exc}")
        with tabs[2]:
            predictor, threshold_probability, _ = predictor_bundle(snapshot["model_id"])
            st.caption(f"โมเดล {snapshot['model_id']} · fingerprint {predictor.fingerprint} · "
                       f"ปรับเทียบ {predictor.calibration_status} · เกณฑ์ (คะแนนดิบ) {predictor.threshold:.6f}"
                       + (f" ≈ {threshold_probability * 100:.1f}% ต่อชั่วโมง" if threshold_probability else ""))
            st.caption(f"ชุดข้อมูล {snapshot['dataset']} · ฐานข้อมูล {_database().name}")
            if st.button("ตรวจ audit hash-chain", on_click=_hold, disabled=not allowed("system")):
                with closing(open_sim(_database())) as checker:
                    result = db.verify_audit(checker.con)
                (st.success if result["ok"] else st.error)(
                    f"audit log {result['n']:,} รายการ: " + ("ต่อเนื่องครบถ้วน" if result["ok"] else "พบการแก้ไข"))
            st.button("ใช้ฐานข้อมูลใหม่ (แยกไฟล์)", on_click=_new_database, disabled=not allowed("system"))
        with tabs[3]:
            if not allowed("system"):
                st.caption(f"ไม่มีสิทธิ์: {ACTIONS['system']}")
                return
            st.caption("ไม่บังคับ · ส่งเฉพาะข้อความข้อเท็จจริงของเตียงที่เลือก ไม่ส่งรหัสผู้ป่วย · "
                       "key อยู่ใน session นี้เท่านั้น · อาจมีค่าใช้จ่าย")
            with st.form("sl-gemini-form"):
                key = st.text_input("Gemini API key", type="password")
                model = st.text_input("ชื่อโมเดล", DEFAULT_MODEL)
                if st.form_submit_button("เปิดใช้", on_click=_hold):
                    try:
                        GeminiProvider(key.strip(), model.strip())
                        st.session_state["sl-gemini"] = dict(key=key.strip(), model=model.strip())
                    except ValueError:
                        st.warning("กรุณาใส่ API key และชื่อโมเดลให้ถูกต้อง")
            if st.session_state.get("sl-gemini"):
                st.caption("เปิดใช้อยู่ · สรุปจะถูกทิ้งถ้ามีตัวเลขที่ไม่ตรงข้อมูลผู้ป่วย")
                if st.button("ปิดการใช้ Gemini", on_click=_hold):
                    st.session_state.pop("sl-gemini", None)


def user_panel() -> None:
    """Who is recording, and (demo mode) the presenter's name and role."""
    config = base_resources()[0]
    user = current_user()
    if config.auth_mode == "demo":
        st.warning("โหมดสาธิต: ไม่มีการยืนยันตัวตน · ใช้ auth.mode: local ในการใช้งานจริง")
        st.text_input("ชื่อผู้บันทึก (ลงใน audit log)", key="sl-actor", on_change=_hold)
        st.selectbox("บทบาท", ("demo",) + ROLES, key="sl-demo-role", on_change=_hold,
                     format_func=lambda r: "สาธิต (ทำได้ทุกอย่าง)" if r == "demo" else ROLE_TH[r])
    else:
        st.markdown(f"**{user.display_name}** · {ROLE_TH[user.role]} · `{user.username}`")
        st.button("ออกจากระบบ", on_click=_logout, icon=":material/logout:")
    st.caption("สิทธิ์ของบทบาทนี้: " + ", ".join(ACTIONS[a] for a in ACTIONS
                                                 if a != "view" and config.permissions.can(user.role, a)))


def top_bar(config, sim: ReplaySimulator, snapshot: dict, tiles, selected, switching: bool = False) -> None:
    state = snapshot["state"]
    status = state["status"]
    with st.container(key="topbar"):
        c = st.columns([2.6, 0.95, 0.85, 0.9, 1.0, 2.2, 1.05, 1.0, 2.9], vertical_alignment="center", gap="small")
        # First element of the pass: its styles apply before any patient element is redrawn.
        css = theme.bed_strip_css(tiles, selected) + (theme.SWITCH_CSS if switching else "")
        user = current_user()
        who = f"{user.display_name} ({ROLE_TH[user.role]})"
        c[0].html(html.brand(config.hospital_name, config.ward, f"{model_label(snapshot['model_id'])} · {who}", css))
        if snapshot.get("live"):
            live_controls(config, c, snapshot, tiles)
            return
        ready = status == "ready"
        control = allowed("ward_control")
        c[1].button("เริ่ม" if ready else "เดินต่อ", icon=":material/play_arrow:", key="sl-start",
                    on_click=_lifecycle, args=("start" if ready else "resume",),
                    disabled=status not in ("ready", "paused") or not control, width="stretch")
        c[2].button("หยุด", icon=":material/pause:", key="sl-pause", on_click=_lifecycle, args=("pause",),
                    disabled=status != "running" or not control, width="stretch")
        c[3].button("+1 ชม.", icon=":material/skip_next:", key="sl-step", on_click=_lifecycle, args=("advance",),
                    disabled=status == "completed" or not control, width="stretch")
        c[4].button("เริ่มใหม่", icon=":material/restart_alt:", key="sl-reset", on_click=_new_ward, width="stretch",
                    disabled=not allowed("ward_setup"))
        with c[5]:
            ward_setup(config, snapshot)
        with c[6]:
            more_menu(sim, snapshot)
        wall = st.session_state.get("sl-view") == "wall"
        c[7].button("จอผู้ป่วย" if wall else "จอรวม", icon=":material/person:" if wall else ":material/grid_view:",
                    key="sl-view-toggle", on_click=_toggle_view, width="stretch")
        c[8].html(html.clock(state, vm.ward_counts(tiles)))


def live_controls(config, c, snapshot: dict, tiles) -> None:
    """Top bar of a live ward: no clock controls, the time of the last update, the inbox state."""
    c[1].button("อัปเดตข้อมูล", icon=":material/sync:", key="sl-live-refresh", on_click=_hold, width="stretch")
    close = float(config.live.get("close_after_minutes", 60))
    c[2].html(f'<div class="sl-note">ข้อมูลสดจาก inbox {_LIVE.get("files", 0)} ไฟล์ · ประเมินชั่วโมงที่จบไปแล้ว '
              f'{close:g} นาที</div>')
    silent = " · โหมดเงียบ" if snapshot.get("silent") else ""
    c[5].html(f'<div class="sl-note">{html.E(model_label(snapshot["model_id"]))}{silent} · '
              f'รับผู้ป่วยจากข้อมูลโรงพยาบาลอัตโนมัติ</div>')
    with c[6]:
        more_menu(None, snapshot)
    wall = st.session_state.get("sl-view") == "wall"
    c[7].button("จอผู้ป่วย" if wall else "จอรวม", icon=":material/person:" if wall else ":material/grid_view:",
                key="sl-view-toggle", on_click=_toggle_view, width="stretch")
    state = dict(snapshot["state"], current_hour=time.strftime("%H:%M"))
    c[8].html(html.clock(state, vm.ward_counts(tiles)))


def bed_strip(tiles) -> None:
    with st.container(key="bedstrip"):
        for column, tile in zip(st.columns(len(tiles), gap="small"), tiles):
            column.button(html.bed_label(tile), key=f"bed-{tile.bed}", on_click=_select, args=(tile.patient_id,),
                          disabled=tile.vacant, width="stretch")


# ------------------------------------------------------------------ patient workspace
def bedside_inputs(screen: vm.PatientScreen) -> None:
    bed, bedside = screen.bed, screen.bedside
    key, args = f"{bed['patient_id']}-{bed['admission_id']}", (bed["patient_id"], bed["admission_id"])
    disabled = bed["current_icu_hour"] is None or not allowed("bedside")
    label = FLAG_LABEL_TH.get
    st.session_state[f"sl-prev-si-{key}"] = bedside.suspected_infection
    with st.container(key="bedside"):
        st.pills("อาการและสิ่งตรวจพบข้างเตียง (แตะเพื่อบันทึก)", SYMPTOM_FLAGS, selection_mode="multi", format_func=label,
                 default=[f for f in SYMPTOM_FLAGS if getattr(bedside, f) is True], key=f"sl-flags-{key}",
                 on_change=_save_bedside, args=args, disabled=disabled, width="stretch")
        st.pills("การประเมินของแพทย์", DOCTOR_FLAGS, selection_mode="multi", format_func=label,
                 default=[f for f in DOCTOR_FLAGS if getattr(bedside, f) is True], key=f"sl-doc-{key}",
                 on_change=_save_bedside, args=args, width="stretch",
                 disabled=bed["current_icu_hour"] is None or not allowed("suspect_infection"))
        st.pills("การรักษาที่ได้รับ", CLINICIAN_FLAGS, selection_mode="multi", format_func=label,
                 default=[f for f in CLINICIAN_FLAGS if getattr(bedside, f) is True], key=f"sl-clin-{key}",
                 on_change=_save_bedside, args=args, disabled=disabled, width="stretch")
        st.pills("ข้อควรระวังเรื่องสารน้ำ", RISK_FLAGS, selection_mode="multi", format_func=label,
                 default=[f for f in RISK_FLAGS if getattr(bedside, f) is True], key=f"sl-risk-{key}",
                 on_change=_save_bedside, args=args, disabled=disabled, width="stretch")
        left, right = st.columns([1.55, 1], vertical_alignment="center", gap="small")
        left.checkbox("ประเมินครบแล้ว: ข้อที่ไม่ได้เลือกคือ “ไม่มี”", key=f"sl-assessed-{key}", disabled=disabled,
                      value=all(getattr(bedside, f) is not None for f in ALL_FLAGS),
                      on_change=_save_bedside, args=args)
        summary = [f"GCS {bedside.gcs:.0f}" if bedside.gcs is not None else "", f"{bedside.weight_kg:g} kg" if bedside.weight_kg else ""]
        with right.popover(" · ".join(t for t in summary if t) or "ค่าข้างเตียง", icon=":material/edit_note:",
                           width="stretch", disabled=disabled):
            bedside_numbers(bedside, key, args)


def bedside_numbers(bedside: BedsideAssessment, key: str, args: tuple) -> None:
    """Numbers nurses chart: GCS E/V/M, weight, urine output, CRT, vasopressor, infection source."""
    def whole(value):
        return None if value is None else int(value)

    st.markdown("**GCS**" + ("" if bedside.gcs is None else f" รวม {bedside.gcs:.0f}"))
    e, v, m = st.columns(3, gap="small")
    e.number_input("E (1–4)", 1, 4, whole(bedside.gcs_eye), 1, key=f"sl-gcse-{key}", on_change=_save_bedside, args=args)
    v.number_input("V (1–5)", 1, 5, whole(bedside.gcs_verbal), 1, key=f"sl-gcsv-{key}", on_change=_save_bedside, args=args)
    m.number_input("M (1–6)", 1, 6, whole(bedside.gcs_motor), 1, key=f"sl-gcsm-{key}", on_change=_save_bedside, args=args)
    if bedside.gcs is not None and bedside.gcs_eye is None:
        st.session_state.setdefault(f"sl-gcs-{key}", bedside.gcs)
        st.caption(f"บันทึกไว้เป็นคะแนนรวม {bedside.gcs:.0f} (ยังไม่แยก E/V/M)")
    w, h = st.columns(2, gap="small")
    w.number_input("น้ำหนัก (kg)", 1.0, 400.0, bedside.weight_kg, 1.0, key=f"sl-weight-{key}",
                   on_change=_save_bedside, args=args)
    h.number_input("ส่วนสูง (cm)", 50.0, 250.0, bedside.height_cm, 1.0, key=f"sl-height-{key}",
                   on_change=_save_bedside, args=args)
    u, uh = st.columns(2, gap="small")
    u.number_input("ปัสสาวะ (mL)", 0.0, 20000.0, bedside.urine_ml, 10.0, key=f"sl-urine-{key}",
                   on_change=_save_bedside, args=args)
    uh.number_input("ในช่วง (ชม.)", 1.0, 24.0, bedside.urine_hours or 2.0, 1.0, key=f"sl-urineh-{key}",
                    on_change=_save_bedside, args=args)
    if bedside.urine_rate is not None:
        st.caption(f"= {bedside.urine_rate:.2f} mL/kg/ชม. (oliguria เมื่อ <0.5 นาน ≥2 ชม.)")
    elif bedside.urine_ml is not None:
        st.caption("กรอกน้ำหนักเพื่อคำนวณ mL/kg/ชม.")
    st.number_input("Capillary refill (วินาที)", 0.0, 30.0, bedside.crt_seconds, 0.5, key=f"sl-crt-{key}",
                    on_change=_save_bedside, args=args)
    d, dose = st.columns([1.3, 1], gap="small")
    drugs = list(VASOPRESSOR_TH)
    d.selectbox("Vasopressor", drugs, index=drugs.index(bedside.vasopressor_drug) if bedside.vasopressor_drug else None,
                format_func=VASOPRESSOR_TH.get, placeholder="ไม่ได้รับ", key=f"sl-vaso-{key}",
                on_change=_save_bedside, args=args)
    dose.number_input("µg/kg/นาที", 0.0, 50.0, bedside.vasopressor_dose, 0.01, format="%.2f", key=f"sl-vasodose-{key}",
                      on_change=_save_bedside, args=args)
    sources = list(INFECTION_SOURCE_TH)
    st.selectbox("แหล่งติดเชื้อที่สงสัย", sources,
                 index=sources.index(bedside.infection_source) if bedside.infection_source else None,
                 format_func=INFECTION_SOURCE_TH.get, placeholder="ยังไม่ระบุ", key=f"sl-source-{key}",
                 on_change=_save_bedside, args=args)


def acknowledge_menu(bed: dict, patient_id: str) -> None:
    """One popover acknowledges the bed's AI and SIRS alerts together, with a reason."""
    args = (patient_id, bed["admission_id"])
    with st.popover("รับทราบ", icon=":material/done:", width="stretch"):
        st.caption("รับทราบการเตือนทั้งหมดของเตียงนี้ (AI และ SIRS) พร้อมเหตุผล · บันทึกใน audit log")
        st.button(ACK_REASON_TH["assessed"], key=f"ack-a-{patient_id}", on_click=_acknowledge,
                  args=(*args, "assessed"), width="stretch", disabled=not allowed("ack_assessed"))
        st.button(ACK_REASON_TH["treating"] + " (เริ่มนับ time zero)", key=f"ack-t-{patient_id}",
                  on_click=_acknowledge, args=(*args, "treating"), width="stretch", type="primary",
                  disabled=not allowed("ack_treating"))
        hours = base_resources()[0].alert_policy.snooze_hours
        st.button(f"{ACK_REASON_TH['not_sepsis']} (ไม่เตือนซ้ำ {hours} ชม.)", key=f"ack-n-{patient_id}",
                  on_click=_acknowledge, args=(*args, "not_sepsis"), width="stretch",
                  disabled=not allowed("ack_not_sepsis"))


def care_menu(screen: vm.PatientScreen, patient_id: str, log: list | None = None) -> None:
    """Record what has been done, stamped with the patient's current ICU hour."""
    bed = screen.bed
    args = (patient_id, bed["admission_id"])
    care = screen.assessment.care if screen.assessment else None
    with st.popover("บันทึกการรักษา", icon=":material/medication:", width="stretch",
                    disabled=bed["current_icu_hour"] is None):
        st.caption(f"ลงเวลาเป็น ICU ชม.ที่ {bed['current_icu_hour']} · บันทึกต่อท้ายเท่านั้น และลง audit log")
        if care is None or care.time_zero is None:
            st.button("เริ่มนับ time zero (เริ่มสงสัย sepsis)", key=f"care-t0-{patient_id}", on_click=_record_care,
                      args=(*args, "time_zero"), width="stretch", type="primary", disabled=not allowed("time_zero"))
        record = not allowed("care_record")
        a, b = st.columns(2, gap="small")
        a.button("เก็บ H/C แล้ว", key=f"care-cx-{patient_id}", on_click=_record_care, args=(*args, "culture"),
                 width="stretch", disabled=record)
        b.button("ให้ยาปฏิชีวนะแล้ว", key=f"care-ab-{patient_id}", on_click=_record_care, args=(*args, "antibiotic"),
                 width="stretch", disabled=record)
        a.button("ส่ง lactate แล้ว", key=f"care-lac-{patient_id}", on_click=_record_care, args=(*args, "lactate"),
                 width="stretch", disabled=record)
        b.button("เริ่ม vasopressor", key=f"care-vp-{patient_id}", on_click=_record_care, args=(*args, "vasopressor"),
                 width="stretch", disabled=record)
        value_key = f"sl-fluid-{patient_id}"
        f, go = st.columns([1.4, 1], vertical_alignment="bottom", gap="small")
        f.number_input("สารน้ำที่ให้ (mL)", 0.0, 10000.0, None, 50.0, key=value_key)
        go.button("บันทึกสารน้ำ", key=f"care-fl-{patient_id}", on_click=_record_care,
                  args=(*args, "fluid", value_key), width="stretch", disabled=record)
        if log:
            st.dataframe(pd.DataFrame([{"ชม.": r["hour_idx"], "รายการ": CARE_KINDS[r["kind"]],
                                        "mL": "" if r["value"] is None else f"{r['value']:,.0f}", "ผู้บันทึก": r["actor"],
                                        "สถานะ": f"ยกเลิกแล้ว: {r['void_reason']} ({r['voided_by']})" if r["voided_by"] else "ใช้อยู่"}
                                       for r in log]), hide_index=True, width="stretch")
            active = {r["id"]: f"ชม.{r['hour_idx']} · {CARE_KINDS[r['kind']]}" + (f" {r['value']:,.0f} mL" if r["value"] else "")
                      for r in log if not r["voided_by"]}
            if active:
                key = f"{patient_id}-{bed['admission_id']}"
                st.caption("บันทึกผิด? ยกเลิกรายการได้โดยระบุเหตุผล (รายการเดิมยังเก็บไว้ใน audit log)")
                v, r_, go2 = st.columns([1.4, 1.4, 0.9], vertical_alignment="bottom", gap="small")
                v.selectbox("รายการ", list(active), format_func=active.get, key=f"sl-void-{key}")
                r_.text_input("เหตุผล", key=f"sl-void-reason-{key}")
                go2.button("ยกเลิกรายการ", key=f"care-void-{patient_id}", on_click=_void_care, args=args, width="stretch",
                           disabled=not allowed("care_void"))


def details_popover(sim: ReplaySimulator, screen: vm.PatientScreen, snapshot: dict) -> None:
    with st.popover("รายละเอียด", icon=":material/info:", width="stretch"):
        tabs = st.tabs(["เหตุผลของโมเดล", "ส่งตรวจทั้งหมด", "SOFA", "ประวัติแจ้งเตือน"])
        with tabs[0]:
            text = screen.explanation
            if text is None:
                st.caption(screen.explanation_error or "ยังไม่มีคำอธิบาย")
            else:
                st.caption(text.notice_th)
                for title, drivers in (("ดันความเสี่ยงขึ้น", text.raising[:8]), ("ดึงความเสี่ยงลง", text.lowering[:6]),
                                       ("โมเดลใช้ค่ากลางเพราะยังไม่ได้วัด", text.unmeasured[:6]),
                                       ("ค่าเก่าเกินช่วงใช้งาน (โมเดลยังนำมาคิด ไม่นับเป็นเหตุผล)", text.stale[:6]),
                                       ("บริบทการรับไว้ (ปรับแก้ไม่ได้ ไม่ใช่อาการของผู้ป่วย)", text.context[:4])):
                    if drivers:
                        st.markdown(f"**{title}**")
                        st.dataframe(pd.DataFrame([{"รายการ": d.phrase_th, "ระบบ": d.system.value,
                                                    "น้ำหนัก (log-odds)": round(d.contribution, 3)} for d in drivers]),
                                     hide_index=True, width="stretch")
        with tabs[1]:
            st.html(html.workup(screen, limit=30))
        with tabs[2]:
            if screen.assessment:
                st.dataframe(pd.DataFrame([{"ระบบ": o, "คะแนน": "?" if s.score is None else str(s.score),
                                            "ที่มา": s.basis, "หมายเหตุ": s.note}
                                           for o, s in screen.assessment.sofa.organs.items()]),
                             hide_index=True, width="stretch")
                st.caption("ผลรวมของระบบที่ทราบเป็นค่าต่ำสุดของ SOFA จริง · Sepsis-3 ให้ถือ baseline เป็น 0 "
                           "เมื่อไม่ทราบว่ามีอวัยวะทำงานผิดปกติมาก่อน (Singer 2016)")
        with tabs[3]:
            history = sim.alert_history(screen.bed["patient_id"], admission_id=screen.bed["admission_id"],
                                        snapshot=snapshot)
            if len(history):
                st.dataframe(history, hide_index=True, width="stretch")
            else:
                st.caption("ยังไม่มีการแจ้งเตือน")


def patient_columns(config, sim: ReplaySimulator, snapshot: dict, patient_id: str) -> None:
    _, threshold_probability, base_rate = predictor_bundle(snapshot["model_id"])
    view = sim.patient_view(patient_id, snapshot=snapshot)
    bed = view["bed"]
    explanation, explanation_error = None, ""
    if bed["current_icu_hour"] is not None and not bed.get("silent"):
        cache = st.session_state.setdefault("sl-explanations", {})
        key = (str(_database()), snapshot["model_id"], patient_id, bed["admission_id"], bed["current_icu_hour"])
        if key not in cache:
            try:
                cache[key] = explainability.translate(
                    sim.explain(patient_id, admission_id=bed["admission_id"], snapshot=snapshot))
            except (ExplanationError, ValueError) as exc:
                cache[key] = f"ไม่สามารถอธิบายโมเดลได้: {exc}"
            if len(cache) > 80:
                cache.pop(next(iter(cache)))
        if isinstance(cache[key], str):
            explanation_error = cache[key]
        else:
            explanation = cache[key]
    screen = vm.patient_screen(
        view, snapshot["state"]["status"], freshness=config.freshness, workup_windows=config.workup,
        thresholds=config.thresholds, explanation=explanation, explanation_error=explanation_error,
        threshold_probability=threshold_probability, base_rate=base_rate, narrative_provider=_narrative_provider())

    with st.container(key="workspace"):
        left, center, right = st.columns([26, 41, 33], gap="small")
        with left, st.container(key="col-left"):
            st.html(html.patient_header(screen) + html.freshness(screen.status))
            if screen.assessment is None:
                st.html('<div class="sl-off">กด “เริ่ม” หรือ “+1 ชม.” ที่แถบบนเพื่อรับข้อมูลชั่วโมงแรกของผู้ป่วย</div>')
            else:
                st.html(html.vitals(screen.vitals))
            bedside_inputs(screen)
        with center, st.container(key="col-center"):
            if screen.assessment is None:
                st.html('<div class="sl-off">ยังไม่มีข้อมูลที่เปิดเผยสำหรับเตียงนี้</div>')
            else:
                st.html(html.scores(screen))
                calibrated = screen.risk is not None and screen.risk.calibrated
                frames = vm.timeline_frames(bed, view["history"])
                if screen.silent:
                    frames["scores"] = frames["scores"].iloc[0:0]
                figure = charts.timeline_figure(
                    frames, bed, calibrated=calibrated, thresholds=config.thresholds,
                    threshold_value=threshold_probability * 100 if calibrated else bed["threshold"])
                with st.container(key="chartbox"):
                    st.plotly_chart(figure, width="stretch", height="stretch", key=f"timeline-{patient_id}",
                                    config={"displayModeBar": False, "responsive": True})
                st.html(html.pillars(screen))
        with right, st.container(key="col-right"):
            st.html(html.banner(screen) + html.next_action(screen))
            actions = st.columns(3, gap="small")
            sirs_alert = bed.get("sirs_alert")
            pending = ((not screen.silent and bed["alert_status"] == "active")
                       or bool(sirs_alert and sirs_alert["state"] == "active"))
            if pending:
                with actions[0]:
                    acknowledge_menu(bed, patient_id)
            with actions[1]:
                care_menu(screen, patient_id, sim.care_log(patient_id, admission_id=bed["admission_id"]))
            with actions[2]:
                details_popover(sim, screen, snapshot)
            why = "" if screen.silent else html.heading("ทำไมโมเดลจึงให้คะแนนนี้") + html.explanation(screen)
            st.html(html.heading("สรุปส่งเวร") + html.summary(screen)
                    + html.heading("Sepsis bundle (นับจาก time zero)") + html.bundle(screen)
                    + why
                    + html.heading("ส่งตรวจเพิ่มเติม") + html.workup(screen)
                    + html.heading("แนวทางการรักษาตาม SSC 2026") + html.treatment(screen.treatment, screen)
                    + html.disclaimer())


def wall_view(config, sim: ReplaySimulator, snapshot: dict) -> None:
    """Every bed as a large card, most severe first, for a wall screen."""
    _, threshold_probability, base_rate = predictor_bundle(snapshot["model_id"])
    cards = []
    for bed in snapshot["beds"]:
        view = sim.patient_view(bed["patient_id"], snapshot=snapshot)
        screen = vm.patient_screen(view, snapshot["state"]["status"], freshness=config.freshness,
                                   workup_windows=config.workup, thresholds=config.thresholds,
                                   threshold_probability=threshold_probability, base_rate=base_rate)
        cards.append(vm.wall_card(screen))
    with st.container(key="wallview"):
        st.html(html.wall(cards))


# ------------------------------------------------------------------ entry point
def render() -> None:
    st.set_page_config(page_title="SepsisLens · Smart ICU Monitor", layout="wide", initial_sidebar_state="collapsed")
    st.html(theme.CSS)
    try:
        config, _ = base_resources()
    except Exception as exc:
        st.error(f"เปิดระบบไม่สำเร็จ: {exc}")
        return
    init_state(config)
    if current_user() is None:
        login_screen(config)
        return
    database = _database()
    try:
        _, state = session_info(database)
    except Exception:
        state = None
    live = config.source == "live"
    running = bool(state) and state["status"] == "running"
    interval = float(st.session_state["sl-speed"])
    automatic = bool(st.session_state["sl-auto"])
    run = {"first": True}
    timer = (f"{float(config.live.get('refresh_seconds', 30))}s" if live
             else f"{interval}s" if running and automatic else None)

    @st.fragment(run_every=timer)
    def monitor() -> None:
        first, run["first"] = run["first"], False
        hold = st.session_state.pop("sl-hold", False)
        if st.session_state.pop("sl-full-rerun", False) or current_user() is None:
            st.rerun()                                  # full page: timer settings, logout, session expiry
        try:
            sim = open_sim(database)
        except Exception as exc:
            st.error(f"เปิดหอผู้ป่วยไม่สำเร็จ: {exc}")
            st.button("ใช้ฐานข้อมูลใหม่และเริ่มหอผู้ป่วยใหม่", on_click=_new_database, type="primary")
            return
        with closing(sim):
            if live:
                try:
                    report = sim.poll()
                    if report["no_bed"]:
                        st.session_state["sl-error"] = f"เตียงเต็ม: ยังรับผู้ป่วยจาก inbox ไม่ได้ {report['no_bed']}"
                except Exception as exc:
                    st.session_state["sl-error"] = f"อ่านข้อมูลสดไม่สำเร็จ: {exc}"
            # Only a timer run advances the clock: never the first run after a click or a page load.
            elif not first and not hold and automatic and sim.state["status"] == "running":
                now = time.monotonic()
                if now - st.session_state.get("sl-last-tick", 0.0) >= interval * 0.9:
                    st.session_state["sl-last-tick"] = now
                    try:
                        sim.step()
                    except Exception as exc:
                        if sim.state["status"] == "running":
                            sim.pause()
                        st.session_state["sl-error"] = f"หยุดรับข้อมูล: {exc}"
            snapshot = sim.snapshot()
            if not live and not first and (snapshot["state"]["status"] == "running") != running:
                st.rerun()                                  # switch the hourly timer on or off
            tiles = vm.ward_tiles(snapshot, predictor_bundle(snapshot["model_id"])[1])
            occupied = [t.patient_id for t in tiles if not t.vacant]
            if st.session_state.get("sl-selected") not in occupied:
                st.session_state["sl-selected"] = occupied[0] if occupied else None
            selected = st.session_state["sl-selected"]
            shown = next(((b["patient_id"], b["admission_id"], st.session_state.get("sl-view")) for b in snapshot["beds"]
                          if b["patient_id"] == selected), None)
            switching = shown != st.session_state.get("sl-shown")
            st.session_state["sl-shown"] = shown
            top_bar(config, sim, snapshot, tiles, selected, switching)
            error = st.session_state.pop("sl-error", None)
            if error:
                st.warning(error)
            bed_strip(tiles)
            if selected is None:
                st.info("ไม่มีผู้ป่วยในหอผู้ป่วย ใช้ “เพิ่มเติม → จัดการเตียง” เพื่อรับผู้ป่วยใหม่ หรือกด “เริ่มใหม่”")
            elif st.session_state.get("sl-view") == "wall":
                wall_view(config, sim, snapshot)
            else:
                patient_columns(config, sim, snapshot, selected)

    monitor()


if __name__ == "__main__":
    render()
