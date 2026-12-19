"""Predictor port, artifact integrity, calibration, features, explanation translator, training helpers."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from sepsislens.adapters.datasets.base_adapter import PatientRef
from sepsislens.domain.variables import MODEL_FEATURES
from sepsislens.infrastructure import artifacts
from sepsislens.ml import calibration, explainability, features as feature_builder
from sepsislens.ml.predictor_interface import BaseSepsisPredictor, PredictorError
from sepsislens.ml.registry import PREDICTOR_KINDS, load_predictor, register
from sepsislens.ml.training import evaluate as ev
from sepsislens.ml.training.split import patient_level_split
from sepsislens.ml.xgb_predictor import FrozenXGBPredictor
from tests.conftest import make_frame, needs_physionet

V1_MODEL_SHA = "40115be046db4f66fa4ba9027744576ee6e127ac825d43a553a5b633d07313f5"
V1_IMPUTER_SHA = "21dbb00e38266e08c19192f9cd0259094396061af650817c6bdbf2869f4ef697"


# ---------------------------------------------------------------- artifact integrity
def test_frozen_artifacts_have_the_v1_hashes(project_root):
    manifest = artifacts.verify(project_root / "artifacts/xgb_frozen_v1")
    assert manifest.files["xgb_model.json"] == V1_MODEL_SHA
    assert manifest.files["sepsis_imputer.joblib"] == V1_IMPUTER_SHA
    assert manifest.threshold == 0.629168272018


def test_tampered_artifact_is_refused(project_root, tmp_path):
    copy = tmp_path / "model"
    shutil.copytree(project_root / "artifacts/xgb_frozen_v1", copy)
    FrozenXGBPredictor(copy)                                   # the untouched copy loads
    with (copy / "xgb_model.json").open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(artifacts.ArtifactIntegrityError, match="SHA-256 mismatch"):
        FrozenXGBPredictor(copy)


def test_missing_file_bad_manifest_and_unpinned_calibrator_are_refused(tmp_path):
    with pytest.raises(artifacts.ArtifactIntegrityError, match="No manifest"):
        artifacts.verify(tmp_path)
    (tmp_path / "a.bin").write_bytes(b"x")
    artifacts.write_manifest(tmp_path, model_id="m", kind="k", file_names=["a.bin"], threshold=0.5)
    assert artifacts.verify(tmp_path).model_id == "m"
    (tmp_path / "a.bin").unlink()
    with pytest.raises(artifacts.ArtifactIntegrityError, match="missing"):
        artifacts.verify(tmp_path)
    (tmp_path / "a.bin").write_bytes(b"x")
    data = json.loads((tmp_path / "manifest.json").read_text())
    data["calibrator"] = "cal.json"
    (tmp_path / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(artifacts.ArtifactIntegrityError, match="not pinned"):
        artifacts.verify(tmp_path)


# ---------------------------------------------------------------- frozen predictor
def test_predictor_contract(predictor):
    assert isinstance(predictor, BaseSepsisPredictor)
    assert predictor.model_id and len(predictor.fingerprint) == 16
    assert tuple(predictor.raw_feature_names) == tuple(MODEL_FEATURES)
    result = predictor.predict_patient(make_frame(5))
    assert list(result.columns) == ["ICULOS", "score", "alert", "p_calibrated"]
    assert result.ICULOS.tolist() == [1, 2, 3, 4, 5] and result.score.between(0, 1).all()


def test_prediction_is_causal(predictor):
    frame = make_frame(8, HR=[80, 82, 85, 90, 110, 125, 130, 135.0], Lactate=[np.nan] * 5 + [4.2, np.nan, np.nan])
    full = predictor.predict_patient(frame).score.to_numpy()
    for cut in (1, 3, 5, 8):
        prefix = predictor.predict_patient(frame.iloc[:cut]).score.to_numpy()
        assert np.array_equal(prefix, full[:cut])              # the future never changes the past


def test_predict_latest_equals_last_row_of_full_prediction(predictor):
    frame = make_frame(9, HR=np.linspace(70, 140, 9), Temp=[36.8] * 4 + [38.9] * 5)
    full = predictor.predict_patient(frame).iloc[-1]
    latest = predictor.predict_latest(frame)
    assert latest["score"] == full["score"] and latest["ICULOS"] == 9 and latest["alert"] == full["alert"]
    if predictor.calibrator is not None:
        assert latest["p_calibrated"] == pytest.approx(full["p_calibrated"], abs=1e-15)


def test_prediction_ignores_row_order_and_extra_columns(predictor):
    frame = make_frame(4, HR=[70, 90, 110, 130.0])
    shuffled = frame.iloc[::-1].assign(GCS=14.0)
    assert np.array_equal(predictor.predict_patient(frame).score, predictor.predict_patient(shuffled).score)


@pytest.mark.parametrize("mutate", [
    lambda f: f.iloc[0:0],
    lambda f: f.drop(columns=["WBC"]),
    lambda f: f.assign(ICULOS=[1, 1, 2]),
    lambda f: f.assign(ICULOS=[1, 2.5, 3]),
    lambda f: f.assign(HR=[80, np.inf, 80]),
    lambda f: f.assign(Patient_ID=["a", "b", "a"]),
])
def test_predictor_rejects_invalid_history(predictor, mutate):
    with pytest.raises((PredictorError, ValueError)):
        predictor.predict_patient(mutate(make_frame(3)))


@needs_physionet
def test_frozen_scores_reference_values(project_root, physionet):
    """Pins the exact V1 numbers: any change to preprocessing or the model file breaks this."""
    frozen = load_predictor({"active_model": "xgb_frozen_v1", "models": {
        "xgb_frozen_v1": {"kind": "xgb_raw40", "artifact_dir": "artifacts/xgb_frozen_v1"}}}, project_root)
    assert frozen.fingerprint == "0420184d24151033"
    scores = frozen.predict_patient(physionet.load_patient(PatientRef("p100050", "B"))).score
    assert scores.iloc[-1] == pytest.approx(0.122, abs=5e-4) and len(scores) == 46


def test_registry_errors_and_extension(project_root):
    with pytest.raises(PredictorError, match="not defined"):
        load_predictor({"active_model": "nope", "models": {}}, project_root)
    with pytest.raises(PredictorError, match="Unknown predictor kind"):
        load_predictor({"active_model": "m", "models": {"m": {"kind": "lstm", "artifact_dir": "x"}}}, project_root)
    with pytest.raises(PredictorError):
        register("bad", dict)
    register("xgb_raw40_alias", FrozenXGBPredictor)
    assert "xgb_raw40_alias" in PREDICTOR_KINDS
    PREDICTOR_KINDS.pop("xgb_raw40_alias")


# ---------------------------------------------------------------- calibration
def synthetic_scores(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    true_p = rng.beta(0.6, 12, n)
    labels = (rng.random(n) < true_p).astype(float)
    overconfident = np.clip(true_p ** 0.5, 1e-4, 1 - 1e-4)     # monotone but badly calibrated
    return overconfident, labels, true_p


@pytest.mark.parametrize("fit", [calibration.fit_platt, calibration.fit_isotonic])
def test_calibration_improves_brier_and_keeps_ranking(fit):
    scores, labels, _ = synthetic_scores()
    calibrator = fit(scores, labels, {"fitted_on": "validation"})
    probabilities = calibrator.transform(scores)
    assert calibration.brier_score(probabilities, labels) < calibration.brier_score(scores, labels)
    assert calibration.expected_calibration_error(probabilities, labels) < 0.02
    order = np.argsort(scores)
    assert (np.diff(probabilities[order]) >= -1e-12).all()      # monotone: ranking is preserved
    assert probabilities.min() >= 0 and probabilities.max() <= 1


@pytest.mark.parametrize("fit", [calibration.fit_platt, calibration.fit_isotonic])
def test_calibrator_round_trips_through_json(fit, tmp_path):
    scores, labels, _ = synthetic_scores(4000, seed=1)
    calibrator = fit(scores, labels, {"fitted_on": "validation", "n_rows": 4000})
    calibrator.save(tmp_path / "cal.json")
    loaded = calibration.Calibrator.load(tmp_path / "cal.json")
    assert np.allclose(loaded.transform(scores), calibrator.transform(scores))
    assert loaded.provenance["fitted_on"] == "validation" and loaded.status.endswith("_validation")


def test_calibration_rejects_bad_input_and_non_monotone_files(tmp_path):
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_platt([0.1, 0.2], [1, 1])
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_platt([0.1, 1.2], [0, 1])
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_isotonic([0.1, np.nan], [0, 1])
    (tmp_path / "c.json").write_text(json.dumps({"method": "platt", "params": {"slope": -1.0, "intercept": 0}}))
    with pytest.raises(calibration.CalibrationError, match="reverse"):
        calibration.Calibrator.load(tmp_path / "c.json")


# ---------------------------------------------------------------- engineered features
def two_patient_table():
    a = make_frame(10, HR=np.linspace(80, 130, 10), MAP=np.linspace(85, 58, 10), SBP=np.linspace(120, 84, 10),
                   Temp=[36.8] * 5 + [38.6] * 5, WBC=[np.nan, 9.0] + [np.nan] * 6 + [16.0, np.nan],
                   Creatinine=[1.0] + [np.nan] * 8 + [2.4], FiO2=[0.4] * 10, O2Sat=[95.0] * 10)
    b = make_frame(4, HR=[60, 61, 62, 63.0])
    return pd.concat([a.assign(pid="a"), b.assign(pid="b")], ignore_index=True)


def test_features_are_causal_and_identical_for_grouped_and_single_patient_paths():
    table = two_patient_table()
    grouped = feature_builder.build_features(table[list(MODEL_FEATURES)], table["pid"])
    assert list(grouped.columns) == feature_builder.feature_names()
    single_a = feature_builder.build_features(table.loc[table.pid == "a", list(MODEL_FEATURES)])
    pd.testing.assert_frame_equal(grouped[table.pid == "a"].reset_index(drop=True), single_a.reset_index(drop=True))
    for cut in (1, 4, 9):
        prefix = feature_builder.build_features(table.loc[table.pid == "a", list(MODEL_FEATURES)].iloc[:cut])
        pd.testing.assert_frame_equal(prefix, single_a.iloc[:cut])


def test_features_do_not_leak_across_patients():
    table = two_patient_table()
    grouped = feature_builder.build_features(table[list(MODEL_FEATURES)], table["pid"])
    first_b = grouped[table.pid == "b"].iloc[0]
    assert np.isnan(first_b["HR_delta1h"]) and np.isnan(first_b["WBC"]) and np.isnan(first_b["Creatinine"])


def test_feature_values_follow_the_clinical_definitions():
    feats = feature_builder.build_features(two_patient_table().query("pid == 'a'")[list(MODEL_FEATURES)])
    last = feats.iloc[-1]
    assert last["ShockIndex"] == pytest.approx(130 / 84) and last["PulsePressure"] == pytest.approx(84 - 66)
    assert last["SIRS_count"] == 3                    # temperature, heart rate, WBC 16 (held from hour 9)
    assert last["Hypotension"] == 1 and last["SOFA_renal"] == 2 and last["SOFA_cardiovascular"] == 1
    assert last["SF_ratio"] == pytest.approx(95 / 0.4) and last["SOFA_respiratory"] == 2
    assert last["Creatinine_change"] == pytest.approx(1.4)
    assert last["HR_delta3h"] == pytest.approx(130 - feats["HR"].iloc[-4])
    assert np.isnan(feats.iloc[0]["SOFA_liver"])      # bilirubin never measured: unknown, not zero
    assert "hours_since" not in " ".join(feats.columns)


# ---------------------------------------------------------------- explanation translator
def fake_explanation(attributions, ages):
    return dict(iculos=12, attributions=[dict(feature=f, value=v, contribution=c) for f, v, c in attributions],
                hours_since_measured=ages)


def test_translator_headline_uses_measured_physiology_with_real_values():
    text = explainability.translate(fake_explanation(
        [("HR", 112, 0.40), ("MAP", 66, 0.30), ("WBC", 15.2, 0.22), ("Temp", 36.9, -0.10), ("ICULOS", 12, 0.3)],
        {"HR": 0, "MAP": 0, "WBC": 5, "Temp": 0}))
    assert text.headline_th.startswith("คะแนนความเสี่ยงสูงขึ้นจาก ชีพจรเร็ว 112 /min")
    assert "MAPปริ่ม 66 mmHg" in text.headline_th and "WBCสูง 15.2" in text.headline_th
    assert "(วัดเมื่อ 5 ชม.ก่อน)" in text.raising[2].phrase_th
    assert [d.feature for d in text.lowering] == ["Temp"]
    assert [d.feature for d in text.context] == ["ICULOS"] and "ICU" not in text.headline_th
    assert not text.context_leads
    assert text.by_system["สัญญาณชีพ"] == pytest.approx(0.60)


def test_translator_says_so_when_admission_context_is_the_largest_push():
    """Red-team 2026-11-12: in 1 of 3 first alerts the top driver was context the screen never named."""
    text = explainability.translate(fake_explanation(
        [("HR", 112, 0.40), ("MAP", 66, 0.30), ("ICULOS", 12, 0.9)], {"HR": 0, "MAP": 0}))
    assert text.context_leads
    assert text.headline_th.startswith("ปัจจัยที่ดันคะแนนมากที่สุดคือบริบทการรับไว้")
    assert "ไม่ใช่อาการของผู้ป่วย" in text.headline_th and "ชีพจรเร็ว 112" in text.headline_th
    assert "12" not in text.headline_th.split("·")[0]          # the ICU hour value is not presented as a finding


def test_translator_keeps_stale_values_out_of_the_reasons():
    """A normal lactate measured 22 h ago (24 h window: still valid) is a reason; 30 h ago it is not."""
    fresh = explainability.translate(fake_explanation([("Lactate", 0.8, 0.30), ("HR", 112, 0.2)], {"Lactate": 22, "HR": 0}))
    assert [d.feature for d in fresh.raising][0] == "Lactate" and not fresh.stale
    old = explainability.translate(fake_explanation([("Lactate", 0.8, 0.30), ("HR", 112, 0.2)], {"Lactate": 30, "HR": 0}))
    assert [d.feature for d in old.stale] == ["Lactate"] and "Lactate" not in old.headline_th.split("·")[0]
    assert [d.feature for d in old.raising] == ["HR"] and "ค่าเก่าเกินช่วงใช้งาน 1 รายการ" in old.headline_th


def test_translator_never_presents_an_imputed_value_as_a_finding():
    text = explainability.translate(fake_explanation(
        [("Lactate", 1.59, 0.50), ("HR", 84, 0.05)], {"Lactate": None, "HR": 0}))
    assert [d.feature for d in text.unmeasured] == ["Lactate"]
    assert "ยังไม่ได้วัด Lactate" in text.unmeasured[0].phrase_th and "1.59" not in text.headline_th
    assert "Lactate" not in "".join(d.phrase_th for d in text.raising)
    assert "ยังไม่ได้วัด 1 รายการ" in text.headline_th


def test_translator_merges_duplicates_of_the_same_measurement():
    text = explainability.translate(fake_explanation(
        [("Temp_max6h", 38.6, 0.5), ("Temp", 38.6, 0.4), ("HR", 118, 0.3), ("Lactate", 1.6, 0.2),
         ("Lactate_change", float("nan"), 0.1)], {"Temp": 0, "HR": 0, "Lactate": None}))
    assert text.headline_th.count("38.6") == 1 and "ชีพจรเร็ว 118" in text.headline_th
    assert len(text.unmeasured) == 1 and text.unmeasured[0].contribution == pytest.approx(0.3)
    assert len(text.raising) == 3                      # the detail list still shows every driver


def test_translator_plain_wording_for_normal_values_and_context_only_scores():
    normal = explainability.translate(fake_explanation([("HR", 84, 0.3)], {"HR": 0}))
    assert normal.raising[0].phrase_th == "ชีพจร 84 /min"            # not called fast
    context_only = explainability.translate(fake_explanation([("ICULOS", 80, 1.2), ("Unit2", 1, 0.2)], {}))
    assert "บริบทการรับไว้" in context_only.headline_th and not context_only.raising


def test_translator_handles_engineered_features():
    text = explainability.translate(fake_explanation(
        [("HR_delta3h", 24, 0.3), ("ShockIndex", 1.12, 0.25), ("SIRS_count", 3, 0.2), ("Lactate_change", 1.4, 0.1)],
        {"HR": 0, "SBP": 0, "Temp": 1, "Resp": 0, "WBC": 6, "Lactate": 2}))
    phrases = [d.phrase_th for d in text.raising]
    assert phrases[0] == "ชีพจรเปลี่ยน +24 /min ใน 3 ชม."
    assert phrases[1] == "Shock index (HR/SBP) 1.12" and phrases[2].startswith("จำนวนข้อ SIRS ที่เข้าเกณฑ์ 3")
    assert "จากผลครั้งก่อน" in phrases[3]
    rolling = explainability.translate(fake_explanation(
        [("MAP_min6h", 61, 0.3), ("Temp_mean6h", 38.4, 0.2), ("HR_std6h", 9.5, 0.1)], {"MAP": 0, "Temp": 0, "HR": 0}))
    assert [d.phrase_th for d in rolling.raising] == [
        "ค่าต่ำสุดความดันเฉลี่ย (MAP) 6 ชม. 61.0 mmHg", "ค่าเฉลี่ยอุณหภูมิ 6 ชม. 38.4 °C", "ความแปรปรวนชีพจร 6 ชม. 9.5 /min"]


@needs_physionet
def test_real_treeshap_explanation_translates(predictor, physionet):
    history = physionet.load_patient(PatientRef("p000009", "A")).iloc[:40]
    explanation = predictor.explain_latest(history)
    total = sum(a["contribution"] for a in explanation["attributions"]) + explanation["base_value"]
    assert total == pytest.approx(explanation["model_margin"], abs=1e-4)
    text = explainability.translate(explanation)
    assert text.iculos == 40 and text.headline_th and text.notice_th
    measured_names = {d.feature for d in text.raising + text.lowering}
    assert not measured_names & {"ICULOS", "Unit1", "Unit2", "HospAdmTime", "Age", "Gender"}


# ---------------------------------------------------------------- split and threshold selection
def test_split_is_patient_level_stratified_and_deterministic():
    labels = pd.Series([1] * 100 + [0] * 900, index=[f"p{i:05d}" for i in range(1000)])
    first, second = patient_level_split(labels), patient_level_split(labels)
    assert first == second and first.sizes() == {"train": 600, "validation": 200, "test": 200}
    assert not set(first.train) & set(first.test) and not set(first.validation) & set(first.test)
    assert labels.loc[list(first.test)].sum() == 20 and labels.loc[list(first.validation)].sum() == 20
    assert patient_level_split(labels, seed=7) != first


def alert_rows():
    def patient(pid, scores, labels):
        return pd.DataFrame({"patient_id": pid, "ICULOS": range(1, len(scores) + 1), "score": scores,
                             "SepsisLabel": labels})
    return pd.concat([
        patient("pos_early", [0.1, 0.8, 0.9, 0.9], [0, 0, 1, 1]),      # alert before first label
        patient("pos_late", [0.1, 0.1, 0.2, 0.9], [0, 0, 1, 1]),       # crosses only after the label turns on
        patient("pos_missed", [0.1, 0.1, 0.1, 0.1], [0, 1, 1, 1]),
        patient("neg_false", [0.2, 0.7, 0.2, 0.2], [0, 0, 0, 0]),
        patient("neg_quiet", [0.1] * 10, [0] * 10),
    ], ignore_index=True)


def test_patient_summary_and_alert_metrics():
    rows = alert_rows()
    summary = ev.patient_summary(rows)
    assert summary.loc["pos_late", ["M", "E"]].tolist() == [0.9, 0.2]
    assert summary.loc["pos_early", "onset_hour"] == 3
    metrics = ev.alert_metrics(rows, 0.6)
    assert metrics["patient_sensitivity_any_time"] == pytest.approx(2 / 3)
    assert metrics["patient_early_detection_rate"] == pytest.approx(1 / 3)
    assert metrics["false_alert_patients"] == 1
    assert metrics["false_alerts_per_100_negative_patient_hours"] == pytest.approx(100 / 14)
    assert metrics["lead_time_hours_median"] == pytest.approx(((3 + 6 - 2) + (3 + 6 - 4)) / 2)


def test_threshold_selection_respects_the_budget_then_ties():
    summary = ev.patient_summary(alert_rows())
    tight = ev.select_threshold(summary, budget=0.0)               # no false alert allowed
    # pos_early scores 0.9 on its first positive-label hour, and ties go to the highest threshold.
    assert tight.false_alert_patients == 0 and tight.early_detected == 1 and tight.threshold == 0.9
    loose = ev.select_threshold(summary, budget=100.0)
    assert loose.early_detected == 3
    with pytest.raises(ValueError):
        ev.select_threshold(summary[summary.label == 0], budget=1.0)


# ---------------------------------------------------------------- threshold profiles (phase 3)
def test_v2_threshold_profiles_respect_the_budget_on_validation(project_root):
    import json
    manifest = json.loads((project_root / "artifacts/xgb_clinical_v2/manifest.json").read_text(encoding="utf-8"))
    profiles = manifest["extra"]["threshold_profiles"]
    budget, margin = manifest["extra"]["false_alarm_budget"], manifest["extra"]["strict_margin"]
    high, strict = profiles["high_sensitivity"], profiles["strict_budget"]
    assert high["threshold"] == manifest["threshold"] and strict["threshold"] > high["threshold"]
    assert high["validation"]["false_alerts_per_100_negative_patient_hours"] <= budget
    assert strict["validation"]["false_alerts_per_100_negative_patient_hours"] <= budget * (1 - margin)
    # recorded once on the held-out test split, never used for selection
    assert strict["test"]["false_alerts_per_100_negative_patient_hours"] <= budget
    assert strict["test"]["patient_sensitivity_any_time"] < high["test"]["patient_sensitivity_any_time"]


def test_registry_loads_profiles_as_separate_models(app_config):
    high = load_predictor(app_config.model, app_config.root, "xgb_clinical_v2")
    strict = load_predictor(app_config.model, app_config.root, "xgb_clinical_v2_strict")
    frozen = load_predictor(app_config.model, app_config.root, "xgb_frozen_v1")
    assert (high.model_id, strict.model_id) == ("xgb_clinical_v2", "xgb_clinical_v2_strict")
    assert high.fingerprint == strict.fingerprint and strict.threshold > high.threshold
    assert strict.profile_info["name"] == "strict_budget" and high.profile_info["name"] == "high_sensitivity"
    assert frozen.threshold == 0.629168272018 and frozen.profile_info["name"] == "frozen"
    frame = make_frame(6, HR=np.linspace(80, 130, 6))
    assert np.array_equal(high.predict_patient(frame).score, strict.predict_patient(frame).score)   # same model
    bad = {"active_model": "x", "models": {"x": {"kind": "xgb_engineered", "artifact_dir": "artifacts/xgb_clinical_v2",
                                                 "threshold_profile": "made_up"}}}
    with pytest.raises(PredictorError, match="not in the manifest"):
        load_predictor(bad, app_config.root)
