# Hazard log (draft, in the style of ISO 14971)

Research Prototype, not for clinical use. This is an engineering draft, started after the
red-team audit (`docs/RED_TEAM_AUDIT.md`, 12 November 2026) and updated with V3. It is not a
conformity file. A real risk-management file needs:

- a manufacturer quality system (ISO 13485);
- a clinical risk-acceptability policy agreed with clinicians;
- summative usability evidence (IEC 62366-1);
- an independent review.

Each row lists:

- **Cause** — how the hazard arises.
- **Control in the software** — what the code does about it.
- **Verified by** — the test or probe that checks the control. `scripts/traceability.py` checks
  that every test and file named in that column exists.
- **Residual / open** — what remains.

Severity is the panel's judgement of the worst credible harm. It is not a probability-weighted
score, because there are no field data.

| ID | Hazard (harm) | Cause | Severity | Control in the software | Verified by | Residual / open |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | One patient's alarm shown under another patient's name | Streamlit redraws element by element; the anti-flicker CSS kept the previous patient visible for 0.16–0.43 s | Critical | `theme.SWITCH_CSS` hides stale workspace elements in the render pass where the patient or admission changes | `scripts/bed_switch_probe.py` (0 mixed frames; 13 with the control disabled); `test_bed_switch_css_hides_only_stale_workspace_elements` | Depends on Streamlit's `data-stale` attribute: re-run the probe after every Streamlit upgrade |
| H2 | 30 mL/kg re-advised every hour MAP dips (fluid overload) | No record of fluid given (replay of one test record: 8 re-issues in 14 h) | Critical | Care events; fluid step is "give", "continue", "reached: no repeat", or "nothing recorded after the first 3 h: record, do not re-bolus" | `test_after_30_ml_per_kg_no_repeat_and_the_vasopressor_is_now`; `test_after_the_first_3_hours_with_nothing_recorded_no_fresh_bolus_is_printed`; `docs/red_team/probes/p001399_replay.py` (8 → 0 hours) | Fluid totals rely on staff entries or the feed |
| H3 | Weight-based bolus advised to a patient at risk of fluid overload | No heart-failure / ESRD / oedema input; S/F ignored; only the latest pair looked at | High | Risk ticks; worst P/F or S/F in the last 24 h in the SOFA ≥ 3 band removes the volume | `test_fluid_overload_risk_or_severe_hypoxaemia_removes_the_volume`; `test_severe_hypoxaemia_in_the_last_24_hours_still_counts_after_fio2_leaves_its_window`; `test_worst_oxygenation_pairs_each_hour_with_the_fio2_valid_then` | No echo or lung-ultrasound input; the 24 h look-back is a project choice |
| H4 | A pressure artefact starts the septic-shock pathway | MAP inconsistent with SBP/DBP | High | MAP outside [DBP, SBP] is not used; a discordant low MAP asks for confirmation and cannot make the tier CRITICAL on its own | `test_map_outside_dbp_sbp_is_not_used`; `test_discordant_map_asks_for_confirmation_instead_of_septic_shock` | Not checkable when DBP is missing or from another hour; the rule is project policy |
| H5 | Alarm fatigue | Alerts never cleared; tier flapped; two acknowledgements; one alert per admission | High | Expiry (kept as expired), re-alert after `rearm_hours`, snooze, CRITICAL hold, one acknowledgement per bed | `test_unacknowledged_alert_expires_after_hours_without_trigger_and_stops_holding_the_tier`; `test_a_new_alert_needs_the_trigger_off_for_rearm_hours_after_closing`; `test_not_sepsis_snoozes_new_ai_alerts`; `test_critical_hold_uses_only_hours_that_met_critical_themselves` | Hour values are project policy awaiting clinical sign-off; alarm burden in real use unmeasured |
| H6 | A misleading explanation is trusted | Admission context hidden although it led a third of alerts; stale labs shown as reasons | Medium | The headline says when context leads; drivers older than their validity window are listed separately | `test_translator_says_so_when_admission_context_is_the_largest_push`; `test_translator_keeps_stale_values_out_of_the_reasons` | SHAP explains the model, not the patient (stated on screen) |
| H7 | The model under-performs at a new hospital | Two US hospitals only; A↔B transfer costs 0.04–0.05 AUROC | High | External-validation pipeline with optional local recalibration; no-context model; silent mode | `test_external_validation_writes_a_report_with_local_recalibration`; `scripts/external_validation.py` | **Open:** needs labelled Thai data |
| H8 | Old data read as current | Sample-and-hold display | High | Validity windows; dimmed expired values; freshness badge | `test_freshness_waiting_current_gap_and_end_of_stream`; `test_expired_vital_is_shown_as_old_not_as_current`; `test_picture_never_reads_the_future` | Window lengths are a project mapping |
| H9 | Missing data read as normal | Scores treating missing as 0 | High | Three-valued SIRS / qSOFA / SOFA; NULL never 0; "ยังไม่ได้วัด" | `test_sirs_unknown_when_missing_data_could_change_the_answer`; `test_nan_is_stored_as_null_never_zero`; `test_translator_never_presents_an_imputed_value_as_a_finding` | — |
| H10 | Advice irrelevant to the setting is followed | "ICU admission within 6 h" shown in the ICU | Low | Step removed | `test_shock_pathway_has_the_full_resuscitation_sequence` | — |
| H11 | Staff believe the AI is off while it alerts, or the reverse | Silent-mode confusion | Medium | Silent ward says so; no AI number or alert shown; acknowledgement covers SIRS only | `test_simulator_acknowledges_a_bed_in_one_step_and_silent_mode_hides_ai`; `test_silent_ward_tiles_show_no_ai_number_and_only_sirs_pending` | Study governance (EC approval, protocol) |
| H12 | Actions cannot be attributed, or are taken by the wrong role | Free-text name, no login | Medium | Local accounts (PBKDF2, lockout, append-only auth log); role permission matrix; every action in the hash-chained audit log | `test_five_wrong_passwords_lock_the_account_for_five_minutes`; `test_shipped_permission_matrix_separates_nurse_doctor_and_admin`; `test_audit_log_is_append_only_and_tampering_is_detected`; `docs/red_team/probes/live_login_check.py` | The permission matrix is a project default awaiting clinical governance; SSO needs the hospital directory |
| H13 | Screen unreadable at the bedside distance | 11–14 px action text | Medium | 16 px action text at 1080p, next-action box, wall view (≥ 36 px; 20 beds fit one screen with the six most urgent large) | `test_wall_view_fits_twenty_beds_with_the_six_most_urgent_large`; `scripts/ui_audit.py` | Not yet tried on the real wall screen in the ward |
| H14 | Evidence lost when the database is upgraded | Schema change | High | v2 → v3 migration in one transaction, all alerts kept, logged in the audit chain | `test_schema_2_file_is_migrated_in_place_keeping_every_alert` | Back up the file before the first V3 open |
| H15 | A wrong time zero or care entry distorts the bundle | Mistaken tick or entry | Medium | Corrections void an entry with a reason (append-only); time zero can then be set again | `test_a_wrong_care_entry_is_voided_with_a_reason_and_time_zero_can_be_reset` | — |
| H16 | Treatment advice given on stale data | — | High | Advice withheld unless the data are current | `test_advice_is_withheld_when_the_stream_has_ended` | — |
| H17 | A feed value is mis-scaled or mis-mapped | Wrong unit or code from the hospital system | Critical | UCUM-aware unit table; an unknown unit rejects that value (counted, never defaulted); separate SpO₂/SaO₂ codes | `test_hl7_v2_results_administrations_and_cultures`; `test_fhir_round_trip_keeps_values_and_units` | **Hospital LIS must confirm** every LOINC/ATC code and unit in `configs/datasets/live_inbox.yaml` |
| H18 | An unfinished or future hour is scored | Live clock | High | Only hours ended at least `close_after_minutes` ago are scored; never back-filled or forward-dated | `test_live_ward_scores_only_completed_hours_and_catches_up` | Late results for a closed hour are not used |
| H19 | A stopped feed looks like a stable patient | Monitor or interface outage | High | Revealed hours follow the wall clock, so missing hours show "ไม่มีข้อมูลใหม่ N ชม." | `test_a_stopped_feed_shows_a_gap_not_current_data` | Interface monitoring is the hospital's |
| H20 | Care recorded twice from a re-sent message | Interface retries | Medium | Feed care events deduplicated by source id; pre-admission events marked | `test_feed_care_events_are_recorded_once_and_preadmission_ones_are_marked` | — |
| H21 | A discharged patient reappears from the feed | Old files in the inbox | Medium | Discharged ids are not re-admitted; manual admission refused in live mode | `test_discharged_patient_is_not_readmitted_and_manual_admission_is_refused` | — |
| H22 | An antibiotic is suggested without hospital guidance | Generated drug advice | High | Only the hospital's own antibiogram text is quoted; empty means "not configured" | `test_antibiogram_guidance_is_quoted_from_the_hospital_file_only` | **Content from the hospital's ID team / pharmacy** |
