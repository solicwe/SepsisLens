# Clinical and UX evidence behind the rules

Research Prototype — Not for Clinical Use. Compiled 2026-11-10, re-verified 2026-11-12.

Verification levels used below:

- **Primary**: the number was read in the original paper or guideline (full text).
- **Secondary**: the original was paywalled or blocked to automated reading, so the number was
  checked against a peer-reviewed reproduction of its table and a clinical reference. Read the
  original before quoting it in a submission.
- **Project**: a choice made by this project, not a published criterion. Each one is configurable.

## 1. Screening and scoring criteria

| Rule in the code | Criterion as implemented | Source | Level |
| --- | --- | --- | --- |
| `domain/qsofa.py` | Respiratory rate ≥ 22/min; SBP ≤ 100 mmHg; altered mentation = any GCS < 15. 1 point each, positive at ≥ 2 | Singer M, et al. JAMA 2016;315:801–10, Box 4 and Results ("any Glasgow Coma Scale score less than 15"); Seymour CW, et al. JAMA 2016;315:762–74, Abstract | **Primary** (JAMA full text). Note: Seymour's derivation model used GCS ≤ 13; the Sepsis-3 consensus text defines altered mentation as GCS < 15, which the code follows |
| `domain/sofa.py` | Platelets < 150/100/50/20 ×10³/µL → 1–4; bilirubin 1.2–1.9 / 2.0–5.9 / 6.0–11.9 / ≥ 12 mg/dL → 1–4; creatinine 1.2–1.9 / 2.0–3.4 / 3.5–4.9 / ≥ 5.0 mg/dL → 1–4; MAP < 70 → 1, scores 2–4 need vasopressors; GCS 13–14 / 10–12 / 6–9 / < 6 → 1–4; PaO2/FiO2 < 400 / 300 → 1 / 2, < 200 / 100 **with respiratory support** → 3 / 4 | Singer 2016, Table 1 (Vincent 1996 table as used by Sepsis-3) | **Primary**. V3: the renal urine-output rows (< 500 / < 200 mL/day) are used when a full 24-hour volume is entered, and the cardiovascular dose rows (dopamine ≤ 5 / > 5 / > 15, dobutamine any, epinephrine or norepinephrine ≤ 0.1 / > 0.1 µg/kg/min) when the drug and dose are entered; otherwise the organ stays a lower bound |
| Sepsis-3 screen | Suspected infection (clinician tick) + known SOFA ≥ 2; baseline SOFA taken as 0 | Singer 2016, Box 3: "baseline SOFA score can be assumed to be zero in patients not known to have preexisting organ dysfunction" | **Primary** |
| Septic shock wording | Vasopressor to keep MAP ≥ 65 mmHg and lactate > 2 mmol/L despite adequate volume | Singer 2016, Box 3 | **Primary**. The monitor says "สงสัย septic shock" and never diagnoses it |
| `domain/sofa.py` SpO2/FiO2 | S/F < 512 / 357 / 214 / 89 used for P/F < 400 / 300 / 200 / 100 when PaO2 is missing; only when SpO2 ≤ 98 % | Pandharipande PP, et al. Crit Care Med 2009;37:1317–21, Table 2 and Methods ("SpO2 ≤ 98%") | **Primary** (PMC author manuscript PMC3776410) |
| Hypoperfusion | MAP < 65 or SBP < 90 mmHg, or lactate ≥ 4 mmol/L; lactate > 2 → "consider fluids" | SSC 2026 (Intensive Care Med 2026;52:863–936), Recommendation 10 rationale | **Primary** (PDF in `02_งานวิจัยและเอกสารอ้างอิง`) |
| `domain/sirs.py` | ≥ 2 of: temperature > 38 or < 36 °C; HR > 90/min; RR > 20/min or PaCO2 < 32 mmHg; WBC > 12 or < 4 ×10³/µL or > 10 % bands | Bone RC, et al. Chest 1992;101:1644–55 | **Secondary**. The original is paywalled; PubMed/Europe PMC abstracts do not list the numbers. Checked against Weiss M, et al. BMC Anesthesiol 2010;10:22 (> 38.0 °C, RR > 20, two of four criteria) and the MDCalc SIRS reference (all four criteria). One source writes the band criterion as ≥ 10 %; the code uses > 10 % as in V1. Re-checked 2026-11-12: the publicly hosted full texts of Bone 1992 and Levy 2003 refused automated access (HTTP 403); secondary sources again agree on temperature, heart rate and respiratory/PaCO2. Primary-text confirmation needs library access |
| Capillary refill | CRT > 3 s is abnormal | Hernández G, et al. ANDROMEDA-SHOCK, JAMA 2019;321:654–64; SSC 2026 Rec 52 (CRT as an adjunct) | **Secondary** (cut-off as reported by the trial; not re-read here) |
| Blood-pressure consistency | MAP outside [DBP, SBP] is impossible; a MAP < 65 whose same-hour estimate DBP + (SBP − DBP)/3 is ≥ 65 asks for confirmation | Physical definition of a mean; the one-third estimate is the standard bedside formula | **Project policy** (`map_consistency_check`), awaiting clinical sign-off |
| Fluid-overload caution | Heart failure, ESRD on dialysis, pulmonary oedema, or the worst P/F < 200 / S/F < 214 in 24 h removes the printed 30 mL/kg volume | SSC 2026 Rec 10 (conditional) and 49 (dynamic measures); SOFA respiratory band 3 (Vincent 1996; Pandharipande 2009) | Thresholds **primary**; the 24-hour look-back is **project policy** |
| aPTT > 60 s | Coagulation abnormality (also INR > 1.5, not used) | Levy MM, et al. 2001 International Sepsis Definitions Conference (Crit Care Med 2003;31:1250–6), Table 1 | **Secondary**: Weiss 2010 Table 1, column "2003 original publication" |
| Oliguria tick | Urine output < 0.5 mL/kg/h for at least 2 h | Levy 2003, Table 1 | **Secondary** (Weiss 2010). The bedside label now states the 2-hour duration |
| Lactate re-measurement | Re-measure when the first lactate is > 2 mmol/L | SSC Hour-1 bundle 2018 (Levy, Evans, Rhodes) | **Secondary** (bundle text quoted by reproductions; the publisher's PDF was behind a login). No interval is given there; SSC 2026 Rec 51 says "serial". The 4-hour repeat interval is a **project** default in `configs/alert_policy.yaml` |
| Borderline pressure ("ความดันปริ่ม") | SBP ≤ 100 or MAP < 70 without hypotension | Combines the qSOFA SBP cut-off and the SOFA MAP cut-off | **Project** composite of two primary cut-offs |
| Validity windows | Vitals 4 h, temperature/FiO2/GCS 8 h, routine labs 24 h, special labs 48 h | Sample-and-hold principle (Hug & Szolovits 2009; Hyland 2020) | **Project** (tiers chosen to cover ≥ p90 of measurement gaps in PhysioNet 2019) |
| Alert tiers | Normal / Watch / Warning / Critical rules in `domain/alert_policy.py` | — | **Project** policy, switchable in `configs/alert_policy.yaml`; not a validated diagnostic rule |
| Fluid volume when BMI > 30 | Show the actual-weight volume and the guideline remark: adjusted body weight = ideal + 0.4 × (actual − ideal), ideal by the Devine formula | SSC 2026 Rec 10 remark and Table 4 footnote | **Primary**. The code does not compute the adjusted weight: the footnote gives the Devine formula for males only and Table 4's values could not be reproduced exactly from it |

### Why three pillars and not "weighted SIRS"

The consulting intensivist described SIRS as having three parts (symptoms, examination, labs and
organ failure) with scores and weights. Classical SIRS is four unweighted criteria. The three-part
structure matches the 2001 International Sepsis Definitions Conference criteria (Levy 2003: general,
inflammatory, haemodynamic, organ-dysfunction and tissue-perfusion variables), and organ failure is
scored by SOFA in Sepsis-3. Levy 2003 asks for "some" of the variables without a count or weights.
The system therefore lists findings under three pillars, shows SIRS, qSOFA and partial SOFA as the
published scores they are, and adds no weighting of its own.

### SIRS versus NEWS/MEWS: what the 2026 guideline says

SSC 2026 Recommendation 4 (strong, moderate certainty): for acutely ill in-hospital patients use
NEWS, NEWS2, MEWS **or** SIRS over qSOFA as a single screening tool. The text adds that early-warning
scores "were designed to identify patients at risk of clinical deterioration from a variety of
causes" and that NEWS2 had the best sensitivity and specificity among the tools in a cohort of over
221,000 patients. So the intensivist's point that NEWS/MEWS are general deterioration scores is
supported, SIRS is a guideline-endorsed choice, and the guideline does not say SIRS is more specific
than NEWS2. The UI makes no such claim. The guideline also notes that AI for early sepsis screening
"is receiving increasing attention" and needs comparative studies; it makes no recommendation on it.

## 2. Treatment rules (Surviving Sepsis Campaign 2026)

Prescott HC, Antonelli M, et al. Intensive Care Med 2026;52:863–936, doi:10.1007/s00134-026-08361-1.
All items below were read in the PDF shipped with the project.

| Rec. | Statement used by `cdss/treatment_recommender.py` | Strength |
| --- | --- | --- |
| 7 | Blood cultures as soon as possible, ideally before antimicrobials | strong, low certainty |
| 8 | Measure blood lactate | conditional |
| 9 | Sepsis and septic shock are emergencies; begin treatment immediately | good practice |
| 10 | At least 30 mL/kg IV crystalloid in the first 3 h for hypoperfusion or shock; actual body weight, adjusted or ideal weight if BMI > 30 | conditional |
| 11 | Fluid bolus first, vasopressor if hypotension persists; concurrent in unstable shock | conditional |
| 12 | Start vasopressors peripherally rather than wait for central access | conditional |
| 13, 14 | Initial MAP target 65 mmHg; 60–65 mmHg for patients ≥ 65 years | strong; conditional |
| 15 | ICU admission within 6 h when needed | conditional |
| 16 | Possible, probable or definite septic shock: antimicrobials immediately, ideally within 1 h | strong |
| 17 | Probable or definite sepsis without shock: antimicrobials immediately, ideally within 1 h | strong |
| 18–20 | Possible sepsis without shock: rapid investigation, antimicrobials within 3 h if concern persists; defer if infection is unlikely | conditional / good practice |
| 24 | Source control ideally within 6 h | conditional |
| 43, 44 | Crystalloids first-line; balanced crystalloids over 0.9 % saline | strong; conditional |
| 49, 51, 52 | Dynamic measures, serial lactate and capillary refill time to guide resuscitation | conditional |
| 53 | Norepinephrine first-line | strong |

The brief asked for the "Hour-1 bundle". That bundle is the 2018 SSC update (Levy, Evans, Rhodes).
The 2026 guideline keeps the one-hour antimicrobial target for shock and probable sepsis, allows a
three-hour window for possible sepsis without shock, and words fluids as "in the first 3 h". The
panel follows 2026. The "remeasure lactate within 2–4 h if > 2 mmol/L" interval used by the workup
list is from the 2018 bundle and is **not independently verified** here. Table 4 of the guideline
(weight for obese patients) was not readable from the PDF text, so the code prints the remark and
does not compute an adjusted weight.

## 3. Thai context

- Ubon-sepsis (Hantrakun V, et al. PLoS One 2018; Sunpasitthiprasong Hospital, Ubon Ratchathani,
  2013–2017): 4,989 adults with community-acquired infection; 28-day mortality 16 % overall and 20 %
  among the 3,806 with organ dysfunction (modified SOFA ≥ 2), 3 % without. Figures are from the
  2024 correction notice found by web search; the original article was not opened.
- The same cohort's Sepsis Fast Track analysis (BMJ Open 2021) reported better survival in the
  fast-track group (adjusted HR 0.72, 95 % CI 0.58–0.88). Found by web search, not opened.
- The intensivist's account (late and missed diagnosis by inexperienced doctors in peripheral
  hospitals) is expert testimony from the consultation, not a measured result.

## 4. Reporting standard for the next study

DECIDE-AI (Vasey B, et al. Nat Med 2022;28:924–33; PDF in the reference folder) is the reporting
guideline for early-stage live clinical evaluation of AI decision support. The EC proposal is laid
out to meet it.

## 5. Monitor interface

- IEC 60601-1-8 visual alarm convention: high priority red, medium yellow, low cyan or yellow. A
  manufacturer manual found by web search lists red flashing at 1.4–2.8 Hz and yellow at 0.4–0.8 Hz;
  the standard itself was not consulted and the low-priority colour was not confirmed by the search.
  The monitor uses the colours only, with a glyph and wording per tier, and claims no compliance.
- Alarm fatigue is treated in the literature found as under-trust in the alarm system, with the
  advice to keep raw data visible beside automated judgements. Hence one alert per admission,
  every tier shown with its reasons, and vital-sign numerics always on screen.
- No published design specification for Philips IntelliVue, GE Carescape or Mindray BeneVision
  layouts was found. The parameter colours (heart rate green, SpO2 cyan, pressure red, respiration
  yellow) follow common monitor practice from the author's knowledge, **not independently verified**.

## Sources found by web search in this session

- https://pmc.ncbi.nlm.nih.gov/articles/PMC3776410 (SpO2/FiO2 imputation for SOFA)
- https://ccforum.biomedcentral.com/articles/10.1186/cc6720 (Pandharipande 2008 poster)
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10956878/ (Ubon-sepsis correction notice)
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3020229/ (use of the 2003 sepsis definitions)
- https://www.manualslib.com/manual/2874758/Edan-Im50.html?page=54 (alarm indicator colours and rates)
- https://pubs.vocera.com/vam/vam_2.2.4/help/vam_admin_help/topics/vam_configalarmlevel.html
- https://eudl.eu/pdf/10.4108/eai.13-7-2017.152886 (alarm fatigue as a design problem)
