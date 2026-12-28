# Dynamic prediction of invasive mechanical ventilation in the first 24 hours of unplanned ICU stays: a MIMIC-IV temporal validation study

Self-contained reproducible analysis scripts and aggregate-only source tables for **BMJ Health & Care Informatics** Minor Revision R2 (`bmjhci-2026-102465.R2`, Release **`v31-bmjhci-r2`**).

## Headline Cohort & Validation Scope (Release `v31-bmjhci-r2`)
- **Primary dynamically eligible risk set (MIMIC-IV v3.1, 2008–2022):** **34,241** unique unplanned non-CVICU adult patients, **118,459** dynamically eligible landmark assessments across hours 6, 12, 18, and 24, and **1,834** first ICU-recorded invasive mechanical ventilation (IMV) events (1.55%).
- **Chronological temporal validation:** Train 2008–2013 (17,531 patients; 60,203 eligible; 934 events), Validation/Recalibration 2014–2016 (6,415 patients; 22,184 eligible; 384 events), Temporal Test 2017–2022 (**10,295** patients; **36,072** eligible / 54,385 scheduled assessments; **516** events, 1.43%).
- **Key R2 (`v31-bmjhci-r2`) updates over `v31-bmjhci-r1`:**
  1. **Data-quality refinements & retraining:** Excluded bladder irrigant inflow (`227488`) from net urine output; filtered blood gases (`PaO2`, `PaCO2`, `pH`) to arterial specimens via specimen-type item `50800`; excluded 159 assessments with hospital death recorded at or before the landmark and applied admission-year-adjusted age; enforced continuous Modified NEWS2 physiological cutpoints with deterministic tie-breaking; and retrained LightGBM and L2 logistic regression under the identical validation hyperparameter grid.
  2. **Co-primary all-predictor EHR-posted (`storetime < L`) evaluation:** Elevated the deployment-realistic specification restricting all 16 laboratory and bedside predictors strictly to EHR records already posted before each landmark (`AUROC 0.793`, 5% capture `34.1%`, PPV `9.8%`) alongside the primary model (`AUROC 0.806`, 5% capture `36.4%`, PPV `10.4%`) and L2 logistic regression (`AUROC 0.791`, 5% capture `35.7%`, PPV `10.2%`, `p = 0.682` vs LightGBM).
  3. **Strict non-overlapping admission-year validation (`Table S15F`):** 45,400 eligible test assessments / 636 events (`LightGBM AUROC 0.797`, 5% capture `35.8%` vs logistic regression `34.4%`, `p = 0.264`).
  4. **New ICU transfer and off-unit bedside monitoring-gap audit (`Table S16A–B`):** Audited all positive events against `transfers.csv.gz` and minute-level bedside vital signs (`chartevents`) + ICU bedside intubation coding (`224385`) to evaluate suspected off-unit/procedural intubations across ICU types.

## Cleanroom Reproduction
### 1. Full end-to-end reproduction from credentialed MIMIC-IV v3.1
```bash
pip install -r requirements.txt
python3 run_all_cleanroom.py --mimic-dir /path/to/mimic-iv-3.1
```

### 2. Aggregate-only figure reproduction (no MIMIC-IV data required)
Regenerates Main Figures 1–3 and aggregate-based Supplemental Figures S4–S6 and S8 directly from `aggregate_results/`:
```bash
python3 scripts/54_generate_r2_bmjhci_figures.py --agg-dir aggregate_results --out-dir figures
```

## Repository Structure
- `scripts/46_r1_extract_and_audit.py`: Cohort selection, postoperative OR-arrival audit, multi-source IMV harmonisation, in-ICU bounding (`onset <= outtime`), death-time landmark check, net urine output (excluding `227488`), arterial blood-gas specimen filtering (`50800`), admission-year-adjusted age, `storetime < landmark` extraction, and self-contained `chartevents` code-status extraction (`223758`, `228687`, `229784`).
- `scripts/50_r2_models_baselines_ablation.py`: Temporal validation (2008–2013 / 2014–2016 / 2017–2022), co-primary all-predictor EHR-posted (`storetime < L`) suite with per-landmark/per-era breakdown, strict non-overlapping admission-year sensitivity, continuous-cutpoint Modified NEWS2 / RR / SpO2 baselines, predictor/charting/static-vs-dynamic ablations, and 1 h / 2 h prediction-gap and 12 h / 24 h horizon sensitivities.
- `scripts/51_r2_operational_cooldown_subgroups.py`: 1,000 patient-cluster bootstrap 95% CIs with deterministic tie-breaking, paired contrasts, dual-denominator quota curves, closest-alert cooldown re-analysis, 2×2 eligibility design check, competing-risk and DNI/CMO sensitivities, subgroups, and decision-curve analysis.
- `scripts/52_r2_descriptives_and_importance.py`: Cohort characteristics (`Table S1`), complete MIMIC-IV variable dictionary (`Table S3A`), `charttime` vs `storetime < L` missingness audit (`Table S3B`), and grouped permutation importance.
- `scripts/53_r2_transfer_and_offunit_audit.py`: Audit of explicit ADT non-ICU transfers and off-unit bedside vital-sign monitoring gaps prior to recorded IMV across ICU types (`Table S16A–B`).
- `scripts/54_generate_r2_bmjhci_figures.py`: Publication-grade Figures 1–3 and Supplemental Figures S1–S8 driven directly from locked aggregate outputs.
- `run_all_cleanroom.py`: End-to-end cleanroom runner (`46 -> 50 -> 51 -> 52 -> 53 -> 54`) with automated PhysioNet DUA aggregate-only verification guard.
- `aggregate_results/`: Complete aggregate-only CSV and JSON outputs (34 files; zero patient-level records or identifiers).
- `r1_v30/` and `legacy_initial_submission/`: Archived mirrors retained so historical links from earlier submission rounds resolve cleanly.

## Data Availability & Licensing
MIMIC-IV v3.1 is accessible exclusively to credentialed researchers via PhysioNet under its data-use agreement (`doi:10.13026/kpb9-mt58`). **No patient-level records, raw MIMIC-IV files, or intermediate `.parquet` files are stored in this repository.** Code is licensed under the MIT License; aggregate tables and specifications are licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
