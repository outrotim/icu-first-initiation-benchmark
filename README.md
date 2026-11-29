# Eligibility-Aware Dynamic Prediction of First ICU-Recorded Invasive Mechanical Ventilation Across First-24-Hour Landmarks Under Fixed Alert Quotas: A Retrospective MIMIC-IV Development and Temporal Validation Study

Self-contained reproducible analysis scripts and aggregate-only result tables for **BMJ Health & Care Informatics** Major Revision (`bmjhci-2026-102465`, Release `v31-bmjhci-r1`).

## Cleanroom One-Command Reproduction (Zero Legacy File Dependencies)
```bash
pip install -r requirements.txt
python3 run_all_cleanroom.py --mimic-dir /path/to/mimic-iv-3.1
```

To regenerate aggregate-based Main Figures 1–3 and Supplemental Figures S4–S6, S8 directly from `aggregate_results/` without MIMIC-IV:
```bash
python3 scripts/43_generate_r1_bmjhci_figures.py
```

## Repository Structure
- `scripts/46_r1_extract_and_audit.py`: Cohort selection, perioperative arrival audit (`693/825` [84.0%] CVICU 6 h events), multi-source IMV harmonisation, in-ICU bounding (`onset <= outtime`), bedside (`charttime` + `storetime < landmark`) and laboratory (`storetime < landmark`) 16-variable extraction, admission-year offset audit, and self-contained `chartevents` Code Status (`223758`, `228687`, `229784`) extraction.
- `scripts/47_r1_models_baselines_ablation.py`: Anchor-era (`2008–2013` / `2014–2016` / `2017–2022`), offset-adjusted admission-year, and random-split validation; all-predictor `storetime < landmark` sensitivities; clinical baselines (Modified NEWS2, respiratory rate, SpO2); charting-pattern and static-vs-dynamic ablations; and horizon-aware 1 h / 2 h prediction-gap and 12 h / 24 h sensitivities.
- `scripts/48_r1_operational_cooldown_subgroups.py`: 1,000 patient-cluster bootstrap 95% CIs, paired contrasts, dual-denominator quota curves, closest-alert cooldown re-analysis, 2x2 factorial eligibility, split in-ICU/ward competing-risk and DNI/CMO sensitivities, subgroups, and decision-curve analysis.
- `scripts/49_r1_descriptives_and_importance.py`: Cohort characteristics, variable dictionary, `charttime` vs `storetime < L` missingness audit, and grouped permutation importance.
- `scripts/43_generate_r1_bmjhci_figures.py`: Publication-grade Figures 1–3 and Supplemental Figures S1–S8.
- `aggregate_results/`: Complete aggregate-only CSV and JSON outputs (32 files; zero patient-level records or identifiers).
- `r1_v30/`: Synchronised mirror retained so links from earlier review rounds resolve cleanly.
- `legacy_initial_submission/`: Archived scripts and specifications from the August 2026 initial submission.

## Data Availability & Licensing
MIMIC-IV v3.1 is accessible exclusively to credentialed researchers via PhysioNet under its data-use agreement. Code is licensed under the MIT License; aggregate tables and specifications are licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
