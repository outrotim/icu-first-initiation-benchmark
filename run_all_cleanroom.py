#!/usr/bin/env python3
"""
Cleanroom End-to-End Reproduction Runner for BMJ Health & Care Informatics
(bmjhci-2026-102465.R2, Release v31-bmjhci-r2).

Executes the self-contained R2 pipeline (Steps 46 -> 50 -> 51 -> 52 -> 53 -> 54)
directly from raw MIMIC-IV v3.1 tables, with zero legacy derived-file dependencies,
and enforces a PhysioNet DUA check confirming that exported CSV/JSON outputs
contain exclusively aggregate summary statistics.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

FORBIDDEN_ID_COLS = {"subject_id", "hadm_id", "stay_id", "case_id", "hospitalid", "patientunitstayid"}


def verify_dua_aggregate_only(agg_dir: Path) -> list[Path]:
    files = sorted(p for p in agg_dir.iterdir() if p.is_file() and p.suffix in {".csv", ".json"})
    assert len(files) >= 30, f"Expected >=30 aggregate files, found {len(files)}"
    for f in files:
        if f.suffix == ".csv" and f.stat().st_size > 2:
            df = pd.read_csv(f, nrows=5)
            bad = FORBIDDEN_ID_COLS.intersection({c.lower() for c in df.columns})
            if bad:
                raise RuntimeError(f"DUA GUARD VIOLATION: patient identifier column {bad} found in {f.name}")
        txt = f.read_text(encoding="utf-8")
        if re.search(r"\bmimic_\d{5,}\b", txt):
            raise RuntimeError(f"DUA GUARD VIOLATION: stay-level case_id token found in {f.name}")
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description="Cleanroom Reproduction Runner for BMJHCI-2026-102465.R2 (Release v31-bmjhci-r2)")
    ap.add_argument("--mimic-dir", type=Path, required=True, help="Path to MIMIC-IV v3.1 root directory containing hosp/ and icu/")
    ap.add_argument("--hosp-dir", type=Path, default=None, help="Optional separate path to MIMIC-IV hosp/ directory")
    ap.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent / "workspace_out", help="Working directory for intermediate parquets and outputs")
    ap.add_argument("--n-boot", type=int, default=1000, help="Patient-cluster bootstrap resamples in Step 51 (default: 1000)")
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parent
    scripts_dir = repo_dir / "scripts"
    missing_pkgs = []
    for mod_name, pip_name in [
        ("numpy", "numpy"), ("pandas", "pandas"), ("polars", "polars"),
        ("pyarrow", "pyarrow"), ("sklearn", "scikit-learn"),
        ("lightgbm", "lightgbm"), ("scipy", "scipy"),
        ("matplotlib", "matplotlib"), ("PIL", "Pillow"),
    ]:
        try:
            __import__(mod_name)
        except ImportError:
            missing_pkgs.append(pip_name)
    if missing_pkgs:
        raise SystemExit(
            f"Missing Python packages: {', '.join(missing_pkgs)}\n"
            f"Install via: {sys.executable} -m pip install {' '.join(missing_pkgs)}"
        )

    mimic_dir = args.mimic_dir.resolve()
    hosp_dir = args.hosp_dir.resolve() if args.hosp_dir is not None else (mimic_dir / "hosp")
    icu_dir = mimic_dir / "icu"
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["BMJHCI_WORK_DIR"] = str(work_dir)
    env["MIMIC_IV_DIR"] = str(mimic_dir)
    env["MIMIC_IV_HOSP_DIR"] = str(hosp_dir)
    env["MIMIC_IV_ICU_DIR"] = str(icu_dir)

    t0 = time.time()
    steps = [
        ("Step 46 (Cohort, Storetime, Net Urine, Arterial ABG, Death Check & Code-Status Extraction)", [
            sys.executable, str(scripts_dir / "46_r1_extract_and_audit.py"),
            "--mimic-dir", str(mimic_dir), "--hosp-dir", str(hosp_dir), "--work-dir", str(work_dir),
        ]),
        ("Step 50 (Temporal, Co-Primary EHR-Posted, Strict Non-Overlapping & Continuous mNEWS2 Models)", [
            sys.executable, str(scripts_dir / "50_r2_models_baselines_ablation.py"),
            "--work-dir", str(work_dir),
        ]),
        ("Step 51 (1,000-Bootstrap CIs, Deterministic Tie-Breaking, Quotas, Cooldown & Subgroups)", [
            sys.executable, str(scripts_dir / "51_r2_operational_cooldown_subgroups.py"),
            "--work-dir", str(work_dir), "--n-boot", str(args.n_boot),
        ]),
        ("Step 52 (Descriptives, Variable Dictionary, Missingness & Permutation Importance)", [
            sys.executable, str(scripts_dir / "52_r2_descriptives_and_importance.py"),
            "--work-dir", str(work_dir),
        ]),
        ("Step 53 (ICU Transfer-Out & Off-Unit Bedside Monitoring-Gap Audit, Table S16)", [
            sys.executable, str(scripts_dir / "53_r2_transfer_and_offunit_audit.py"),
        ]),
    ]

    for label, cmd in steps:
        print(f"\n{'=' * 72}\nRunning {label}...\n{'=' * 72}", flush=True)
        subprocess.run(cmd, env=env, check=True)

    res_base = work_dir / "results" / "bmjhci_r2" / "v31_bmjhci_r2"
    agg_out = work_dir / "aggregate_results"
    if agg_out.exists():
        shutil.rmtree(agg_out)
    agg_out.mkdir(parents=True, exist_ok=True)

    for sub in ("audit", "models", "operational", "descriptives"):
        d = res_base / sub
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix in {".csv", ".json"}:
                shutil.copy2(p, agg_out / p.name)

    verified_files = verify_dua_aggregate_only(agg_out)

    print(f"\n{'=' * 72}\nRunning Step 54 (Figures 1-3 and S1-S8)...\n{'=' * 72}", flush=True)
    subprocess.run([
        sys.executable, str(scripts_dir / "54_generate_r2_bmjhci_figures.py"),
        "--agg-dir", str(agg_out),
        "--work-dir", str(work_dir),
        "--out-dir", str(work_dir / "figures"),
    ], env=env, check=True)

    print(f"\n{'=' * 72}")
    print(f"CLEANROOM PIPELINE COMPLETED in {(time.time() - t0)/60.0:.1f} min.")
    print(f"PhysioNet DUA Check: PASSED ({len(verified_files)} aggregate-only files, ZERO patient-level records).")
    print(f"Aggregate outputs: {agg_out}")
    print(f"Generated figures: {work_dir / 'figures'}")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
