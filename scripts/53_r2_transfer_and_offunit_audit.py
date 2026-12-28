#!/usr/bin/env python3
"""
Study 5 BMJHCI R2 (v31):
Audit of Transfers Out of ICU and Off-Unit Bedside Monitoring Gaps Before Recorded IMV,
with Per-Unit Operational Sensitivity Excluding Suspected Procedural / Return-to-OR Intubations.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score


BASE_DIR = Path(os.environ.get("BMJHCI_WORK_DIR", str(Path(__file__).resolve().parent.parent)))
MIMIC_ROOT = Path(os.environ.get("MIMIC_IV_DIR", str(BASE_DIR / "data" / "raw" / "mimic_iv")))
PROC_DIR = Path(os.environ.get(
    "BMJHCI_PROC_DIR",
    str(BASE_DIR / "data" / "processed" / "v30_bmjhci_r1"),
))
MIMIC_HOSP = Path(os.environ.get(
    "MIMIC_IV_HOSP_DIR",
    str(MIMIC_ROOT / "hosp"),
))
MIMIC_ICU = Path(os.environ.get(
    "MIMIC_IV_ICU_DIR",
    str(MIMIC_ROOT / "icu"),
))
RES_DIR = BASE_DIR / "results" / "bmjhci_r2" / "v31_bmjhci_r2"
MOD_DIR = RES_DIR / "models"
OUT_AUDIT = RES_DIR / "audit"

VITAL_ITEMIDS = [220045, 220277, 220210, 220050, 220052, 220179, 220181]
ICU_REGEX = "Intensive Care Unit|TSICU|Coronary Care Unit|Neuro Intermediate|Neuro Stepdown"


def map_icu_group(cu: str) -> str:
    s = str(cu)
    if "Surgical Intensive Care Unit (SICU)" in s and "Medical/Surgical" not in s:
        return "SICU"
    if "Trauma SICU" in s or "TSICU" in s:
        return "TSICU"
    if "Medical Intensive Care Unit (MICU)" in s:
        return "MICU"
    if "Medical/Surgical Intensive Care Unit" in s:
        return "MICU/SICU"
    if "Coronary Care Unit" in s:
        return "CCU"
    return "Neuro / Other ICU"


def main() -> None:
    t0 = time.time()
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)

    states = pd.read_parquet(PROC_DIR / "r1_landmark_states.parquet")
    prim = states[(states["is_unplanned_non_cvicu"] == 1) & (states["r1_eligible"] == 1)].copy()
    prim["icu_group"] = prim["first_careunit"].map(map_icu_group)
    prim["intime"] = pd.to_datetime(prim["intime"])
    prim["outtime"] = pd.to_datetime(prim["outtime"])

    all_pos = prim[prim["outcome_r1_6h"] == 1].copy()
    all_pos["ev_time"] = all_pos["intime"] + pd.to_timedelta(all_pos["harmonized_imv_start_hours"], unit="h")
    all_pos["lm_time"] = all_pos["intime"] + pd.to_timedelta(all_pos["landmark_hours"], unit="h")

    # 1. Load transfers for positive event hospitalisations
    transfers = pd.read_csv(
        MIMIC_HOSP / "transfers.csv.gz",
        usecols=["subject_id", "hadm_id", "transfer_id", "eventtype", "careunit", "intime", "outtime"],
    )
    transfers = transfers[transfers["hadm_id"].isin(set(all_pos["hadm_id"].dropna().unique()))].copy()
    transfers["intime"] = pd.to_datetime(transfers["intime"], errors="coerce")
    transfers["outtime"] = pd.to_datetime(transfers["outtime"], errors="coerce")
    transfers = transfers.sort_values(["hadm_id", "intime"])

    # 2. Fast Polars scan of chartevents vitals for all 1,834 positive event stays
    target_stays = [int(x) for x in all_pos["stay_id"].dropna().unique()]
    print(f"[1/3] Scanning chartevents vitals via Polars for {len(target_stays)} positive event stays...")
    q = (
        pl.scan_csv(
            str(MIMIC_ICU / "chartevents.csv.gz"),
            schema_overrides={"stay_id": pl.Int64, "charttime": pl.Utf8, "itemid": pl.Int64},
            ignore_errors=True,
        )
        .select(["stay_id", "charttime", "itemid"])
        .filter(pl.col("stay_id").is_in(target_stays) & pl.col("itemid").is_in(VITAL_ITEMIDS))
        .select(["stay_id", "charttime"])
        .unique()
    )
    vdf = q.collect(engine="streaming").to_pandas()
    vdf["charttime"] = pd.to_datetime(vdf["charttime"], errors="coerce")
    vdf = vdf.dropna().sort_values(["stay_id", "charttime"])
    vitals_by_stay = {sid: grp["charttime"].to_numpy() for sid, grp in vdf.groupby("stay_id", sort=False)}
    print(f"  Loaded {len(vdf):,} vital timestamps in {time.time()-t0:.1f}s")

    # 3. Classify every positive event
    tr_by_hadm = {hid: grp for hid, grp in transfers.groupby("hadm_id", sort=False)}
    event_flags = []
    for _, r in all_pos.iterrows():
        sid = int(r["stay_id"])
        hid = r["hadm_id"]
        tin, tev = r["intime"], r["ev_time"]
        sub_tr = tr_by_hadm.get(hid, pd.DataFrame(columns=["intime", "careunit"]))
        if len(sub_tr):
            after = sub_tr[(sub_tr["intime"] > tin + pd.Timedelta(minutes=1)) & (sub_tr["intime"] <= tev)]
            non_icu = after[~after["careunit"].fillna("").str.contains(ICU_REGEX, case=False)]
            diff_icu = after[(after["careunit"].fillna("") != str(r["first_careunit"])) & (~after.index.isin(non_icu.index))]
        else:
            non_icu = pd.DataFrame()
            diff_icu = pd.DataFrame()

        ts = pd.Series(vitals_by_stay.get(sid, np.array([], dtype="datetime64[ns]")))
        ts_in = ts[(ts >= tin) & (ts <= tev + pd.Timedelta(minutes=30))]
        ts_pre = ts_in[ts_in < tev - pd.Timedelta(minutes=15)]
        gap_before_ev_h = float((tev - ts_pre.iloc[-1]).total_seconds() / 3600.0) if len(ts_pre) else np.nan

        ts_win = ts_in[(ts_in >= max(tin, tev - pd.Timedelta(hours=6))) & (ts_in <= tev)]
        if len(ts_win) >= 2:
            max_gap_6h = float(ts_win.diff().dt.total_seconds().dropna().max() / 3600.0)
        else:
            max_gap_6h = 0.0
        if len(ts_win) >= 1:
            end_gap = float((tev - ts_win.iloc[-1]).total_seconds() / 3600.0)
            max_gap_6h = max(max_gap_6h, end_gap)
        else:
            max_gap_6h = np.nan

        has_224385 = int(r["outcome_intub_confirmed_6h"] == 1)
        adt_non_icu = int(len(non_icu) > 0)
        gap2h_no_intub = int(pd.notna(max_gap_6h) and max_gap_6h >= 2.0 and has_224385 == 0)
        gap3h_pre = int(pd.notna(gap_before_ev_h) and gap_before_ev_h >= 3.0)
        suspected_offunit = int((adt_non_icu == 1) or (gap2h_no_intub == 1))

        event_flags.append({
            "case_id": r["case_id"],
            "landmark_hours": float(r["landmark_hours"]),
            "anchor_year_group": r["anchor_year_group"],
            "is_test_2017_2022": int(r["anchor_year_group"] in {"2017 - 2019", "2020 - 2022"}),
            "icu_group": r["icu_group"],
            "adt_non_icu_transfer": adt_non_icu,
            "adt_diff_icu_transfer": int(len(diff_icu) > 0),
            "adt_non_icu_units": "|".join(non_icu["careunit"].fillna("NA").astype(str).tolist()) if len(non_icu) else "",
            "gap_before_ev_h": gap_before_ev_h,
            "max_gap_6h": max_gap_6h,
            "gap2h_pre_ev": int(pd.notna(gap_before_ev_h) and gap_before_ev_h >= 2.0),
            "gap3h_pre_ev": gap3h_pre,
            "gap2h_no_224385": gap2h_no_intub,
            "has_intub_224385": has_224385,
            "suspected_offunit_or_proc": suspected_offunit,
        })

    ef_df = pd.DataFrame(event_flags)

    # Aggregate summary table (test 2017-2022 & full cohort)
    summary_rows = []
    unit_order = ["SICU", "TSICU", "MICU", "MICU/SICU", "CCU", "Neuro / Other ICU"]
    for cohort_label, sub in [
        ("Temporal test (2017-2022)", ef_df[ef_df["is_test_2017_2022"] == 1]),
        ("Full primary cohort (2008-2022)", ef_df),
    ]:
        for unit in unit_order + ["Overall"]:
            u = sub if unit == "Overall" else sub[sub["icu_group"] == unit]
            n_ev = len(u)
            if n_ev == 0:
                continue
            summary_rows.append({
                "cohort": cohort_label,
                "icu_group": unit,
                "events": n_ev,
                "adt_non_icu_n": int(u["adt_non_icu_transfer"].sum()),
                "adt_non_icu_pct": round(100.0 * u["adt_non_icu_transfer"].mean(), 1),
                "gap2h_no_224385_n": int(u["gap2h_no_224385"].sum()),
                "gap2h_no_224385_pct": round(100.0 * u["gap2h_no_224385"].mean(), 1),
                "gap3h_pre_ev_n": int(u["gap3h_pre_ev"].sum()),
                "gap3h_pre_ev_pct": round(100.0 * u["gap3h_pre_ev"].mean(), 1),
                "suspected_offunit_n": int(u["suspected_offunit_or_proc"].sum()),
                "suspected_offunit_pct": round(100.0 * u["suspected_offunit_or_proc"].mean(), 1),
                "intub_224385_n": int(u["has_intub_224385"].sum()),
                "intub_224385_pct": round(100.0 * u["has_intub_224385"].mean(), 1),
            })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_AUDIT / "r2_transfer_and_offunit_audit.csv", index=False)
    print("\n=== Transfer & Off-Unit Gap Audit ===")
    print(sum_df.to_string(index=False))

    # 4. Operational sensitivity on 2017-2022 temporal test predictions excluding suspected off-unit events
    pred_path = MOD_DIR / "r1_primary_temporal_predictions.parquet"
    if pred_path.exists():
        preds = pd.read_parquet(pred_path)
        te_all = preds[preds["split"] == "test"].copy()
        te_all["icu_group"] = te_all["first_careunit"].map(map_icu_group)
        te_all = te_all.merge(
            ef_df[["case_id", "landmark_hours", "adt_non_icu_transfer", "suspected_offunit_or_proc"]],
            on=["case_id", "landmark_hours"],
            how="left",
        )
        te_all["suspected_offunit_or_proc"] = te_all["suspected_offunit_or_proc"].fillna(0).astype(int)
        te_all["outcome_in_unit_bedside"] = np.where(
            (te_all["outcome_r1_6h"] == 1) & (te_all["suspected_offunit_or_proc"] == 0), 1, 0
        )

        sens_rows = []
        for mname in ["LightGBM", "Logistic Regression"]:
            sub_m = te_all[te_all["model"] == mname].copy()
            k5 = int(np.ceil(len(sub_m) * 0.05))
            top_idx = sub_m.sort_values(["y_pred_lm_cal", "case_id", "landmark_hours"], ascending=[False, True, True], kind="mergesort").head(k5).index
            sub_m["alert5"] = 0
            sub_m.loc[top_idx, "alert5"] = 1

            for unit in unit_order + ["Overall"]:
                u = sub_m if unit == "Overall" else sub_m[sub_m["icu_group"] == unit]
                u_clean = u[u["suspected_offunit_or_proc"] == 0]
                ev_orig = int(u["outcome_r1_6h"].sum())
                ev_clean = int(u_clean["outcome_r1_6h"].sum())
                al_orig = int(u["alert5"].sum())
                al_clean = int(u_clean["alert5"].sum())
                det_orig = int(u.loc[u["alert5"] == 1, "outcome_r1_6h"].sum())
                det_clean = int(u_clean.loc[u_clean["alert5"] == 1, "outcome_r1_6h"].sum())
                sens_rows.append({
                    "model": mname,
                    "icu_group": unit,
                    "n_all": len(u),
                    "events_all": ev_orig,
                    "prev_all_pct": round(100.0 * ev_orig / max(len(u), 1), 2),
                    "auroc_all": round(float(roc_auc_score(u["outcome_r1_6h"], u["y_pred_lm_cal"])), 3),
                    "cap5_all_pct": round(100.0 * det_orig / max(ev_orig, 1), 1),
                    "ppv5_all_pct": round(100.0 * det_orig / max(al_orig, 1), 1),
                    "events_excl_offunit": ev_clean,
                    "prev_excl_offunit_pct": round(100.0 * ev_clean / max(len(u_clean), 1), 2),
                    "auroc_excl_offunit": round(float(roc_auc_score(u_clean["outcome_r1_6h"], u_clean["y_pred_lm_cal"])), 3),
                    "cap5_excl_offunit_pct": round(100.0 * det_clean / max(ev_clean, 1), 1),
                    "ppv5_excl_offunit_pct": round(100.0 * det_clean / max(al_clean, 1), 1),
                })

        sens_df = pd.DataFrame(sens_rows)
        sens_df.to_csv(OUT_AUDIT / "r2_offunit_exclusion_sensitivity.csv", index=False)
        print("\n=== Operational Sensitivity Excluding Suspected Off-Unit / Procedural Intubations ===")
        print(sens_df.to_string(index=False))

    print(f"Step 53 DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
