#!/usr/bin/env python3
"""
Study 5 BMJHCI R1 (Path B Complete Cleanroom Edition):
Unified Cohort Audit, Multi-Source Outcome Reconstruction, Self-Contained Code-Status (DNI/CMO)
Extraction, All-Predictor storetime < Landmark Extraction, In-ICU Bounding Audit, and
Admission-Year Offset Audit.

100% self-contained from raw MIMIC-IV v3.1 tables (zero legacy v25/v29 file dependencies).
Supports both .csv.gz and uncompressed .csv files via MIMIC_IV_DIR / MIMIC_IV_HOSP_DIR.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl


BASE_DIR = Path(os.environ.get("BMJHCI_WORK_DIR", str(Path(__file__).resolve().parent.parent)))
RAW_DIR = Path(os.environ.get("MIMIC_IV_DIR", str(BASE_DIR / "data" / "raw" / "mimic_iv")))
SSD_HOSP_DIR = Path(os.environ.get("MIMIC_IV_HOSP_DIR", str(RAW_DIR / "hosp")))
OUT_PROC_DIR = BASE_DIR / "data" / "processed" / "v30_bmjhci_r1"
OUT_RES_DIR = BASE_DIR / "results" / "bmjhci_r2" / "v31_bmjhci_r2" / "audit"

CVICU_NAME = "Cardiac Vascular Intensive Care Unit (CVICU)"
PLANNED_SURGICAL_ADMISSIONS = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION"}
SURGICAL_SERVICES = {
    "CSURG", "SURG", "NSURG", "TSURG", "VSURG",
    "ORTHO", "TRAUM", "GU", "GYN", "ENT", "PSURG", "OBS",
}

LANDMARKS = [6.0, 12.0, 18.0, 24.0]
HORIZONS = [6.0, 12.0, 24.0]
LOOKBACK = 6.0

ANCHOR_GROUP_BOUNDS: dict[str, tuple[int, int, float]] = {
    "2008 - 2010": (2008, 2010, 2009.0),
    "2011 - 2013": (2011, 2013, 2012.0),
    "2014 - 2016": (2014, 2016, 2015.0),
    "2017 - 2019": (2017, 2019, 2018.0),
    "2020 - 2022": (2020, 2022, 2021.0),
}

VALID_RANGES: dict[str, tuple[float, float]] = {
    "heart_rate": (20.0, 300.0),
    "map": (20.0, 200.0),
    "sbp": (40.0, 300.0),
    "spo2": (50.0, 100.0),
    "temperature": (30.0, 42.0),
    "resp_rate": (4.0, 70.0),
    "gcs_total": (3.0, 15.0),
    "lactate": (0.0, 30.0),
    "creatinine": (0.0, 30.0),
    "bilirubin": (0.0, 50.0),
    "platelets": (0.0, 1500.0),
    "wbc": (0.0, 500.0),
    "pao2": (20.0, 600.0),
    "paco2": (10.0, 150.0),
    "ph": (6.80, 7.80),
    "urine_output": (0.0, 10000.0),
}

CHART_VITAL_MAP: dict[int, str] = {
    220045: "heart_rate",
    220052: "map",
    220181: "map",
    225312: "map",
    220050: "sbp",
    220179: "sbp",
    225309: "sbp",
    220277: "spo2",
    223761: "temperature_f",
    223762: "temperature",
    220210: "resp_rate",
    220739: "gcs_eye",
    223900: "gcs_verbal",
    223901: "gcs_motor",
}

CHART_MARKER_IDS = {226732, 223848, 223849, 229314}
CODE_STATUS_BASE_IDS = {223758, 228687}

LAB_ITEM_MAP: dict[int, str] = {
    50813: "lactate",
    50912: "creatinine",
    50885: "bilirubin",
    51265: "platelets",
    51301: "wbc",
    50821: "pao2",
    50818: "paco2",
    50820: "ph",
}

URINE_ITEMIDS = {
    226559, 226560, 226561, 226584, 226563, 226564,
    226565, 226567, 226557, 227489,
}

INVASIVE_VENT_MODES_EXACT = {
    "CMV/ASSIST/AutoFlow", "CMV/ASSIST", "CMV/AutoFlow", "CMV",
    "PRVC/AC", "PCV+Assist", "PCV+", "PCV+/PSV", "VOL/AC", "PRES/AC",
    "APV (cmv)", "APV (simv)", "SIMV/PSV/AutoFlow", "SIMV/PSV",
    "SIMV/AutoFlow", "SIMV", "SIMV/PRES", "SIMV/VOL",
    "MMV/PSV/AutoFlow", "MMV/PSV", "MMV/AutoFlow", "MMV",
    "APRV", "APRV/Biphasic+ApnPress", "APRV/Biphasic+ApnVol",
    "ASV", "SYNCHRON MASTER", "SYNCHRON SLAVE", "DuoPaP", "INTELLiVENT",
}

O2_INVASIVE_VALUES = {"Endotracheal tube", "Tracheostomy tube"}
O2_NIV_VALUES = {"Bipap mask", "CPAP mask"}
O2_HFNC_VALUES = {"High flow nasal cannula", "High flow neb"}
O2_LOWFLOW_VALUES = {
    "Nasal cannula", "Non-rebreather", "Face tent", "Aerosol-cool",
    "Oxymizer", "Medium conc mask", "Venti mask", "Ultrasonic neb",
}


def resolve_mimic_file(module: str, stem: str, required: bool = True) -> Path | None:
    """Locate MIMIC-IV table supporting .csv.gz or .csv in RAW_DIR / SSD_HOSP_DIR."""
    roots = [RAW_DIR / module]
    if module == "hosp":
        roots.append(SSD_HOSP_DIR)
    roots.append(RAW_DIR)
    for r in roots:
        for ext in (".csv.gz", ".csv"):
            cand = r / f"{stem}{ext}"
            if cand.exists():
                return cand
    if required:
        raise FileNotFoundError(
            f"Cannot find MIMIC-IV table '{module}/{stem}.csv[.gz]' under {RAW_DIR} or {SSD_HOSP_DIR}"
        )
    return None


def discover_code_status_itemids() -> set[int]:
    """Discover Code Status / DNI / Comfort Measures itemids from d_items if available."""
    ids = set(CODE_STATUS_BASE_IDS)
    d_items_p = resolve_mimic_file("icu", "d_items", required=False)
    if d_items_p is not None:
        di = pd.read_csv(d_items_p, usecols=["itemid", "label"])
        lbl = di["label"].fillna("").astype(str).str.lower()
        m = lbl.str.contains("code status|do not intubate|comfort measures", regex=True)
        ids |= set(di.loc[m, "itemid"].astype(int).tolist())
    return ids


def build_cohort_and_flow() -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    print("[1/5] Loading cohort, transfers, services, and computing flow diagram counts...")
    patients = pd.read_csv(
        resolve_mimic_file("hosp", "patients"),
        usecols=["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"],
    )
    admissions = pd.read_csv(
        resolve_mimic_file("hosp", "admissions"),
        usecols=[
            "hadm_id", "admittime", "dischtime", "deathtime",
            "admission_type", "admission_location", "discharge_location",
            "hospital_expire_flag",
        ],
    )
    icustays = pd.read_csv(resolve_mimic_file("icu", "icustays"))
    icustays["intime"] = pd.to_datetime(icustays["intime"], format="mixed")
    icustays["outtime"] = pd.to_datetime(icustays["outtime"], format="mixed")
    icustays["icu_los_hours"] = (icustays["outtime"] - icustays["intime"]).dt.total_seconds() / 3600.0

    flow: dict[str, Any] = {
        "total_icustays_raw": int(len(icustays)),
        "total_unique_patients_raw": int(icustays["subject_id"].nunique()),
    }

    stays = icustays.merge(admissions, on="hadm_id", how="left", validate="many_to_one")
    stays = stays.merge(patients, on="subject_id", how="left", validate="many_to_one")

    n_non_adult_stays = int((stays["anchor_age"] < 18).sum())
    stays_adult = stays[stays["anchor_age"] >= 18].copy()
    flow["excluded_non_adult_stays"] = n_non_adult_stays
    flow["adult_icustays"] = int(len(stays_adult))
    flow["adult_unique_patients"] = int(stays_adult["subject_id"].nunique())

    stays_sorted = stays_adult.sort_values(["subject_id", "intime", "stay_id"]).copy()
    stays_sorted["stay_rank"] = stays_sorted.groupby("subject_id").cumcount() + 1
    first_stays = stays_sorted[stays_sorted["stay_rank"] == 1].copy()
    second_stays = stays_sorted[stays_sorted["stay_rank"] == 2][["subject_id", "hadm_id", "intime"]].rename(
        columns={"hadm_id": "next_hadm_id", "intime": "next_intime"}
    )
    contig_check = first_stays[["subject_id", "hadm_id", "outtime"]].merge(second_stays, on="subject_id", how="left")
    contig_gap_h = (contig_check["next_intime"] - contig_check["outtime"]).dt.total_seconds() / 3600.0
    flow["excluded_subsequent_icustays"] = int(len(stays_adult) - len(first_stays))
    flow["patients_with_same_hadm_subsequent_icu_stay"] = int(
        (contig_check["hadm_id"] == contig_check["next_hadm_id"]).sum()
    )
    flow["patients_with_contiguous_icu_transfer_le24h"] = int(
        ((contig_check["hadm_id"] == contig_check["next_hadm_id"]) & (contig_gap_h <= 24.0)).sum()
    )
    flow["first_adult_icustays"] = int(len(first_stays))

    missing_outtime_mask = first_stays["icu_los_hours"].isna()
    short_stay_mask = first_stays["icu_los_hours"].le(6.0).fillna(False)
    flow["excluded_missing_outtime"] = int(missing_outtime_mask.sum())
    flow["excluded_los_le_6h"] = int(short_stay_mask.sum())
    cohort = first_stays[first_stays["icu_los_hours"].gt(6.0)].copy().reset_index(drop=True)
    cohort["case_id"] = "mimic_" + cohort["stay_id"].astype(str)
    cohort["sex"] = cohort["gender"].eq("M").astype(int)
    cohort["deathtime"] = pd.to_datetime(cohort["deathtime"], format="mixed", errors="coerce")
    cohort["death_hours"] = (cohort["deathtime"] - cohort["intime"]).dt.total_seconds() / 3600.0
    cohort["admittime"] = pd.to_datetime(cohort["admittime"], format="mixed", errors="coerce")
    cohort["hours_hosp_to_icu"] = (cohort["intime"] - cohort["admittime"]).dt.total_seconds() / 3600.0

    # Admission calendar-year offset relative to MIMIC-IV anchor_year
    cohort["intime_year"] = cohort["intime"].dt.year.astype(int)
    cohort["anchor_year"] = cohort["anchor_year"].astype(int)
    cohort["year_offset"] = cohort["intime_year"] - cohort["anchor_year"]
    cohort["age"] = cohort["anchor_age"].astype(float) + cohort["year_offset"].astype(float)
    g_start = cohort["anchor_year_group"].map(lambda g: ANCHOR_GROUP_BOUNDS.get(str(g), (2008, 2010, 2009.0))[0])
    g_end = cohort["anchor_year_group"].map(lambda g: ANCHOR_GROUP_BOUNDS.get(str(g), (2008, 2010, 2009.0))[1])
    g_mid = cohort["anchor_year_group"].map(lambda g: ANCHOR_GROUP_BOUNDS.get(str(g), (2008, 2010, 2009.0))[2])
    cohort["approx_admit_year"] = g_mid + cohort["year_offset"]
    cohort["min_admit_year"] = g_start + cohort["year_offset"]
    cohort["max_admit_year"] = g_end + cohort["year_offset"]

    flow["eligible_los_gt_6h_patients"] = int(len(cohort))
    flow["patients_with_unit_change_during_stay"] = int(
        (cohort["first_careunit"] != cohort["last_careunit"]).sum()
    )

    transfers = pd.read_csv(
        resolve_mimic_file("hosp", "transfers"),
        usecols=["hadm_id", "eventtype", "careunit", "intime", "outtime"],
    )
    transfers = transfers[transfers["hadm_id"].isin(set(cohort["hadm_id"]))].copy()
    transfers["intime"] = pd.to_datetime(transfers["intime"], format="mixed", errors="coerce")
    transfers["outtime"] = pd.to_datetime(transfers["outtime"], format="mixed", errors="coerce")
    tr_m = cohort[["case_id", "hadm_id", "intime"]].merge(
        transfers, on="hadm_id", how="left", suffixes=("_icu", "_tr")
    )
    prev_tr = (
        tr_m[tr_m["intime_tr"] < tr_m["intime_icu"]]
        .sort_values(["case_id", "intime_tr"])
        .groupby("case_id", sort=False)
        .last()
        .reset_index()[["case_id", "careunit", "outtime"]]
        .rename(columns={"careunit": "prev_careunit", "outtime": "prev_outtime"})
    )
    cohort = cohort.merge(prev_tr, on="case_id", how="left", validate="one_to_one")
    cohort["prev_careunit"] = cohort["prev_careunit"].fillna("Direct/None")

    services = pd.read_csv(
        resolve_mimic_file("hosp", "services"),
        usecols=["hadm_id", "transfertime", "curr_service"],
    )
    services = services[services["hadm_id"].isin(set(cohort["hadm_id"]))].copy()
    services["transfertime"] = pd.to_datetime(services["transfertime"], format="mixed", errors="coerce")
    sv_m = cohort[["case_id", "hadm_id", "intime"]].merge(services, on="hadm_id", how="left")
    first_sv = (
        sv_m[sv_m["transfertime"] <= sv_m["intime"] + pd.Timedelta(hours=6)]
        .sort_values(["case_id", "transfertime"])
        .groupby("case_id", sort=False)
        .last()
        .reset_index()[["case_id", "curr_service"]]
    )
    cohort = cohort.merge(first_sv, on="case_id", how="left", validate="one_to_one")
    cohort["curr_service"] = cohort["curr_service"].fillna("UNKNOWN")

    cohort["is_cvicu"] = cohort["first_careunit"].eq(CVICU_NAME).astype(int)
    cohort["is_planned_surgical"] = cohort["admission_type"].isin(PLANNED_SURGICAL_ADMISSIONS).astype(int)
    cohort["is_surgical_service"] = cohort["curr_service"].isin(SURGICAL_SERVICES).astype(int)
    cohort["is_or_pacu_transfer"] = cohort["prev_careunit"].isin({"PACU", "Discharge Lounge"}).astype(int)
    cohort["is_unplanned_non_cvicu"] = (
        (cohort["is_cvicu"] == 0) & (cohort["is_planned_surgical"] == 0)
    ).astype(int)
    cohort["is_unplanned_non_surgical"] = (
        (cohort["is_cvicu"] == 0)
        & (cohort["is_planned_surgical"] == 0)
        & (cohort["is_surgical_service"] == 0)
    ).astype(int)

    flow["cvicu_patients"] = int(cohort["is_cvicu"].sum())
    flow["planned_surgical_patients"] = int(cohort["is_planned_surgical"].sum())
    flow["unplanned_non_cvicu_patients"] = int(cohort["is_unplanned_non_cvicu"].sum())
    flow["unplanned_non_surgical_patients"] = int(cohort["is_unplanned_non_surgical"].sum())
    print(f"  Cohort built: {len(cohort):,} patients (unplanned non-CVICU: {flow['unplanned_non_cvicu_patients']:,}) in {time.time()-t0:.1f}s")
    return cohort, flow


def extract_procedure_ventilation(cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    print("[2/5] Extracting procedureevents (IMV 225792, Intubation 224385, NIV 225794)...")
    pe = pd.read_csv(
        resolve_mimic_file("icu", "procedureevents"),
        usecols=["stay_id", "starttime", "endtime", "storetime", "itemid", "statusdescription"],
    )
    pe = pe[pe["itemid"].isin([225792, 224385, 225794])].copy()
    pe = pe.merge(cohort[["stay_id", "case_id", "intime"]], on="stay_id", how="inner")
    pe["starttime"] = pd.to_datetime(pe["starttime"], format="mixed", errors="coerce")
    pe["endtime"] = pd.to_datetime(pe["endtime"], format="mixed", errors="coerce")
    pe["storetime"] = pd.to_datetime(pe["storetime"], format="mixed", errors="coerce")
    pe["start_hours"] = (pe["starttime"] - pe["intime"]).dt.total_seconds() / 3600.0
    pe["end_hours"] = (pe["endtime"] - pe["intime"]).dt.total_seconds() / 3600.0
    pe["store_hours"] = (pe["storetime"] - pe["intime"]).dt.total_seconds() / 3600.0
    pe["avail_hours"] = np.where(pe["store_hours"].notna(), np.maximum(pe["start_hours"], pe["store_hours"]), pe["start_hours"])

    imv_raw = pe[
        (pe["itemid"] == 225792)
        & pe["statusdescription"].isin({"FinishedRunning", "Stopped", "Paused"})
        & np.isfinite(pe["start_hours"])
        & np.isfinite(pe["end_hours"])
        & (pe["end_hours"] > pe["start_hours"])
    ].sort_values(["stay_id", "start_hours", "end_hours"]).copy()

    merged = []
    for (stay_id, case_id), grp in imv_raw.groupby(["stay_id", "case_id"], sort=False):
        cur_s = cur_e = cur_store = cur_avail = None
        for row in grp.itertuples(index=False):
            if cur_s is None:
                cur_s, cur_e, cur_store, cur_avail = row.start_hours, row.end_hours, row.store_hours, row.avail_hours
            elif row.start_hours <= cur_e + 1.0:
                cur_e = max(cur_e, row.end_hours)
            else:
                merged.append((stay_id, case_id, cur_s, cur_e, cur_store, cur_avail))
                cur_s, cur_e, cur_store, cur_avail = row.start_hours, row.end_hours, row.store_hours, row.avail_hours
        if cur_s is not None:
            merged.append((stay_id, case_id, cur_s, cur_e, cur_store, cur_avail))
    imv_episodes = pd.DataFrame(
        merged, columns=["stay_id", "case_id", "start_hours", "end_hours", "first_store_hours", "first_avail_hours"]
    )

    pe_intub = pe[pe["itemid"] == 224385].copy()
    intub = (
        pe_intub.groupby("case_id", sort=False)
        .agg(
            intub_proc_hours=("start_hours", "min"),
            intub_proc_avail_hours=("avail_hours", "min"),
        )
        .reset_index()
    )

    niv_proc = pe[
        (pe["itemid"] == 225794)
        & pe["statusdescription"].isin({"FinishedRunning", "Stopped", "Paused"})
        & np.isfinite(pe["start_hours"])
        & np.isfinite(pe["end_hours"])
    ][["case_id", "start_hours", "end_hours", "store_hours"]].copy()

    print(f"  IMV episodes: {len(imv_episodes):,}, intubation stays: {len(intub):,}, NIV rows: {len(niv_proc):,} ({time.time()-t0:.1f}s)")
    return imv_episodes, intub, niv_proc


def extract_chartevents_single_pass(cohort: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    code_status_ids = discover_code_status_itemids()
    all_chart_ids = set(CHART_VITAL_MAP.keys()) | CHART_MARKER_IDS | code_status_ids
    print(f"[3/5] Single-pass Polars scan of chartevents (vitals, RR, GCS, O2, IMV markers, Code Status {sorted(code_status_ids)})...")

    coh_pl = pl.from_pandas(cohort[["stay_id", "case_id", "intime"]]).with_columns(
        pl.col("stay_id").cast(pl.Int64),
        pl.col("intime").cast(pl.Datetime("us")),
    )

    ce_path = resolve_mimic_file("icu", "chartevents")
    q = (
        pl.scan_csv(
            str(ce_path),
            schema_overrides={
                "stay_id": pl.Int64,
                "itemid": pl.Int64,
                "charttime": pl.Utf8,
                "storetime": pl.Utf8,
                "value": pl.Utf8,
                "valuenum": pl.Float64,
            },
            ignore_errors=True,
        )
        .select(["stay_id", "itemid", "charttime", "storetime", "value", "valuenum"])
        .filter(pl.col("itemid").is_in(list(all_chart_ids)))
        .join(coh_pl.lazy(), on="stay_id", how="inner")
        .with_columns(
            pl.col("charttime").str.to_datetime(strict=False).alias("chart_dt"),
            pl.col("storetime").str.to_datetime(strict=False).alias("store_dt"),
        )
        .with_columns(
            ((pl.col("chart_dt") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("time_hours"),
            ((pl.col("store_dt") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("store_hours"),
        )
        .filter((pl.col("time_hours") >= -6.0) & (pl.col("time_hours") <= 48.0))
        .select(["case_id", "stay_id", "itemid", "time_hours", "store_hours", "value", "valuenum"])
    )
    ce = q.collect(engine="streaming")
    print(f"  Collected {ce.height:,} relevant chartevents rows in {time.time()-t0:.1f}s")

    # 3A. Bedside first core vital timestamp (both charttime and storetime-gated availability)
    vital_ids_core = [220045, 220052, 220181, 225312, 220050, 220179, 225309, 220277, 220210]
    first_vital = (
        ce.filter(
            pl.col("itemid").is_in(vital_ids_core)
            & pl.col("valuenum").is_not_null()
            & (pl.col("time_hours") >= 0.0)
        )
        .with_columns(
            pl.when(pl.col("store_hours").is_not_null())
            .then(pl.max_horizontal("time_hours", "store_hours"))
            .otherwise(None)
            .alias("vital_avail_hours")
        )
        .group_by("case_id")
        .agg(
            pl.col("time_hours").min().alias("first_vital_exact_hours"),
            pl.col("store_hours").min().alias("first_vital_store_hours"),
            pl.col("vital_avail_hours").min().alias("first_vital_avail_hours"),
        )
        .to_pandas()
    )

    # 3B. Independent chartevents IMV markers (both charttime and storetime-gated availability)
    ce_val_clean = ce.filter(pl.col("time_hours") >= -2.0).with_columns(
        pl.col("value").str.strip_chars().alias("val_clean"),
        pl.when(pl.col("store_hours").is_not_null())
        .then(pl.max_horizontal("time_hours", "store_hours"))
        .otherwise(pl.col("time_hours"))
        .alias("imv_avail_hours"),
    )
    imv_o2 = ce_val_clean.filter(
        (pl.col("itemid") == 226732) & pl.col("val_clean").is_in(list(O2_INVASIVE_VALUES))
    ).with_columns(pl.lit("o2_ett_trach").alias("marker_source"))

    imv_gcs_ett = ce_val_clean.filter(
        (pl.col("itemid") == 223900) & pl.col("val_clean").str.contains("ETT")
    ).with_columns(pl.lit("gcs_verbal_ett").alias("marker_source"))

    imv_mode = ce_val_clean.filter(
        pl.col("itemid").is_in([223849, 229314]) & pl.col("val_clean").is_in(list(INVASIVE_VENT_MODES_EXACT))
    ).with_columns(pl.lit("invasive_vent_mode").alias("marker_source"))

    imv_markers = pl.concat([imv_o2, imv_gcs_ett, imv_mode])
    first_chart_imv = (
        imv_markers.group_by("case_id")
        .agg(
            pl.col("time_hours").min().alias("chart_imv_start_hours"),
            pl.col("imv_avail_hours").min().alias("chart_imv_avail_hours"),
            pl.col("time_hours").filter(pl.col("marker_source") == "o2_ett_trach").min().alias("o2_ett_start_hours"),
            pl.col("time_hours").filter(pl.col("marker_source") == "gcs_verbal_ett").min().alias("gcs_ett_start_hours"),
            pl.col("time_hours").filter(pl.col("marker_source") == "invasive_vent_mode").min().alias("vent_mode_start_hours"),
        )
        .to_pandas()
    )

    # 3C. Self-contained Code Status / DNI / Comfort-Measures extraction across landmarks [6, 12, 18, 24]
    cs_raw = (
        ce.filter(pl.col("itemid").is_in(list(code_status_ids)) & pl.col("value").is_not_null())
        .with_columns(pl.col("value").str.strip_chars().str.to_lowercase().alias("val_low"))
        .filter(pl.col("val_low") != "")
        .with_columns(
            (
                pl.col("val_low").str.contains("dni|do not intubate|comfort|cmo")
            ).cast(pl.Int8).alias("is_dni_cmo"),
            (
                pl.col("val_low").str.contains("dni|do not intubate|comfort|cmo|dnr|do not resuscitate|cpr not indicate")
                & ~pl.col("val_low").str.contains("^full code$")
            ).cast(pl.Int8).alias("is_any_limitation"),
        )
        .select(["case_id", "time_hours", "store_hours", "val_low", "is_dni_cmo", "is_any_limitation"])
        .to_pandas()
    )

    # 3D. Non-invasive O2 support in [0, 24h) — BOTH charttime and storetime < landmark_target
    o2_base = (
        ce_val_clean.filter(
            (pl.col("itemid") == 226732)
            & (pl.col("time_hours") >= 0.0)
            & (pl.col("time_hours") < 24.0)
        )
        .with_columns(
            pl.col("time_hours").floor().cast(pl.Int32).alias("hour_bin"),
            (((pl.col("time_hours") / 6.0).floor() + 1.0) * 6.0).alias("lm_target"),
            (pl.col("store_hours") - pl.col("time_hours")).alias("delay_h"),
            pl.when(pl.col("val_clean").is_in(list(O2_NIV_VALUES))).then(3)
            .when(pl.col("val_clean").is_in(list(O2_HFNC_VALUES))).then(2)
            .when(pl.col("val_clean").is_in(list(O2_LOWFLOW_VALUES))).then(1)
            .when(pl.col("val_clean") == "None").then(0)
            .otherwise(None)
            .alias("o2_support_level"),
        )
        .filter(pl.col("o2_support_level").is_not_null())
    )

    def _agg_o2(df_pl: pl.DataFrame) -> pd.DataFrame:
        return (
            df_pl.group_by(["case_id", "hour_bin"])
            .agg(
                pl.col("o2_support_level").max().alias("o2_support_level"),
                (pl.col("o2_support_level") == 3).any().cast(pl.Int8).alias("has_niv_chart"),
                (pl.col("o2_support_level") == 2).any().cast(pl.Int8).alias("has_hfnc_chart"),
                (pl.col("o2_support_level") >= 1).any().cast(pl.Int8).alias("has_any_o2_chart"),
            )
            .to_pandas()
        )

    o2_supp = _agg_o2(o2_base)
    o2_supp_store = _agg_o2(o2_base.filter(pl.col("store_hours").is_not_null() & (pl.col("store_hours") < pl.col("lm_target"))))

    # 3E. Hourly vitals + RR + GCS in [0, 24h) — BOTH charttime and storetime < landmark_target
    vital_ce = ce_val_clean.filter(
        pl.col("itemid").is_in(list(CHART_VITAL_MAP.keys()))
        & (pl.col("time_hours") >= 0.0)
        & (pl.col("time_hours") < 24.0)
        & pl.col("valuenum").is_not_null()
        & ~((pl.col("itemid") == 223900) & pl.col("val_clean").str.contains("ETT"))
    ).with_columns(
        pl.col("itemid").replace_strict(CHART_VITAL_MAP, default=None).alias("feature_raw"),
        pl.when(pl.col("itemid") == 223761)
        .then((pl.col("valuenum") - 32.0) * 5.0 / 9.0)
        .otherwise(pl.col("valuenum"))
        .alias("val_num"),
        pl.col("time_hours").floor().cast(pl.Int32).alias("hour_bin"),
        (((pl.col("time_hours") / 6.0).floor() + 1.0) * 6.0).alias("lm_target"),
        (pl.col("store_hours") - pl.col("time_hours")).alias("delay_h"),
    ).with_columns(
        pl.when(pl.col("feature_raw") == "temperature_f")
        .then(pl.lit("temperature"))
        .otherwise(pl.col("feature_raw"))
        .alias("feature")
    )

    vital_delay_stats = (
        vital_ce.filter(pl.col("delay_h").is_not_null())
        .select([
            pl.len().alias("n"),
            pl.col("delay_h").median().alias("median_h"),
            pl.col("delay_h").quantile(0.25).alias("q25_h"),
            pl.col("delay_h").quantile(0.75).alias("q75_h"),
            pl.col("delay_h").quantile(0.90).alias("p90_h"),
            (pl.col("delay_h") <= 0.5).mean().alias("frac_le_30min"),
            (pl.col("delay_h") <= 1.0).mean().alias("frac_le_1h"),
        ])
        .to_pandas()
    )

    range_expr = pl.lit(True)
    for feat, (lo, hi) in VALID_RANGES.items():
        if feat in {"heart_rate", "map", "sbp", "spo2", "temperature", "resp_rate"}:
            range_expr = range_expr & (
                (pl.col("feature") != feat) | ((pl.col("val_num") >= lo) & (pl.col("val_num") <= hi))
            )
    range_expr = range_expr & (
        (pl.col("feature") != "gcs_eye") | ((pl.col("val_num") >= 1) & (pl.col("val_num") <= 4))
    ) & (
        (pl.col("feature") != "gcs_verbal") | ((pl.col("val_num") >= 1) & (pl.col("val_num") <= 5))
    ) & (
        (pl.col("feature") != "gcs_motor") | ((pl.col("val_num") >= 1) & (pl.col("val_num") <= 6))
    )
    vital_clean = vital_ce.filter(range_expr)

    # Per-variable bedside delay audit + per-landmark pending audit
    vital_feat_delay = (
        vital_clean.with_columns(
            pl.when(pl.col("feature").is_in(["gcs_eye", "gcs_verbal", "gcs_motor"]))
            .then(pl.lit("gcs_components"))
            .otherwise(pl.col("feature"))
            .alias("audit_feature")
        )
        .group_by("audit_feature")
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store_hours").is_null().mean().alias("storetime_missing_frac"),
            pl.col("delay_h").median().alias("median_delay_h"),
            pl.col("delay_h").quantile(0.25).alias("q25_delay_h"),
            pl.col("delay_h").quantile(0.75).alias("q75_delay_h"),
            pl.col("delay_h").quantile(0.90).alias("p90_delay_h"),
            (pl.col("delay_h") <= 0.5).mean().alias("frac_le_30min"),
            (pl.col("delay_h") <= 1.0).mean().alias("frac_le_1h"),
            (pl.col("delay_h") > 1.0).mean().alias("frac_gt_1h"),
        )
        .sort("audit_feature")
        .to_pandas()
    )

    vital_lm_pending = (
        vital_clean.with_columns(
            (pl.col("store_hours").is_not_null() & (pl.col("store_hours") < pl.col("lm_target"))).alias("avail_at_lm")
        )
        .group_by("lm_target")
        .agg(
            pl.len().alias("total_obs_chart_in_window"),
            pl.col("avail_at_lm").sum().alias("available_by_storetime_lt_lm"),
            (~pl.col("avail_at_lm")).sum().alias("excluded_unvalidated_at_lm"),
            (~pl.col("avail_at_lm")).mean().alias("unvalidated_fraction"),
        )
        .sort("lm_target")
        .rename({"lm_target": "landmark_hours"})
        .to_pandas()
    )
    vital_lm_pending["domain"] = "bedside_vitals_and_gcs"

    def _pivot_vitals(v_pl: pl.DataFrame) -> pd.DataFrame:
        hv_long = v_pl.group_by(["case_id", "hour_bin", "feature"]).agg(pl.col("val_num").mean().alias("val"))
        if hv_long.height == 0:
            hv = pd.DataFrame(columns=["case_id", "hour_bin"] + list(VALID_RANGES.keys()))
        else:
            hv = hv_long.pivot(on="feature", index=["case_id", "hour_bin"], values="val").to_pandas()
        for col in ["heart_rate", "map", "sbp", "spo2", "temperature", "resp_rate", "gcs_eye", "gcs_verbal", "gcs_motor"]:
            if col not in hv.columns:
                hv[col] = np.nan
        hv["gcs_total"] = hv["gcs_eye"] + hv["gcs_verbal"] + hv["gcs_motor"]
        return hv

    hourly_vitals = _pivot_vitals(vital_clean)
    hourly_vitals_store = _pivot_vitals(
        vital_clean.filter(pl.col("store_hours").is_not_null() & (pl.col("store_hours") < pl.col("lm_target")))
    )

    print(f"  Chartevents pivoted: primary={hourly_vitals.shape}, storetime={hourly_vitals_store.shape} ({time.time()-t0:.1f}s)")
    return {
        "first_vital": first_vital,
        "first_chart_imv": first_chart_imv,
        "cs_raw": cs_raw,
        "o2_supp": o2_supp,
        "o2_supp_store": o2_supp_store,
        "hourly_vitals": hourly_vitals,
        "hourly_vitals_store": hourly_vitals_store,
        "vital_delay_stats": vital_delay_stats,
        "vital_feat_delay": vital_feat_delay,
        "vital_lm_pending": vital_lm_pending,
    }


def extract_labs_and_urine(cohort: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    print("[4/5] Single-pass Polars scan of labevents & outputevents (with storetime < landmark audit)...")
    coh_hadm = pl.from_pandas(cohort[["hadm_id", "case_id", "intime"]]).with_columns(
        pl.col("hadm_id").cast(pl.Int64),
        pl.col("intime").cast(pl.Datetime("us")),
    )

    q_non_art_spec = (
        pl.scan_csv(
            str(resolve_mimic_file("hosp", "labevents")),
            schema_overrides={"hadm_id": pl.Int64, "specimen_id": pl.Int64, "itemid": pl.Int64, "value": pl.Utf8},
            ignore_errors=True,
        )
        .select(["hadm_id", "specimen_id", "itemid", "value"])
        .filter(
            (pl.col("itemid") == 50800)
            & pl.col("value").str.to_uppercase().str.contains(r"VEN|MIX|CAP")
        )
        .join(coh_hadm.lazy().select(["hadm_id"]), on="hadm_id", how="inner")
        .select(["specimen_id"])
        .unique()
    )

    q_lab = (
        pl.scan_csv(
            str(resolve_mimic_file("hosp", "labevents")),
            schema_overrides={
                "hadm_id": pl.Int64,
                "specimen_id": pl.Int64,
                "itemid": pl.Int64,
                "charttime": pl.Utf8,
                "storetime": pl.Utf8,
                "valuenum": pl.Float64,
            },
            ignore_errors=True,
        )
        .select(["hadm_id", "specimen_id", "itemid", "charttime", "storetime", "valuenum"])
        .filter(pl.col("itemid").is_in(list(LAB_ITEM_MAP.keys())) & pl.col("valuenum").is_not_null())
        .join(coh_hadm.lazy(), on="hadm_id", how="inner")
        .join(q_non_art_spec.with_columns(pl.lit(1).alias("is_non_art")), on="specimen_id", how="left")
        .filter((~pl.col("itemid").is_in([50818, 50820, 50821])) | pl.col("is_non_art").is_null())
        .with_columns(
            pl.col("charttime").str.to_datetime(strict=False).alias("chart_dt"),
            pl.col("storetime").str.to_datetime(strict=False).alias("store_dt"),
        )
        .with_columns(
            ((pl.col("chart_dt") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("chart_hours"),
            ((pl.col("store_dt") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("store_hours"),
        )
        .filter((pl.col("chart_hours") >= -6.0) & (pl.col("chart_hours") < 24.0))
        .with_columns(
            pl.col("itemid").replace_strict(LAB_ITEM_MAP, default=None).alias("feature"),
            (pl.col("store_hours") - pl.col("chart_hours")).alias("turnaround_hours"),
        )
        .select(["case_id", "feature", "chart_hours", "store_hours", "turnaround_hours", "valuenum"])
    )
    labs_pl = q_lab.collect(engine="streaming")

    range_expr = pl.lit(True)
    for feat in set(LAB_ITEM_MAP.values()):
        lo, hi = VALID_RANGES[feat]
        range_expr = range_expr & (
            (pl.col("feature") != feat) | ((pl.col("valuenum") >= lo) & (pl.col("valuenum") <= hi))
        )
    labs_pl = labs_pl.filter(range_expr)

    lab_delay_audit = (
        labs_pl.filter((pl.col("chart_hours") >= 0.0) & (pl.col("chart_hours") < 24.0))
        .group_by("feature")
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store_hours").is_null().mean().alias("storetime_missing_frac"),
            pl.col("turnaround_hours").median().alias("median_turnaround_h"),
            pl.col("turnaround_hours").quantile(0.25).alias("q25_turnaround_h"),
            pl.col("turnaround_hours").quantile(0.75).alias("q75_turnaround_h"),
            pl.col("turnaround_hours").quantile(0.90).alias("p90_turnaround_h"),
            (pl.col("turnaround_hours") > 1.0).mean().alias("frac_gt_1h"),
            (pl.col("turnaround_hours") > 2.0).mean().alias("frac_gt_2h"),
        )
        .sort("feature")
        .to_pandas()
    )

    coh_stay = pl.from_pandas(cohort[["stay_id", "case_id", "intime"]]).with_columns(
        pl.col("stay_id").cast(pl.Int64),
        pl.col("intime").cast(pl.Datetime("us")),
    )
    q_uo_raw = (
        pl.scan_csv(
            str(resolve_mimic_file("icu", "outputevents")),
            schema_overrides={
                "stay_id": pl.Int64,
                "itemid": pl.Int64,
                "charttime": pl.Utf8,
                "storetime": pl.Utf8,
                "value": pl.Float64,
            },
            ignore_errors=True,
        )
        .select(["stay_id", "itemid", "charttime", "storetime", "value"])
        .filter(pl.col("itemid").is_in(list(URINE_ITEMIDS)) & pl.col("value").is_not_null())
        .join(coh_stay.lazy(), on="stay_id", how="inner")
        .with_columns(
            pl.col("charttime").str.to_datetime(strict=False).alias("chart_dt"),
            pl.col("storetime").str.to_datetime(strict=False).alias("store_dt"),
        )
        .with_columns(
            ((pl.col("chart_dt") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("chart_hours"),
            ((pl.col("store_dt") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("store_hours"),
        )
        .filter((pl.col("chart_hours") >= 0.0) & (pl.col("chart_hours") < 24.0) & (pl.col("value") >= 0.0))
        .with_columns(
            pl.col("chart_hours").floor().cast(pl.Int32).alias("hour_bin"),
            (((pl.col("chart_hours") / 6.0).floor() + 1.0) * 6.0).alias("lm_target"),
            (pl.col("store_hours") - pl.col("chart_hours")).alias("delay_h"),
        )
    )
    uo_pl = q_uo_raw.collect(engine="streaming")

    uo_delay_row = (
        uo_pl.select([
            pl.lit("urine_output").alias("audit_feature"),
            pl.len().alias("n_obs"),
            pl.col("store_hours").is_null().mean().alias("storetime_missing_frac"),
            pl.col("delay_h").median().alias("median_delay_h"),
            pl.col("delay_h").quantile(0.25).alias("q25_delay_h"),
            pl.col("delay_h").quantile(0.75).alias("q75_delay_h"),
            pl.col("delay_h").quantile(0.90).alias("p90_delay_h"),
            (pl.col("delay_h") <= 0.5).mean().alias("frac_le_30min"),
            (pl.col("delay_h") <= 1.0).mean().alias("frac_le_1h"),
            (pl.col("delay_h") > 1.0).mean().alias("frac_gt_1h"),
        ])
        .to_pandas()
    )

    uo_lm_pending = (
        uo_pl.with_columns(
            (pl.col("store_hours").is_not_null() & (pl.col("store_hours") < pl.col("lm_target"))).alias("avail_at_lm")
        )
        .group_by("lm_target")
        .agg(
            pl.len().alias("total_obs_chart_in_window"),
            pl.col("avail_at_lm").sum().alias("available_by_storetime_lt_lm"),
            (~pl.col("avail_at_lm")).sum().alias("excluded_unvalidated_at_lm"),
            (~pl.col("avail_at_lm")).mean().alias("unvalidated_fraction"),
        )
        .sort("lm_target")
        .rename({"lm_target": "landmark_hours"})
        .to_pandas()
    )
    uo_lm_pending["domain"] = "urine_output"

    hourly_uo = (
        uo_pl.group_by(["case_id", "hour_bin"])
        .agg(pl.col("value").sum().alias("urine_output"))
        .filter(pl.col("urine_output") <= 10000.0)
        .to_pandas()
    )
    hourly_uo_store = (
        uo_pl.filter(pl.col("store_hours").is_not_null() & (pl.col("store_hours") < pl.col("lm_target")))
        .group_by(["case_id", "hour_bin"])
        .agg(pl.col("value").sum().alias("urine_output"))
        .filter(pl.col("urine_output") <= 10000.0)
        .to_pandas()
    )

    print(f"  Labs: {labs_pl.height:,}; urine primary={len(hourly_uo):,}, storetime={len(hourly_uo_store):,} ({time.time()-t0:.1f}s)")
    return {
        "labs_df": labs_pl.to_pandas(),
        "lab_delay_audit": lab_delay_audit,
        "hourly_uo": hourly_uo,
        "hourly_uo_store": hourly_uo_store,
        "uo_delay_row": uo_delay_row,
        "uo_lm_pending": uo_lm_pending,
    }


def _summarize_window_feature(
    df_feat: pd.DataFrame,
    case_ids: pd.Index,
    feature: str,
    landmark: float,
    lookback: float,
) -> pd.DataFrame:
    idx = pd.Index(case_ids, name="case_id")
    out = pd.DataFrame(index=idx)
    if df_feat.empty:
        for suf in ("last", "mean", "min", "max", "slope", "delta6h"):
            out[f"{feature}_{suf}"] = np.nan
        out[f"{feature}_missing_rate"] = 1.0
        out[f"{feature}_time_since_last"] = float(lookback)
        return out

    df_s = df_feat.sort_values(["case_id", "hour_bin"])
    grp = df_s.groupby("case_id", sort=False)
    desc = grp["val"].agg(["last", "mean", "min", "max", "first", "count"])
    last_t = grp["hour_bin"].max()

    t = df_s["hour_bin"].astype(float).to_numpy()
    v = df_s["val"].astype(float).to_numpy()
    tmp = pd.DataFrame({"case_id": df_s["case_id"].to_numpy(), "t": t, "v": v, "tt": t * t, "tv": t * v})
    sums = tmp.groupby("case_id", sort=False).agg(
        n=("v", "count"), st=("t", "sum"), sv=("v", "sum"), stt=("tt", "sum"), stv=("tv", "sum"),
    )
    den = sums["stt"] - sums["st"].pow(2) / sums["n"]
    num = sums["stv"] - sums["st"] * sums["sv"] / sums["n"]
    slope = (num / den.replace(0.0, np.nan)).where(sums["n"] >= 2, 0.0)
    delta = (desc["last"] - desc["first"]).where(desc["count"] >= 2, 0.0)

    out[f"{feature}_last"] = desc["last"].reindex(idx)
    out[f"{feature}_mean"] = desc["mean"].reindex(idx)
    out[f"{feature}_min"] = desc["min"].reindex(idx)
    out[f"{feature}_max"] = desc["max"].reindex(idx)
    out[f"{feature}_slope"] = slope.reindex(idx)
    out[f"{feature}_missing_rate"] = (1.0 - desc["count"].reindex(idx).fillna(0) / float(lookback)).clip(0.0, 1.0)
    out[f"{feature}_time_since_last"] = (landmark - last_t.reindex(idx)).fillna(float(lookback))
    out[f"{feature}_delta6h"] = delta.reindex(idx)
    return out


def build_code_status_landmarks(states: pd.DataFrame, cs_raw: pd.DataFrame) -> pd.DataFrame:
    """Build self-contained r1_code_status_landmarks.parquet from raw chartevents Code Status."""
    out_frames = []
    cs_s = cs_raw.sort_values(["case_id", "time_hours"])
    for lm in LANDMARKS:
        base = states.loc[states["landmark_hours"] == lm, ["case_id", "landmark_hours"]].copy()
        # Charttime <= L active status (most recent order at or before L)
        sub_c = cs_s[cs_s["time_hours"] <= lm]
        last_c = sub_c.groupby("case_id", sort=False).last()[["is_dni_cmo", "is_any_limitation"]]
        # Storetime < L active status
        sub_st = cs_s[cs_s["store_hours"].notna() & (cs_s["store_hours"] < lm) & (cs_s["time_hours"] <= lm)]
        last_st = sub_st.groupby("case_id", sort=False).last()[["is_dni_cmo"]].rename(
            columns={"is_dni_cmo": "intubation_limitation_store_active"}
        )
        base = base.merge(
            last_c.rename(columns={"is_dni_cmo": "intubation_limitation_active", "is_any_limitation": "any_code_limitation_active"}),
            on="case_id", how="left",
        ).merge(last_st, on="case_id", how="left")
        for c in ["intubation_limitation_active", "any_code_limitation_active", "intubation_limitation_store_active"]:
            base[c] = base[c].fillna(0).astype(int)
        out_frames.append(base)
    return pd.concat(out_frames, ignore_index=True)


def build_rolling_feature_matrix(
    states: pd.DataFrame,
    coh: pd.DataFrame,
    hv: pd.DataFrame,
    huo: pd.DataFrame,
    o2_supp: pd.DataFrame,
    niv_proc: pd.DataFrame,
    labs_df: pd.DataFrame,
    enforce_niv_storetime: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    vital_feats = ["heart_rate", "map", "sbp", "spo2", "temperature", "resp_rate", "gcs_total"]
    lab_feats = ["lactate", "creatinine", "bilirubin", "platelets", "wbc", "pao2", "paco2", "ph"]
    feat_frames = []
    lab_leak_audit_rows = []

    for lm in LANDMARKS:
        ids = pd.Index(states.loc[states["landmark_hours"] == lm, "case_id"].unique(), name="case_id")
        win_lo = lm - LOOKBACK
        pieces = []

        hv_win = hv[(hv["hour_bin"] >= win_lo) & (hv["hour_bin"] < lm) & hv["case_id"].isin(ids)]
        for f in vital_feats:
            sub = hv_win[["case_id", "hour_bin", f]].dropna(subset=[f]).rename(columns={f: "val"})
            pieces.append(_summarize_window_feature(sub, ids, f, lm, LOOKBACK))

        uo_win = huo[(huo["hour_bin"] >= win_lo) & (huo["hour_bin"] < lm) & huo["case_id"].isin(ids)]
        pieces.append(_summarize_window_feature(
            uo_win.rename(columns={"urine_output": "val"}), ids, "urine_output", lm, LOOKBACK
        ))

        lab_chart_win = labs_df[
            (labs_df["chart_hours"] >= win_lo) & (labs_df["chart_hours"] < lm) & labs_df["case_id"].isin(ids)
        ].copy()
        lab_chart_win["available_at_lm"] = lab_chart_win["store_hours"].notna() & (lab_chart_win["store_hours"] < lm)
        lab_leak_audit_rows.append({
            "landmark_hours": lm,
            "total_labs_chart_in_window": int(len(lab_chart_win)),
            "available_by_storetime_lt_lm": int(lab_chart_win["available_at_lm"].sum()),
            "excluded_pending_result_at_lm": int((~lab_chart_win["available_at_lm"]).sum()),
            "pending_fraction": float((~lab_chart_win["available_at_lm"]).mean()) if len(lab_chart_win) else 0.0,
        })

        lab_avail = lab_chart_win[lab_chart_win["available_at_lm"]].copy()
        lab_avail["hour_bin"] = np.floor(lab_avail["chart_hours"]).astype(int)
        lab_hourly = (
            lab_avail.groupby(["case_id", "hour_bin", "feature"], sort=False)["valuenum"]
            .mean()
            .reset_index()
            .rename(columns={"valuenum": "val"})
        )
        for f in lab_feats:
            sub = lab_hourly[lab_hourly["feature"] == f][["case_id", "hour_bin", "val"]]
            pieces.append(_summarize_window_feature(sub, ids, f, lm, LOOKBACK))

        o2_win = o2_supp[(o2_supp["hour_bin"] >= win_lo) & (o2_supp["hour_bin"] < lm) & o2_supp["case_id"].isin(ids)]
        niv_cond = (niv_proc["start_hours"] < lm) & (niv_proc["end_hours"] > win_lo)
        if enforce_niv_storetime:
            niv_cond = niv_cond & niv_proc["store_hours"].notna() & (niv_proc["store_hours"] < lm)
        niv_win_ids = set(niv_proc.loc[niv_cond, "case_id"])

        o2_agg = o2_win.sort_values(["case_id", "hour_bin"]).groupby("case_id", sort=False).agg(
            o2_support_max=("o2_support_level", "max"),
            o2_support_last=("o2_support_level", "last"),
            o2_any_flag=("has_any_o2_chart", "max"),
            hfnc_flag=("has_hfnc_chart", "max"),
            niv_chart_flag=("has_niv_chart", "max"),
        ).reindex(ids)
        o2_out = pd.DataFrame(index=ids)
        o2_out["o2_support_max"] = o2_agg["o2_support_max"].fillna(0.0)
        o2_out["o2_support_last"] = o2_agg["o2_support_last"].fillna(0.0)
        o2_out["o2_any_flag"] = o2_agg["o2_any_flag"].fillna(0).astype(int)
        o2_out["hfnc_flag"] = o2_agg["hfnc_flag"].fillna(0).astype(int)
        o2_out["niv_flag"] = np.maximum(
            o2_agg["niv_chart_flag"].fillna(0).astype(int),
            o2_out.index.isin(niv_win_ids).astype(int),
        )
        o2_out["o2_support_max"] = np.where(o2_out["niv_flag"] == 1, 3.0, o2_out["o2_support_max"])
        pieces.append(o2_out)

        lm_frame = pd.concat(pieces, axis=1).reset_index()
        lm_frame["landmark_hours"] = lm
        feat_frames.append(lm_frame)

    features = pd.concat(feat_frames, ignore_index=True)
    features = features.merge(
        coh[["case_id", "subject_id", "age", "sex", "first_careunit", "admission_type", "anchor_year_group"]],
        on="case_id", how="left", validate="many_to_one",
    )
    return features, lab_leak_audit_rows


def build_states_and_features(
    cohort: pd.DataFrame,
    imv_episodes: pd.DataFrame,
    intub_df: pd.DataFrame,
    niv_proc: pd.DataFrame,
    chart_res: dict[str, Any],
    lab_res: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    print("[5/5] Building landmark states, Path B storetime features, Code Status, and empirical audits...")

    proc_first = imv_episodes.groupby("case_id").agg(
        proc_imv_start_hours=("start_hours", "min"),
        proc_imv_avail_hours=("first_avail_hours", "min"),
    )
    coh = cohort.merge(proc_first, on="case_id", how="left")
    coh = coh.merge(chart_res["first_vital"], on="case_id", how="left")
    coh = coh.merge(chart_res["first_chart_imv"], on="case_id", how="left")
    coh = coh.merge(intub_df, on="case_id", how="left")

    coh["any_chart_or_intub_imv_hours"] = coh[["chart_imv_start_hours", "intub_proc_hours"]].min(axis=1)
    coh["harmonized_imv_start_hours"] = coh[["proc_imv_start_hours", "any_chart_or_intub_imv_hours"]].min(axis=1)
    coh["harmonized_imv_avail_hours"] = coh[
        ["proc_imv_avail_hours", "chart_imv_avail_hours", "intub_proc_avail_hours"]
    ].min(axis=1)

    both = coh[coh["proc_imv_start_hours"].notna() & coh["chart_imv_start_hours"].notna()].copy()
    both["signed_diff_h"] = both["proc_imv_start_hours"] - both["chart_imv_start_hours"]
    timing_audit = {
        "n_proc_imv_stays": int(coh["proc_imv_start_hours"].notna().sum()),
        "n_chart_imv_stays": int(coh["chart_imv_start_hours"].notna().sum()),
        "n_both_matched": int(len(both)),
        "signed_diff_proc_minus_chart_median_h": float(both["signed_diff_h"].median()) if len(both) else np.nan,
        "signed_diff_q25_h": float(both["signed_diff_h"].quantile(0.25)) if len(both) else np.nan,
        "signed_diff_q75_h": float(both["signed_diff_h"].quantile(0.75)) if len(both) else np.nan,
        "signed_diff_p05_h": float(both["signed_diff_h"].quantile(0.05)) if len(both) else np.nan,
        "signed_diff_p95_h": float(both["signed_diff_h"].quantile(0.95)) if len(both) else np.nan,
        "abs_diff_median_h": float(both["signed_diff_h"].abs().median()) if len(both) else np.nan,
        "within_1h_frac": float((both["signed_diff_h"].abs() <= 1.0).mean()) if len(both) else np.nan,
        "within_2h_frac": float((both["signed_diff_h"].abs() <= 2.0).mean()) if len(both) else np.nan,
        "chart_precedes_proc_frac": float((both["signed_diff_h"] > 0).mean()) if len(both) else np.nan,
    }

    state_frames = []
    for lm in LANDMARKS:
        present = coh[coh["icu_los_hours"] > lm].copy()
        present["landmark_hours"] = lm

        active_proc = set(
            imv_episodes.loc[(imv_episodes["start_hours"] <= lm) & (imv_episodes["end_hours"] > lm), "case_id"]
        )
        prior_proc = set(imv_episodes.loc[imv_episodes["start_hours"] <= lm, "case_id"])
        is_act_p = present["case_id"].isin(active_proc)
        is_pri_p = present["case_id"].isin(prior_proc)
        present["v29_state"] = np.select([is_act_p, is_pri_p & ~is_act_p], ["active", "resolved"], default="never_exposed")
        present["v29_eligible"] = (present["v29_state"] == "never_exposed").astype(int)
        present["v29_outcome_6h"] = (
            (present["v29_eligible"] == 1)
            & (present["proc_imv_start_hours"] > lm)
            & (present["proc_imv_start_hours"] <= lm + 6.0)
        ).astype(int)

        present["has_vital_before_lm"] = (
            present["first_vital_exact_hours"].notna() & (present["first_vital_exact_hours"] < lm)
        ).astype(int)
        present["has_vital_store_before_lm"] = (
            present["first_vital_avail_hours"].notna() & (present["first_vital_avail_hours"] < lm)
        ).astype(int)

        prior_chart_imv = present["any_chart_or_intub_imv_hours"].notna() & (present["any_chart_or_intub_imv_hours"] <= lm)
        present["prior_any_imv"] = (is_pri_p | prior_chart_imv).astype(int)
        present["prior_chart_only_imv"] = (~is_pri_p & prior_chart_imv).astype(int)
        present["prior_any_imv_store_le_lm"] = (
            present["harmonized_imv_avail_hours"].notna() & (present["harmonized_imv_avail_hours"] <= lm)
        ).astype(int)

        alive_at_lm = present["death_hours"].isna() | (present["death_hours"] > lm)
        present["r1_eligible"] = (
            (present["has_vital_before_lm"] == 1) & (present["prior_any_imv"] == 0) & alive_at_lm
        ).astype(int)
        present["r1_storetime_eligible"] = (
            (present["has_vital_store_before_lm"] == 1) & (present["prior_any_imv_store_le_lm"] == 0) & alive_at_lm
        ).astype(int)

        onset = present["harmonized_imv_start_hours"]
        proc_onset = present["proc_imv_start_hours"]
        in_icu = onset <= present["icu_los_hours"]

        present["outcome_r1_6h"] = ((present["r1_eligible"] == 1) & in_icu & (onset > lm) & (onset <= lm + 6.0)).astype(int)
        present["outcome_r1_6h_in_icu"] = present["outcome_r1_6h"]
        present["outcome_r1_12h"] = ((present["r1_eligible"] == 1) & in_icu & (onset > lm) & (onset <= lm + 12.0)).astype(int)
        present["outcome_r1_12h_in_icu"] = present["outcome_r1_12h"]
        present["outcome_r1_24h"] = ((present["r1_eligible"] == 1) & in_icu & (onset > lm) & (onset <= lm + 24.0)).astype(int)
        present["outcome_r1_24h_in_icu"] = present["outcome_r1_24h"]

        # For full EHR-feed storetime eligibility sensitivity: true clinical future IMV in (L, L+6]
        present["outcome_store_elig_true_future_6h"] = (
            (present["r1_storetime_eligible"] == 1)
            & (present["prior_any_imv"] == 0)
            & in_icu
            & (onset > lm)
            & (onset <= lm + 6.0)
        ).astype(int)

        present["outcome_r1_gap1h"] = ((present["r1_eligible"] == 1) & in_icu & (onset > lm + 1.0) & (onset <= lm + 6.0)).astype(int)
        present["outcome_r1_gap2h"] = ((present["r1_eligible"] == 1) & in_icu & (onset > lm + 2.0) & (onset <= lm + 6.0)).astype(int)
        present["outcome_proc_confirmed_6h"] = (
            (present["r1_eligible"] == 1) & (proc_onset <= present["icu_los_hours"]) & (proc_onset > lm) & (proc_onset <= lm + 6.0)
        ).astype(int)
        present["outcome_intub_confirmed_6h"] = (
            (present["r1_eligible"] == 1) & (present["intub_proc_hours"] > lm) & (present["intub_proc_hours"] <= lm + 6.0)
        ).astype(int)
        present["history_inclusive_outcome_r1"] = (
            (present["prior_any_imv"] == 1) | (present["outcome_r1_6h"] == 1)
        ).astype(int)

        present["event_time_r1_hours"] = onset.where(present["outcome_r1_6h"] == 1)
        present["event_time_any_r1_hours"] = onset.where(present["r1_eligible"] == 1)
        present["lead_time_r1_hours"] = (present["event_time_r1_hours"] - lm).where(present["outcome_r1_6h"] == 1)

        # Competing events within 6h horizon (both hospital death and strict in-ICU death)
        present["competing_death_6h"] = (
            (present["r1_eligible"] == 1)
            & (present["outcome_r1_6h"] == 0)
            & (present["death_hours"] > lm)
            & (present["death_hours"] <= lm + 6.0)
        ).astype(int)
        present["competing_death_in_icu_6h"] = (
            (present["competing_death_6h"] == 1)
            & (present["death_hours"] <= present["icu_los_hours"])
        ).astype(int)
        present["competing_death_post_icu_ward_6h"] = (
            (present["competing_death_6h"] == 1)
            & (present["death_hours"] > present["icu_los_hours"])
        ).astype(int)
        present["competing_discharge_6h"] = (
            (present["r1_eligible"] == 1)
            & (present["outcome_r1_6h"] == 0)
            & (present["competing_death_6h"] == 0)
            & (present["icu_los_hours"] <= lm + 6.0)
        ).astype(int)

        state_frames.append(present)

    states = pd.concat(state_frames, ignore_index=True)
    pos_counts = states.groupby("case_id")["outcome_r1_6h"].sum()
    assert pos_counts.le(1).all(), "ERROR: Multiple positive 6h outcomes for a patient!"

    # Build Primary feature matrix (labs storetime < L; bedside vitals/urine charttime in [L-6, L))
    features, lab_leak_audit_rows = build_rolling_feature_matrix(
        states, coh,
        chart_res["hourly_vitals"], lab_res["hourly_uo"], chart_res["o2_supp"],
        niv_proc, lab_res["labs_df"], enforce_niv_storetime=False,
    )

    # Build Path B Strict All-Predictor storetime < L feature matrix
    features_storetime, _ = build_rolling_feature_matrix(
        states, coh,
        chart_res["hourly_vitals_store"], lab_res["hourly_uo_store"], chart_res["o2_supp_store"],
        niv_proc, lab_res["labs_df"], enforce_niv_storetime=True,
    )

    # Build self-contained Code Status landmarks
    code_status_lm = build_code_status_landmarks(states, chart_res["cs_raw"])

    # --- PATH B EMPIRICAL AUDIT 1: Exact 6h CVICU Arrival Numerators & Denominators ---
    st6_v29 = states[(states["landmark_hours"] == 6.0) & (states["v29_eligible"] == 1)].copy()
    cv_ev = st6_v29[(st6_v29["is_cvicu"] == 1) & (st6_v29["v29_outcome_6h"] == 1)]
    ncv_ev = st6_v29[(st6_v29["is_cvicu"] == 0) & (st6_v29["v29_outcome_6h"] == 1)]
    cv_nev = st6_v29[(st6_v29["is_cvicu"] == 1) & (st6_v29["v29_outcome_6h"] == 0)]
    ncv_nev = st6_v29[(st6_v29["is_cvicu"] == 0) & (st6_v29["v29_outcome_6h"] == 0)]
    unmon_ev = st6_v29[(st6_v29["v29_outcome_6h"] == 1) & (st6_v29["has_vital_before_lm"] == 0)].copy()
    mon_ncv_ev = st6_v29[(st6_v29["is_cvicu"] == 0) & (st6_v29["v29_outcome_6h"] == 1) & (st6_v29["has_vital_before_lm"] == 1)].copy()

    diff_unmon = (unmon_ev["proc_imv_start_hours"] - unmon_ev["first_vital_exact_hours"]).dropna()
    cvicu_arrival_audit = {
        "st6_v29_total_n": int(len(st6_v29)),
        "st6_v29_events_n": int(st6_v29["v29_outcome_6h"].sum()),
        "cvicu_events_6h_n": int(len(cv_ev)),
        "cvicu_events_6h_no_vital_n": int((cv_ev["has_vital_before_lm"] == 0).sum()),
        "cvicu_events_6h_no_vital_pct": float(100.0 * (cv_ev["has_vital_before_lm"] == 0).mean()) if len(cv_ev) else 0.0,
        "non_cvicu_events_6h_n": int(len(ncv_ev)),
        "non_cvicu_events_6h_no_vital_n": int((ncv_ev["has_vital_before_lm"] == 0).sum()),
        "non_cvicu_events_6h_no_vital_pct": float(100.0 * (ncv_ev["has_vital_before_lm"] == 0).mean()) if len(ncv_ev) else 0.0,
        "cvicu_nonevents_6h_n": int(len(cv_nev)),
        "cvicu_nonevents_6h_no_vital_n": int((cv_nev["has_vital_before_lm"] == 0).sum()),
        "cvicu_nonevents_6h_no_vital_pct": float(100.0 * (cv_nev["has_vital_before_lm"] == 0).mean()) if len(cv_nev) else 0.0,
        "non_cvicu_nonevents_6h_n": int(len(ncv_nev)),
        "non_cvicu_nonevents_6h_no_vital_n": int((ncv_nev["has_vital_before_lm"] == 0).sum()),
        "non_cvicu_nonevents_6h_no_vital_pct": float(100.0 * (ncv_nev["has_vital_before_lm"] == 0).mean()) if len(ncv_nev) else 0.0,
        "unmonitored_6h_events_total_n": int(len(unmon_ev)),
        "unmonitored_imv_minus_first_vital_n": int(len(diff_unmon)),
        "unmonitored_imv_minus_first_vital_median_h": float(diff_unmon.median()) if len(diff_unmon) else np.nan,
        "unmonitored_imv_minus_first_vital_q25_h": float(diff_unmon.quantile(0.25)) if len(diff_unmon) else np.nan,
        "unmonitored_imv_minus_first_vital_q75_h": float(diff_unmon.quantile(0.75)) if len(diff_unmon) else np.nan,
        "unmonitored_within_1h_pct": float(100.0 * (diff_unmon.abs() <= 1.0).mean()) if len(diff_unmon) else 0.0,
        "unmonitored_csurg_n": int((unmon_ev["curr_service"] == "CSURG").sum()),
        "unmonitored_csurg_pct": float(100.0 * (unmon_ev["curr_service"] == "CSURG").mean()) if len(unmon_ev) else 0.0,
        "unmonitored_surgical_service_pct": float(100.0 * unmon_ev["is_surgical_service"].mean()) if len(unmon_ev) else 0.0,
        "unmonitored_prev_careunit_counts": {str(k): int(v) for k, v in unmon_ev["prev_careunit"].value_counts().items()},
        "unmonitored_admission_location_counts": {str(k): int(v) for k, v in unmon_ev["admission_location"].fillna("NA").value_counts().items()},
        "unmonitored_has_intub_224385_n": int(unmon_ev["intub_proc_hours"].notna().sum()),
        "unmonitored_has_intub_224385_pct": float(100.0 * unmon_ev["intub_proc_hours"].notna().mean()) if len(unmon_ev) else 0.0,
        "monitored_non_cvicu_6h_events_n": int(len(mon_ncv_ev)),
        "monitored_non_cvicu_has_intub_224385_n": int(mon_ncv_ev["intub_proc_hours"].notna().sum()),
        "monitored_non_cvicu_has_intub_224385_pct": float(100.0 * mon_ncv_ev["intub_proc_hours"].notna().mean()) if len(mon_ncv_ev) else 0.0,
    }

    # --- PATH B EMPIRICAL AUDIT 2: In-ICU Bounding of IMV Onset & Competing Deaths ---
    prim_st = states[(states["r1_eligible"] == 1) & (states["is_unplanned_non_cvicu"] == 1)].copy()
    te_st = prim_st[prim_st["anchor_year_group"].isin({"2017 - 2019", "2020 - 2022"})].copy()
    in_icu_bounding_audit = {
        "full_primary": {
            "events_6h_total": int(prim_st["outcome_r1_6h"].sum()),
            "events_6h_in_icu": int(prim_st["outcome_r1_6h_in_icu"].sum()),
            "events_6h_after_outtime": int((prim_st["outcome_r1_6h"] - prim_st["outcome_r1_6h_in_icu"]).sum()),
            "events_12h_total": int(prim_st["outcome_r1_12h"].sum()),
            "events_12h_in_icu": int(prim_st["outcome_r1_12h_in_icu"].sum()),
            "events_24h_total": int(prim_st["outcome_r1_24h"].sum()),
            "events_24h_in_icu": int(prim_st["outcome_r1_24h_in_icu"].sum()),
            "competing_death_6h_total": int(prim_st["competing_death_6h"].sum()),
            "competing_death_in_icu_6h": int(prim_st["competing_death_in_icu_6h"].sum()),
            "competing_death_post_icu_ward_6h": int(prim_st["competing_death_post_icu_ward_6h"].sum()),
            "competing_discharge_6h": int(prim_st["competing_discharge_6h"].sum()),
        },
        "test_2017_2022": {
            "events_6h_total": int(te_st["outcome_r1_6h"].sum()),
            "events_6h_in_icu": int(te_st["outcome_r1_6h_in_icu"].sum()),
            "events_6h_after_outtime": int((te_st["outcome_r1_6h"] - te_st["outcome_r1_6h_in_icu"]).sum()),
            "events_12h_total": int(te_st["outcome_r1_12h"].sum()),
            "events_12h_in_icu": int(te_st["outcome_r1_12h_in_icu"].sum()),
            "events_24h_total": int(te_st["outcome_r1_24h"].sum()),
            "events_24h_in_icu": int(te_st["outcome_r1_24h_in_icu"].sum()),
            "competing_death_6h_total": int(te_st["competing_death_6h"].sum()),
            "competing_death_in_icu_6h": int(te_st["competing_death_in_icu_6h"].sum()),
            "competing_death_post_icu_ward_6h": int(te_st["competing_death_post_icu_ward_6h"].sum()),
            "competing_discharge_6h": int(te_st["competing_discharge_6h"].sum()),
        },
        "storetime_eligibility_gap_test": {
            "r1_eligible_n": int(len(te_st)),
            "r1_storetime_eligible_n": int(
                states[(states["is_unplanned_non_cvicu"] == 1) & (states["anchor_year_group"].isin({"2017 - 2019", "2020 - 2022"}))]["r1_storetime_eligible"].sum()
            ),
            "already_intubated_at_bedside_but_storetime_gt_lm_n": int(
                states[
                    (states["is_unplanned_non_cvicu"] == 1)
                    & (states["anchor_year_group"].isin({"2017 - 2019", "2020 - 2022"}))
                    & (states["r1_storetime_eligible"] == 1)
                    & (states["prior_any_imv"] == 1)
                ].shape[0]
            ),
        },
    }

    # --- PATH B EMPIRICAL AUDIT 3: Admission-Year Offset vs anchor_year_group ---
    prim_pts = prim_st.drop_duplicates("case_id")
    off = prim_pts["year_offset"]
    anchor_year_offset_audit = {
        "n_unique_primary_patients": int(len(prim_pts)),
        "offset_eq_0_n": int((off == 0).sum()),
        "offset_eq_0_pct": float(100.0 * (off == 0).mean()) if len(prim_pts) else 0.0,
        "offset_le_1_pct": float(100.0 * (off <= 1).mean()) if len(prim_pts) else 0.0,
        "offset_le_2_pct": float(100.0 * (off <= 2).mean()) if len(prim_pts) else 0.0,
        "offset_gt_0_n": int((off > 0).sum()),
        "offset_median_y": float(off.median()) if len(prim_pts) else 0.0,
        "offset_q75_y": float(off.quantile(0.75)) if len(prim_pts) else 0.0,
        "offset_p90_y": float(off.quantile(0.90)) if len(prim_pts) else 0.0,
        "offset_max_y": int(off.max()) if len(prim_pts) else 0,
    }

    bedside_delay_by_feature = pd.concat([chart_res["vital_feat_delay"], lab_res["uo_delay_row"]], ignore_index=True)
    bedside_lm_pending = pd.concat([chart_res["vital_lm_pending"], lab_res["uo_lm_pending"]], ignore_index=True)

    extra_audit = {
        "timing_audit": timing_audit,
        "lab_storetime_landmark_audit": lab_leak_audit_rows,
        "vital_storetime_delay": chart_res["vital_delay_stats"].to_dict(orient="records"),
        "bedside_delay_by_feature": bedside_delay_by_feature.to_dict(orient="records"),
        "bedside_storetime_landmark_audit": bedside_lm_pending.to_dict(orient="records"),
        "lab_turnaround_by_feature": lab_res["lab_delay_audit"].to_dict(orient="records"),
        "cvicu_6h_arrival_audit": cvicu_arrival_audit,
        "in_icu_bounding_audit": in_icu_bounding_audit,
        "anchor_year_offset_audit": anchor_year_offset_audit,
    }
    print(f"  Built states {states.shape}, features {features.shape}, storetime features {features_storetime.shape} in {time.time()-t0:.1f}s")
    return states, features, features_storetime, code_status_lm, extra_audit


def summarize_cohorts_and_audit(states: pd.DataFrame) -> pd.DataFrame:
    rows = []
    subsets = {
        "v29_original_uncleaned": states["v29_eligible"] == 1,
        "r1_all_monitored_icu": states["r1_eligible"] == 1,
        "r1_primary_unplanned_non_cvicu": (states["r1_eligible"] == 1) & (states["is_unplanned_non_cvicu"] == 1),
        "r1_strict_unplanned_non_surgical": (states["r1_eligible"] == 1) & (states["is_unplanned_non_surgical"] == 1),
        "r1_cvicu_or_planned_surgical_monitored": (states["r1_eligible"] == 1) & (states["is_unplanned_non_cvicu"] == 0),
    }
    for sname, mask in subsets.items():
        outcome_col = "v29_outcome_6h" if sname == "v29_original_uncleaned" else "outcome_r1_6h"
        sub = states[mask]
        for lm in LANDMARKS + [0.0]:
            d = sub if lm == 0.0 else sub[sub["landmark_hours"] == lm]
            rows.append({
                "cohort": sname,
                "landmark_hours": "pooled" if lm == 0.0 else int(lm),
                "assessments": int(len(d)),
                "unique_patients": int(d["case_id"].nunique()),
                "events_6h": int(d[outcome_col].sum()),
                "event_rate_pct": float(100.0 * d[outcome_col].mean()) if len(d) else 0.0,
                "events_proc_confirmed_6h": int(d["outcome_proc_confirmed_6h"].sum()),
                "events_intub_confirmed_6h": int(d["outcome_intub_confirmed_6h"].sum()),
                "events_gap1h": int(d["outcome_r1_gap1h"].sum()),
                "events_gap2h": int(d["outcome_r1_gap2h"].sum()),
                "competing_death_6h": int(d["competing_death_6h"].sum()),
                "competing_death_in_icu_6h": int(d["competing_death_in_icu_6h"].sum()),
                "competing_discharge_6h": int(d["competing_discharge_6h"].sum()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    global BASE_DIR, RAW_DIR, SSD_HOSP_DIR, OUT_PROC_DIR, OUT_RES_DIR
    ap = argparse.ArgumentParser(description="BMJHCI R1 Path B Step 46: Unified Extraction & Empirical Audit")
    ap.add_argument("--mimic-dir", type=Path, default=None, help="Path to MIMIC-IV v3.1 root containing hosp/ and icu/")
    ap.add_argument("--hosp-dir", type=Path, default=None, help="Optional separate path to MIMIC-IV hosp/ directory")
    ap.add_argument("--work-dir", type=Path, default=None, help="Output workspace directory")
    args = ap.parse_args()

    if args.work_dir is not None:
        BASE_DIR = args.work_dir.resolve()
        OUT_PROC_DIR = BASE_DIR / "data" / "processed" / "v30_bmjhci_r1"
        OUT_RES_DIR = BASE_DIR / "results" / "bmjhci_r2" / "v31_bmjhci_r2" / "audit"
    if args.mimic_dir is not None:
        RAW_DIR = args.mimic_dir.resolve()
        SSD_HOSP_DIR = RAW_DIR / "hosp"
    if args.hosp_dir is not None:
        SSD_HOSP_DIR = args.hosp_dir.resolve()

    t_start = time.time()
    OUT_PROC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

    cohort, flow = build_cohort_and_flow()
    imv_episodes, intub_df, niv_proc = extract_procedure_ventilation(cohort)
    chart_res = extract_chartevents_single_pass(cohort)
    lab_res = extract_labs_and_urine(cohort)
    states, features, features_storetime, code_status_lm, extra_audit = build_states_and_features(
        cohort, imv_episodes, intub_df, niv_proc, chart_res, lab_res
    )

    cohort_audit_df = summarize_cohorts_and_audit(states)

    cohort.to_parquet(OUT_PROC_DIR / "r1_cohort.parquet", index=False)
    states.to_parquet(OUT_PROC_DIR / "r1_landmark_states.parquet", index=False)
    features.to_parquet(OUT_PROC_DIR / "r1_rolling_features.parquet", index=False)
    features_storetime.to_parquet(OUT_PROC_DIR / "r1_rolling_features_storetime.parquet", index=False)
    code_status_lm.to_parquet(OUT_PROC_DIR / "r1_code_status_landmarks.parquet", index=False)
    imv_episodes.to_parquet(OUT_PROC_DIR / "r1_imv_episodes.parquet", index=False)

    cohort_audit_df.to_csv(OUT_RES_DIR / "r1_cohort_landmark_audit.csv", index=False)
    pd.DataFrame(extra_audit["lab_storetime_landmark_audit"]).to_csv(
        OUT_RES_DIR / "r1_lab_storetime_landmark_audit.csv", index=False
    )
    pd.DataFrame(extra_audit["bedside_storetime_landmark_audit"]).to_csv(
        OUT_RES_DIR / "r1_bedside_storetime_landmark_audit.csv", index=False
    )
    pd.DataFrame(extra_audit["bedside_delay_by_feature"]).to_csv(
        OUT_RES_DIR / "r1_bedside_turnaround_by_feature.csv", index=False
    )
    lab_res["lab_delay_audit"].to_csv(OUT_RES_DIR / "r1_lab_turnaround_by_feature.csv", index=False)

    prim = states[(states["r1_eligible"] == 1) & (states["is_unplanned_non_cvicu"] == 1)]
    era_table = (
        prim.groupby("anchor_year_group", sort=True)
        .agg(
            unique_patients=("case_id", "nunique"),
            eligible_assessments=("outcome_r1_6h", "size"),
            events_6h=("outcome_r1_6h", "sum"),
            events_6h_in_icu=("outcome_r1_6h_in_icu", "sum"),
            events_proc_confirmed=("outcome_proc_confirmed_6h", "sum"),
            events_gap1h=("outcome_r1_gap1h", "sum"),
        )
        .reset_index()
    )
    era_table["event_rate_pct"] = 100.0 * era_table["events_6h"] / era_table["eligible_assessments"]
    era_table.to_csv(OUT_RES_DIR / "r1_primary_era_distribution.csv", index=False)

    prim_all = states[states["is_unplanned_non_cvicu"] == 1]
    lm_flow_rows = []
    for lm in LANDMARKS:
        d = prim_all[prim_all["landmark_hours"] == lm]
        el_n = int((d["r1_eligible"] == 1).sum())
        lm_flow_rows.append({
            "landmark_hours": int(lm),
            "present_unplanned_non_cvicu": int(len(d)),
            "excluded_no_bedside_vital_before_lm": int((d["has_vital_before_lm"] == 0).sum()),
            "excluded_prior_imv_proc_or_chart": int(((d["has_vital_before_lm"] == 1) & (d["prior_any_imv"] == 1)).sum()),
            "excluded_prior_imv_chart_only_caught": int(((d["has_vital_before_lm"] == 1) & (d["prior_chart_only_imv"] == 1)).sum()),
            "r1_eligible": el_n,
            "events_6h": int(d["outcome_r1_6h"].sum()),
            "events_6h_in_icu": int(d["outcome_r1_6h_in_icu"].sum()),
            "event_rate_pct": float(100.0 * d.loc[d["r1_eligible"] == 1, "outcome_r1_6h"].mean()) if el_n else 0.0,
            "competing_death_6h": int(d["competing_death_6h"].sum()),
            "competing_death_in_icu_6h": int(d["competing_death_in_icu_6h"].sum()),
            "competing_death_post_icu_ward_6h": int(d["competing_death_post_icu_ward_6h"].sum()),
            "competing_discharge_6h": int(d["competing_discharge_6h"].sum()),
        })
    lm_flow_df = pd.DataFrame(lm_flow_rows)
    lm_flow_df.to_csv(OUT_RES_DIR / "r1_primary_landmark_flow.csv", index=False)

    summary = {
        "status": "PASS",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "flow": flow,
        **extra_audit,
        "primary_landmark_flow": lm_flow_rows,
        "primary_era_distribution": era_table.to_dict(orient="records"),
    }
    (OUT_RES_DIR / "r1_extract_and_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Step 46 DONE in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
