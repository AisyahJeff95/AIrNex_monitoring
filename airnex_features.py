"""Shared Sentinel-2 feature engineering and water-quality risk rules for AirNex (Anya Tech)."""

import numpy as np
import pandas as pd

BAND_COLS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
INDEX_COLS = ["NDWI", "MNDWI", "NDTI", "NDCI", "B4_B3", "B5_B4", "B3_B2"]
FEATURE_COLS = BAND_COLS + INDEX_COLS
TARGET_COLS = ["turbidity_ntu", "tss_mg_l", "chl_a_ug_l", "colour_tcu"]

TARGET_META = {
    "turbidity_ntu": {"label": "Turbidity", "unit": "NTU", "watch": 25.0, "critical": 50.0},
    "tss_mg_l": {"label": "Total Suspended Solids (TSS)", "unit": "mg/L", "watch": 40.0, "critical": 80.0},
    "chl_a_ug_l": {"label": "Chlorophyll-a (Algae)", "unit": "ug/L", "watch": 20.0, "critical": 40.0},
    "colour_tcu": {"label": "Water Colour (CDOM)", "unit": "TCU", "watch": 30.0, "critical": 60.0},
}


def compute_indices_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute water spectral indices from Sentinel-2 surface reflectance bands (0-1 scale)."""
    out = df.copy()
    eps = 1e-6
    b2 = out["B2"].astype(float)
    b3 = out["B3"].astype(float)
    b4 = out["B4"].astype(float)
    b5 = out["B5"].astype(float)
    b8 = out["B8"].astype(float)
    b11 = out["B11"].astype(float)

    out["NDWI"] = (b3 - b8) / (b3 + b8 + eps)
    out["MNDWI"] = (b3 - b11) / (b3 + b11 + eps)
    out["NDTI"] = (b4 - b3) / (b4 + b3 + eps)
    out["NDCI"] = (b5 - b4) / (b5 + b4 + eps)
    out["B4_B3"] = b4 / (b3 + eps)
    out["B5_B4"] = b5 / (b4 + eps)
    out["B3_B2"] = b3 / (b2 + eps)
    return out


def compute_indices_arrays(bands: dict) -> dict:
    """Compute spectral indices on 2D numpy arrays keyed by BAND_COLS."""
    eps = 1e-6
    b2, b3, b4 = bands["B2"], bands["B3"], bands["B4"]
    b5, b8, b11 = bands["B5"], bands["B8"], bands["B11"]
    feats = dict(bands)
    feats["NDWI"] = (b3 - b8) / (b3 + b8 + eps)
    feats["MNDWI"] = (b3 - b11) / (b3 + b11 + eps)
    feats["NDTI"] = (b4 - b3) / (b4 + b3 + eps)
    feats["NDCI"] = (b5 - b4) / (b5 + b4 + eps)
    feats["B4_B3"] = b4 / (b3 + eps)
    feats["B5_B4"] = b5 / (b4 + eps)
    feats["B3_B2"] = b3 / (b2 + eps)
    return feats


def classify_pixel_risk(turb: np.ndarray, tss: np.ndarray, chla: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """Return integer risk map: 0=Normal, 1=Watch, 2=Critical."""
    risk = np.zeros_like(turb, dtype=np.int8)
    watch_mask = (
        (turb >= TARGET_META["turbidity_ntu"]["watch"])
        | (tss >= TARGET_META["tss_mg_l"]["watch"])
        | (chla >= TARGET_META["chl_a_ug_l"]["watch"])
        | (colour >= TARGET_META["colour_tcu"]["watch"])
    )
    crit_mask = (
        (turb >= TARGET_META["turbidity_ntu"]["critical"])
        | (tss >= TARGET_META["tss_mg_l"]["critical"])
        | (chla >= TARGET_META["chl_a_ug_l"]["critical"])
        | (colour >= TARGET_META["colour_tcu"]["critical"])
    )
    risk[watch_mask] = 1
    risk[crit_mask] = 2
    return risk


def assess_reservoir_status(stats: dict) -> dict:
    """Determine overall operational status and actionable advice from p95/mean predictions."""
    turb_p95 = stats["turbidity_ntu"]["p95"]
    tss_p95 = stats["tss_mg_l"]["p95"]
    chla_p95 = stats["chl_a_ug_l"]["p95"]
    col_p95 = stats["colour_tcu"]["p95"]

    triggers = []
    level = "Normal"

    if turb_p95 >= 50 or tss_p95 >= 80:
        level = "Critical"
        triggers.append("Severe turbidity/sediment plume detected")
    elif turb_p95 >= 25 or tss_p95 >= 40:
        level = "Watch"
        triggers.append("Elevated turbidity/suspended solids")

    if chla_p95 >= 40:
        level = "Critical"
        triggers.append("High algal bloom intensity (Chlorophyll-a)")
    elif chla_p95 >= 20:
        if level != "Critical":
            level = "Watch"
        triggers.append("Early algal growth detected")

    if col_p95 >= 60:
        level = "Critical"
        triggers.append("High organic water colour (CDOM)")
    elif col_p95 >= 30:
        if level != "Critical":
            level = "Watch"
        triggers.append("Elevated organic water colour")

    if level == "Critical":
        action = (
            "PRE-INTAKE ALERT: Increase coagulant dosing readiness, consider switching intake withdrawal depth "
            "or activating off-river storage (ORS) diversion, and dispatch field team to verify hotspots."
        )
    elif level == "Watch":
        action = (
            "WATCH ADVISORY: Monitor next Sentinel-2 overpass closely, schedule targeted grab sampling at flagged "
            "hotspot coordinates, and check upstream catchment runoff."
        )
    else:
        action = "NORMAL: Raw-water optical indicators within acceptable range; continue routine monitoring."

    return {"risk_level": level, "triggers": triggers, "recommendation": action}
