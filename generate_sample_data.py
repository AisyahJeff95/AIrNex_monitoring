"""Generate a realistic sample Malaysia open-reservoir training Excel file in training_v1/."""

from pathlib import Path
import numpy as np
import pandas as pd
from airnex_features import BAND_COLS, INDEX_COLS, TARGET_COLS, compute_indices_df


RESERVOIRS = [
    ("Sungai Selangor Dam", 3.5785, 101.7100),
    ("Semenyih Dam", 3.0770, 101.8835),
    ("Batu Dam", 3.2745, 101.6885),
    ("Klang Gates Dam", 3.2355, 101.7510),
    ("Selangor ORS Pond A", 3.4120, 101.4520),
]


def generate_training_excel(output_path: Path, n_samples: int = 120, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    rows = []

    dates = pd.date_range("2024-01-05", "2026-06-25", periods=n_samples)

    for i in range(n_samples):
        res_name, base_lat, base_lon = RESERVOIRS[i % len(RESERVOIRS)]
        lat = round(base_lat + rng.uniform(-0.004, 0.004), 5)
        lon = round(base_lon + rng.uniform(-0.004, 0.004), 5)
        dt = dates[i].strftime("%Y-%m-%d")

        # Draw diverse water-quality regimes: clean (45%), moderate runoff (30%), turbid/algal event (25%)
        regime = rng.choice(["clean", "moderate", "event"], p=[0.45, 0.30, 0.25])
        if regime == "clean":
            turb = rng.uniform(2.0, 15.0)
            chla = rng.uniform(1.5, 12.0)
            colour = rng.uniform(4.0, 18.0)
        elif regime == "moderate":
            turb = rng.uniform(15.0, 42.0)
            chla = rng.uniform(10.0, 30.0)
            colour = rng.uniform(15.0, 40.0)
        else:
            turb = rng.uniform(35.0, 95.0)
            chla = rng.uniform(22.0, 68.0)
            colour = rng.uniform(30.0, 82.0)

        tss = max(1.0, turb * rng.uniform(1.35, 1.75) + rng.normal(0, 2.5))

        # Physically motivated Sentinel-2 L2A surface reflectance simulation (0-1 scale)
        # Clear water has low reflectance overall; sediment lifts B3/B4/B8; Chl-a lifts B5 vs B4; CDOM suppresses B2
        b2 = np.clip(0.038 + 0.00045 * turb - 0.00032 * colour + rng.normal(0, 0.0022), 0.005, 0.20)
        b3 = np.clip(0.044 + 0.00095 * turb + 0.00035 * chla + 0.00018 * colour + rng.normal(0, 0.0025), 0.008, 0.28)
        b4 = np.clip(0.022 + 0.00145 * turb + 0.00015 * tss - 0.00012 * chla + rng.normal(0, 0.0025), 0.005, 0.30)
        b5 = np.clip(0.020 + 0.00110 * turb + 0.00135 * chla + rng.normal(0, 0.0025), 0.005, 0.32)
        b6 = np.clip(0.015 + 0.00075 * turb + 0.00065 * chla + rng.normal(0, 0.0020), 0.004, 0.25)
        b7 = np.clip(0.013 + 0.00062 * turb + 0.00050 * chla + rng.normal(0, 0.0020), 0.004, 0.22)
        b8 = np.clip(0.011 + 0.00058 * turb + 0.00028 * chla + rng.normal(0, 0.0018), 0.003, 0.20)
        b8a = np.clip(0.010 + 0.00050 * turb + 0.00022 * chla + rng.normal(0, 0.0018), 0.003, 0.18)
        b11 = np.clip(0.007 + 0.00012 * turb + rng.normal(0, 0.0012), 0.002, 0.08)
        b12 = np.clip(0.005 + 0.00009 * turb + rng.normal(0, 0.0010), 0.001, 0.07)

        rows.append({
            "sample_id": f"MY_RES_{i + 1:03d}",
            "reservoir_name": res_name,
            "latitude": lat,
            "longitude": lon,
            "sample_date": dt,
            "B2": round(float(b2), 5),
            "B3": round(float(b3), 5),
            "B4": round(float(b4), 5),
            "B5": round(float(b5), 5),
            "B6": round(float(b6), 5),
            "B7": round(float(b7), 5),
            "B8": round(float(b8), 5),
            "B8A": round(float(b8a), 5),
            "B11": round(float(b11), 5),
            "B12": round(float(b12), 5),
            "turbidity_ntu": round(float(turb), 2),
            "tss_mg_l": round(float(tss), 2),
            "chl_a_ug_l": round(float(chla), 2),
            "colour_tcu": round(float(colour), 2),
        })

    df = pd.DataFrame(rows)
    df = compute_indices_df(df)
    for col in INDEX_COLS:
        df[col] = df[col].round(5)

    # Order columns cleanly: Metadata | Sentinel-2 Inputs | Engineered Indices | Lab Outputs
    ordered_cols = (
        ["sample_id", "reservoir_name", "latitude", "longitude", "sample_date"]
        + BAND_COLS
        + INDEX_COLS
        + TARGET_COLS
    )
    df = df[ordered_cols]

    # Build Data Dictionary sheet
    dict_rows = [
        ("sample_id", "Metadata", "ID", "Lab / Field log", "Unique water sample identifier"),
        ("reservoir_name", "Metadata", "Text", "Field log", "Open reservoir, dam, or ORS pond name"),
        ("latitude", "Metadata", "Degrees (WGS84)", "GPS", "Sampling point latitude"),
        ("longitude", "Metadata", "Degrees (WGS84)", "GPS", "Sampling point longitude"),
        ("sample_date", "Metadata", "YYYY-MM-DD", "Field log", "Date of grab sampling (matched +/-1-3 days to Sentinel-2)"),
        ("B2", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (10 m)", "Blue band (490 nm) - sensitive to CDOM / colour"),
        ("B3", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (10 m)", "Green band (560 nm) - sediment & algae reflectance"),
        ("B4", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (10 m)", "Red band (665 nm) - primary turbidity & TSS band"),
        ("B5", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (20 m)", "Red-Edge 1 (705 nm) - primary Chlorophyll-a band"),
        ("B6", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (20 m)", "Red-Edge 2 (740 nm) - high-biomass algae & sediment"),
        ("B7", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (20 m)", "Red-Edge 3 (783 nm) - dense turbidity response"),
        ("B8", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (10 m)", "NIR band (842 nm) - water/land mask & high TSS"),
        ("B8A", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (20 m)", "Narrow NIR (865 nm) - clean water absorption baseline"),
        ("B11", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (20 m)", "SWIR 1 (1610 nm) - cloud/glint/land separation"),
        ("B12", "Input (X)", "Reflectance (0-1)", "Sentinel-2 L2A (20 m)", "SWIR 2 (2190 nm) - atmospheric & surface sheen cue"),
        ("NDWI", "Input (X) - Auto", "Index (-1 to 1)", "Computed", "(B3 - B8) / (B3 + B8) - open water confirmation"),
        ("MNDWI", "Input (X) - Auto", "Index (-1 to 1)", "Computed", "(B3 - B11) / (B3 + B11) - water vs built/soil mask"),
        ("NDTI", "Input (X) - Auto", "Index (-1 to 1)", "Computed", "(B4 - B3) / (B4 + B3) - Normalized Difference Turbidity Index"),
        ("NDCI", "Input (X) - Auto", "Index (-1 to 1)", "Computed", "(B5 - B4) / (B5 + B4) - Normalized Difference Chlorophyll Index"),
        ("B4_B3", "Input (X) - Auto", "Ratio", "Computed", "B4 / B3 - Red/Green ratio for turbidity & TSS"),
        ("B5_B4", "Input (X) - Auto", "Ratio", "Computed", "B5 / B4 - Red-Edge/Red ratio for algal blooms"),
        ("B3_B2", "Input (X) - Auto", "Ratio", "Computed", "B3 / B2 - Green/Blue ratio for colour / CDOM"),
        ("turbidity_ntu", "Output (y)", "NTU", "Accredited Lab", "Target 1: Water turbidity"),
        ("tss_mg_l", "Output (y)", "mg/L", "Accredited Lab", "Target 2: Total Suspended Solids"),
        ("chl_a_ug_l", "Output (y)", "ug/L (mg/m3)", "Accredited Lab", "Target 3: Chlorophyll-a (algal bloom proxy)"),
        ("colour_tcu", "Output (y)", "TCU", "Accredited Lab", "Target 4: Apparent/true water colour (CDOM proxy)"),
    ]
    df_dict = pd.DataFrame(dict_rows, columns=["Column", "Role", "Unit", "Source", "Description"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="training_data", index=False)
        df_dict.to_excel(writer, sheet_name="data_dictionary", index=False)
        # Auto-fit column widths
        for sheet_name, frame in [("training_data", df), ("data_dictionary", df_dict)]:
            ws = writer.sheets[sheet_name]
            for idx, col in enumerate(frame.columns, start=1):
                max_len = max(len(str(col)), frame[col].astype(str).str.len().max())
                ws.column_dimensions[ws.cell(1, idx).column_letter].width = min(max_len + 3, 55)

    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "training_v1" / "training_data.xlsx"
    generate_training_excel(out)
    print(f"Generated sample training Excel: {out}")
