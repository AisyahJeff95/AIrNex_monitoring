# AirNex Monitoring Prototype (Anya Tech)

Satellite-driven AI water quality monitoring prototype for open water reservoirs, impounding dams, and off-river storage (ORS) ponds using **Sentinel-2 L2A** imagery (Microsoft Planetary Computer STAC API — free, no API key required) calibrated with laboratory ground-truth data via **Random Forest**.

## Folder Structure
- `training_v1/training_data.xlsx` — Training dataset (`training_data` sheet + `data_dictionary` sheet). Replace with your real lab + Sentinel-2 match-up Excel at any time.
- `training_v1/models/` — Saved Random Forest models (`rf_models.joblib`) and 5-fold cross-validation metrics (`metrics.json`).
- `train.py` — Trains Random Forest regressors on `training_v1/training_data.xlsx`.
- `run.py` — Fetches real Sentinel-2 imagery over a circular open-water AOI (default `1000 m` = 1 km radius), masks clouds & land, predicts Turbidity, TSS, Chlorophyll-a, and Colour pixel-by-pixel, and saves a 4-panel heatmap + JSON report in `outputs/`.
- `outputs/` — Generated water-quality heatmaps (`.png`) and operational summaries (`.json`).

## Quick Start
```bash
cd /Users/drsitiaisyahjaafar/AIrNex_monitoring
source .venv/bin/activate

# 1. Train Random Forest on training_v1/training_data.xlsx
python train.py

# 2. Run on Sungai Selangor Dam (1 km radius, live Sentinel-2 from Planetary Computer)
python run.py --lat 3.5785 --lon 101.7100 --radius 1000

# 3. Run on another reservoir (e.g., Batu Dam, Selangor)
python run.py --lat 3.2745 --lon 101.6885 --radius 1000

# Optional: Offline demo mode (no internet required)
python run.py --lat 3.5785 --lon 101.7100 --radius 1000 --offline
```

Pollution levels we monitor:

| Column | Full Name & Unit | Plain-English Meaning | Type of Pollution It Signals |
| --- | --- | --- | --- |
| `turbidity_ntu` | Turbidity (`NTU`) | How cloudy or muddy the water looks | Sediment / muddy runoff (soil erosion, storms, land clearing) |
| `tss_mg_l` | Total Suspended Solids (`mg/L`) | Actual weight of floating solid particles (silt, clay, mud, debris) per litre of water | Physical sediment load (clogs intakes, raises alum/coagulant cost) |
| `chl_a_ug_l` | Chlorophyll-a (`µg/L` or `mg/m³`) | Amount of green algal pigment in the water | Algal bloom / nutrient pollution (fertiliser/sewage runoff; causes taste, odour, and toxin risks) |
| `cdom_a440_m1` | Coloured Dissolved Organic Matter (`m⁻¹` at 440 nm) | Tea-like brownish/yellow organic staining dissolved in water | Organic / peat / wastewater loading (degrades water colour and increases chlorine demand) |

Data Training:

SUMMARY OF INPUT & OUTPUT:

| Category | Column Name | Role in RF | Unit / Range | Source | What It Represents |
| --- | --- | --- | --- | --- | --- |
| Metadata | `sample_id`, `reservoir_name`, `latitude`, `longitude`, `sample_date` | Traceability (not RF feature) | ID / Text / WGS84 / `YYYY-MM-DD` | Field & Lab Log | Links each lab sample to its exact reservoir coordinate and satellite pass (±1–3 days) |
| Input (`X`) | `B2` | Feature 1 | Reflectance (`0–1`) | Sentinel-2 L2A (10 m) | Blue (490 nm) — sensitive to water colour / CDOM |
| Input (`X`) | `B3` | Feature 2 | Reflectance (`0–1`) | Sentinel-2 L2A (10 m) | Green (560 nm) — sediment & algae reflectance |
| Input (`X`) | `B4` | Feature 3 | Reflectance (`0–1`) | Sentinel-2 L2A (10 m) | Red (665 nm) — primary turbidity & TSS predictor |
| Input (`X`) | `B5` | Feature 4 | Reflectance (`0–1`) | Sentinel-2 L2A (20 m) | Red-Edge 1 (705 nm) — primary Chlorophyll-a predictor |
| Input (`X`) | `B6`, `B7` | Features 5–6 | Reflectance (`0–1`) | Sentinel-2 L2A (20 m) | Red-Edge 2–3 (740, 783 nm) — high-biomass algae & sediment |
| Input (`X`) | `B8`, `B8A` | Features 7–8 | Reflectance (`0–1`) | Sentinel-2 L2A (10/20 m) | NIR / Narrow NIR (842, 865 nm) — water masking & heavy TSS |
| Input (`X`) | `B11`, `B12` | Features 9–10 | Reflectance (`0–1`) | Sentinel-2 L2A (20 m) | SWIR 1–2 (1610, 2190 nm) — land/cloud/surface sheen separation |
| Input (`X` — Auto) | `NDWI`, `MNDWI` | Features 11–12 | Index (`-1 to 1`) | Auto-computed | Open-water confirmation `(B3-B8)/(B3+B8)` & `(B3-B11)/(B3+B11)` |
| Input (`X` — Auto) | `NDTI`, `NDCI` | Features 13–14 | Index (`-1 to 1`) | Auto-computed | Turbidity index `(B4-B3)/(B4+B3)` & Chlorophyll index `(B5-B4)/(B5+B4)` |
| Input (`X` — Auto) | `B4_B3`, `B5_B4`, `B3_B2` | Features 15–17 | Band Ratios | Auto-computed | Red/Green (TSS), Red-Edge/Red (Algae), Green/Blue (Colour/CDOM) |
| Output (`y`) | `turbidity_ntu` | Target 1 | NTU | Accredited Lab | Water turbidity (RF Regressor 1) |
| Output (`y`) | `tss_mg_l` | Target 2 | mg/L | Accredited Lab | Total Suspended Solids (RF Regressor 2) |
| Output (`y`) | `chl_a_ug_l` | Target 3 | µg/L (mg/m³) | Accredited Lab | Chlorophyll-a / algal bloom intensity (RF Regressor 3) |
| Output (`y`) | `colour_tcu` | Target 4 | TCU | Accredited Lab | Water colour / CDOM proxy (RF Regressor 4) |

INPUTS TAKEN FROM SENTINEL-2:

| Target Column | Unit | Why It Works with Sentinel-2 |
| --- | --- | --- |
| `turbidity_ntu` | NTU | Strong optical reflectance in Red (`B4`) & Green (`B3`) |
| `tss_mg_l` | mg/L | Directly correlates with suspended sediment reflectance (`B4`, `B8`) |
| `chl_a_ug_l` | µg/L (mg/m³) | Distinct absorption/peak in Red-Edge (`B5`) vs Red (`B4`) |
| `colour_tcu` | TCU (or CDOM) | Absorbs strongly in Blue (`B2`) vs Green (`B3`) |

ALL OF THE ABOVE NEED REFERENCE SOURCES!!

