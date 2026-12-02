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
