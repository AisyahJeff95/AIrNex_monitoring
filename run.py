"""Run AirNex trained Random Forest water-quality monitoring for an open-water coordinate + circular radius."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
import numpy as np

from airnex_features import (
    TARGET_COLS,
    TARGET_META,
    assess_reservoir_status,
    classify_pixel_risk,
)
from generate_sample_data import generate_training_excel
from sentinel_fetch import fetch_sentinel2_circle, simulate_sentinel2_circle
from train import train_models


def plot_report(scene: dict, preds: dict, risk_map: np.ndarray, status: dict, lat: float, lon: float, out_png: Path):
    bands = scene["bands"]
    water_mask = scene["water_mask"]
    circle_mask = scene["circle_mask"]
    minx, miny, maxx, maxy = scene["bounds_utm"]
    cx, cy = scene["center_utm"]
    r_m = scene["radius_m"]
    extent = [minx, maxx, miny, maxy]

    # Build brightness-stretched True-Colour RGB
    rgb = np.stack([bands["B4"], bands["B3"], bands["B2"]], axis=-1)
    rgb = np.clip(rgb * 3.5, 0.0, 1.0)
    rgb[~circle_mask] = 0.94

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4), dpi=220)
    fig.patch.set_facecolor("white")

    def add_circle(ax):
        ax.add_patch(Circle((cx, cy), r_m, fill=False, edgecolor="#111827", linewidth=1.4, linestyle="--"))
        ax.plot(cx, cy, marker="+", color="#EF4444", markersize=8, markeredgewidth=1.6)
        ax.set_xticks([])
        ax.set_yticks([])

    # Panel 1: True-Colour Sentinel-2 RGB
    axes[0].imshow(rgb, extent=extent, origin="upper")
    axes[0].set_title("Sentinel-2 True Colour (RGB)", fontsize=10, fontweight="bold")
    add_circle(axes[0])

    # Panel 2: Turbidity (NTU)
    turb_vis = np.where(water_mask, preds["turbidity_ntu"], np.nan)
    axes[1].imshow(rgb, extent=extent, origin="upper", alpha=0.35)
    im1 = axes[1].imshow(turb_vis, extent=extent, origin="upper", cmap="YlOrBr", vmin=0, vmax=max(60, np.nanpercentile(turb_vis, 98)))
    axes[1].set_title("Predicted Turbidity (NTU)", fontsize=10, fontweight="bold")
    add_circle(axes[1])
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    # Panel 3: Chlorophyll-a (ug/L)
    chla_vis = np.where(water_mask, preds["chl_a_ug_l"], np.nan)
    axes[2].imshow(rgb, extent=extent, origin="upper", alpha=0.35)
    im2 = axes[2].imshow(chla_vis, extent=extent, origin="upper", cmap="viridis", vmin=0, vmax=max(45, np.nanpercentile(chla_vis, 98)))
    axes[2].set_title("Predicted Chlorophyll-a (ug/L)", fontsize=10, fontweight="bold")
    add_circle(axes[2])
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    # Panel 4: Risk Zones
    risk_vis = np.where(water_mask, risk_map, np.nan)
    cmap_risk = ListedColormap(["#10B981", "#F59E0B", "#EF4444"])
    axes[3].imshow(rgb, extent=extent, origin="upper", alpha=0.35)
    im3 = axes[3].imshow(risk_vis, extent=extent, origin="upper", cmap=cmap_risk, vmin=0, vmax=2)
    axes[3].set_title(f"AirNex Risk Zones ({status['risk_level']})", fontsize=10, fontweight="bold")
    add_circle(axes[3])
    cbar = plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.03, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Normal", "Watch", "Critical"], fontsize=8)

    fig.suptitle(
        f"AirNex Reservoir Monitoring Report (Anya Tech)  |  Center: ({lat:.5f}, {lon:.5f})  |  "
        f"Radius: {r_m / 1000:.2f} km  |  Date: {scene['scene_date']}  |  {scene['source']}",
        fontsize=10.5,
        fontweight="bold",
        color="#1B365D",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=220, facecolor="white")
    plt.close(fig)


def run_monitoring(
    lat: float,
    lon: float,
    radius_m: float = 1000.0,
    days_back: int = 90,
    max_cloud_pct: float = 40.0,
    offline: bool = False,
):
    base_dir = Path(__file__).resolve().parent
    excel_path = base_dir / "training_v1" / "training_data.xlsx"
    model_dir = base_dir / "training_v1" / "models"
    model_path = model_dir / "rf_models.joblib"

    # Auto-generate sample training Excel & train if missing
    if not excel_path.exists():
        print("training_v1/training_data.xlsx not found; generating sample Malaysia reservoir dataset...")
        generate_training_excel(excel_path)
    if not model_path.exists():
        print("Trained model bundle not found; training Random Forest models first...")
        train_models(excel_path, model_dir)

    bundle = joblib.load(model_path)
    models = bundle["models"]
    feature_cols = bundle["feature_cols"]

    if offline:
        scene = simulate_sentinel2_circle(lat, lon, radius_m=radius_m)
    else:
        print(f"Querying Microsoft Planetary Computer for Sentinel-2 L2A around ({lat:.5f}, {lon:.5f}), radius={radius_m:.0f} m...")
        scene = fetch_sentinel2_circle(lat, lon, radius_m=radius_m, days_back=days_back, max_cloud_pct=max_cloud_pct)

    water_mask = scene["water_mask"]
    n_water = int(water_mask.sum())
    if n_water == 0:
        raise RuntimeError(
            "No cloud-free open-water pixels detected inside the circular area. "
            "Verify the midpoint coordinate is over open reservoir water or increase --days / --max-cloud."
        )

    # Assemble feature matrix only for valid open-water pixels
    feats = scene["features"]
    X_water = np.column_stack([feats[c][water_mask] for c in feature_cols])

    preds = {}
    stats = {}
    h, w = water_mask.shape
    for target in TARGET_COLS:
        y_hat = np.clip(models[target].predict(X_water), 0.0, None)
        arr = np.full((h, w), np.nan, dtype=np.float32)
        arr[water_mask] = y_hat
        preds[target] = arr
        stats[target] = {
            "mean": round(float(np.mean(y_hat)), 2),
            "median": round(float(np.median(y_hat)), 2),
            "p95": round(float(np.percentile(y_hat, 95)), 2),
            "min": round(float(np.min(y_hat)), 2),
            "max": round(float(np.max(y_hat)), 2),
            "unit": TARGET_META[target]["unit"],
        }

    risk_map = classify_pixel_risk(
        preds["turbidity_ntu"],
        preds["tss_mg_l"],
        preds["chl_a_ug_l"],
        preds["colour_tcu"],
    )
    status = assess_reservoir_status(stats)
    water_area_ha = round((n_water * (scene["pixel_size_m"] ** 2)) / 10000.0, 2)
    risk_counts = {
        "normal_pct": round(float((risk_map[water_mask] == 0).mean() * 100.0), 1),
        "watch_pct": round(float((risk_map[water_mask] == 1).mean() * 100.0), 1),
        "critical_pct": round(float((risk_map[water_mask] == 2).mean() * 100.0), 1),
    }

    tag = f"{lat:.4f}_{lon:.4f}_{scene['scene_date']}".replace("-", "")
    out_dir = base_dir / "outputs"
    out_png = out_dir / f"airnex_report_{tag}.png"
    out_json = out_dir / f"airnex_summary_{tag}.json"

    plot_report(scene, preds, risk_map, status, lat, lon, out_png)

    summary = {
        "system": "AirNex Water Quality Monitoring (Anya Tech)",
        "location": {"latitude": lat, "longitude": lon, "radius_m": radius_m},
        "satellite": {
            "source": scene["source"],
            "scene_id": scene["scene_id"],
            "scene_date": scene["scene_date"],
            "scene_cloud_pct": scene["scene_cloud_pct"],
            "local_clear_pct": scene["local_clear_pct"],
            "open_water_pixels": n_water,
            "open_water_area_ha": water_area_ha,
        },
        "predictions": stats,
        "risk_zone_breakdown": risk_counts,
        "status": status,
        "report_image": str(out_png),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print clean operational summary
    print("\n" + "=" * 74)
    print("AIRNEX RESERVOIR WATER QUALITY MONITORING REPORT (ANYA TECH)")
    print("=" * 74)
    print(f"Center Coordinate : ({lat:.5f}, {lon:.5f}) | Radius: {radius_m:.0f} m ({radius_m / 1000:.2f} km)")
    print(f"Satellite Source  : {scene['source']}")
    print(f"Scene ID / Date   : {scene['scene_id']} ({scene['scene_date']})")
    print(f"Cloud-Free Circle : {scene['local_clear_pct']:.1f}% | Open Water Area: {water_area_ha:.2f} ha ({n_water} pixels)")
    print("-" * 74)
    print(f"{'Parameter':<30} {'Mean':>8} {'Median':>8} {'95th Pct':>10} {'Unit':>6}")
    print("-" * 74)
    for t in TARGET_COLS:
        s = stats[t]
        print(f"{TARGET_META[t]['label']:<30} {s['mean']:8.2f} {s['median']:8.2f} {s['p95']:10.2f} {s['unit']:>6}")
    print("-" * 74)
    print(
        f"Risk Breakdown    : Normal {risk_counts['normal_pct']}% | "
        f"Watch {risk_counts['watch_pct']}% | Critical {risk_counts['critical_pct']}%"
    )
    print(f"Overall Status    : {status['risk_level']}")
    print(f"Recommendation    : {status['recommendation']}")
    print(f"Heatmap Saved     : {out_png}")
    print(f"Summary JSON      : {out_json}")
    print("=" * 74)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run AirNex Sentinel-2 Random Forest monitoring over a circular open-water area."
    )
    parser.add_argument("--lat", type=float, default=3.5785, help="Midpoint latitude (default: Sungai Selangor Dam)")
    parser.add_argument("--lon", type=float, default=101.7100, help="Midpoint longitude (default: Sungai Selangor Dam)")
    parser.add_argument("--radius", type=float, default=1000.0, help="Circular radius in meters (default: 1000 m = 1 km)")
    parser.add_argument("--days", type=int, default=90, help="Lookback window in days for cloud-free Sentinel-2 scenes")
    parser.add_argument("--max-cloud", type=float, default=40.0, help="Max scene cloud cover percentage")
    parser.add_argument("--offline", action="store_true", help="Use offline synthetic Sentinel-2 scene instead of live query")
    args = parser.parse_args()

    run_monitoring(
        lat=args.lat,
        lon=args.lon,
        radius_m=args.radius,
        days_back=args.days,
        max_cloud_pct=args.max_cloud,
        offline=args.offline,
    )
