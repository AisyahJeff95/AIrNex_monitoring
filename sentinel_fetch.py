"""Fetch real Sentinel-2 L2A bands over a circular reservoir AOI via Microsoft Planetary Computer."""

from datetime import datetime, timedelta, timezone
import numpy as np
from airnex_features import BAND_COLS, compute_indices_arrays

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
ASSET_MAP = {
    "B2": "B02",
    "B3": "B03",
    "B4": "B04",
    "B5": "B05",
    "B6": "B06",
    "B7": "B07",
    "B8": "B08",
    "B8A": "B8A",
    "B11": "B11",
    "B12": "B12",
}

# Sentinel-2 Scene Classification Layer (SCL) cloud/invalid classes to exclude
BAD_SCL_CLASSES = {0, 1, 3, 8, 9, 10}


def _utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def fetch_sentinel2_circle(
    lat: float,
    lon: float,
    radius_m: float = 1000.0,
    days_back: int = 90,
    max_cloud_pct: float = 40.0,
) -> dict:
    """Download windowed Sentinel-2 L2A bands (10 m grid) inside a circular buffer around (lat, lon)."""
    import planetary_computer
    import pyproj
    import pystac_client
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from shapely.geometry import Point, mapping
    from shapely.ops import transform as shp_transform

    utm_crs = f"EPSG:{_utm_epsg(lat, lon)}"
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True).transform
    to_wgs = pyproj.Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True).transform

    cx, cy = to_utm(lon, lat)
    circle_utm = Point(cx, cy).buffer(radius_m, resolution=64)
    circle_wgs = shp_transform(to_wgs, circle_utm)

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_back)
    time_range = f"{start_dt.strftime('%Y-%m-%d')}/{end_dt.strftime('%Y-%m-%d')}"

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        intersects=mapping(circle_wgs),
        datetime=time_range,
        query={"eo:cloud_cover": {"lt": max_cloud_pct}},
        max_items=25,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No Sentinel-2 L2A scenes found within {days_back} days (cloud < {max_cloud_pct}%). "
            "Try increasing --days or --max-cloud."
        )

    # Sort candidates by lowest scene cloud cover, then most recent date
    items.sort(key=lambda it: (it.properties.get("eo:cloud_cover", 100.0), -it.datetime.timestamp()))

    # Build target 10 m grid in UTM covering the circle bounding box
    res = 10.0
    minx = np.floor((cx - radius_m) / res) * res
    miny = np.floor((cy - radius_m) / res) * res
    maxx = np.ceil((cx + radius_m) / res) * res
    maxy = np.ceil((cy + radius_m) / res) * res
    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    dst_transform = rasterio.transform.from_origin(minx, maxy, res, res)

    # Exact circular mask on the 10 m grid
    xs = minx + (np.arange(width) + 0.5) * res
    ys = maxy - (np.arange(height) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)
    circle_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius_m ** 2)

    # Pick the best scene with lowest local cloud cover inside the circle
    chosen_item = None
    chosen_scl = None
    best_clear_frac = -1.0

    for item in items[:6]:
        scl_href = item.assets["SCL"].href
        scl_arr = np.zeros((height, width), dtype=np.uint8)
        with rasterio.open(scl_href) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=scl_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=utm_crs,
                resampling=Resampling.nearest,
            )
        clear_in_circle = circle_mask & (~np.isin(scl_arr, list(BAD_SCL_CLASSES)))
        clear_frac = float(clear_in_circle.sum()) / max(1, int(circle_mask.sum()))
        if clear_frac > best_clear_frac:
            best_clear_frac = clear_frac
            chosen_item = item
            chosen_scl = scl_arr
        if clear_frac >= 0.85:
            break

    if chosen_item is None or best_clear_frac < 0.05:
        raise RuntimeError(
            "Candidate Sentinel-2 scenes were cloud-covered over the 1 km circle. "
            "Try increasing --days or --max-cloud."
        )

    # Check Sentinel-2 Processing Baseline for +1000 BOA offset (baseline >= 04.00)
    baseline_str = str(chosen_item.properties.get("s2:processing_baseline", "03.00"))
    try:
        baseline_num = float(baseline_str)
    except ValueError:
        baseline_num = 3.0
    boa_offset = -1000.0 if baseline_num >= 4.0 else 0.0

    bands = {}
    for col, asset_key in ASSET_MAP.items():
        href = chosen_item.assets[asset_key].href
        dst_arr = np.zeros((height, width), dtype=np.float32)
        with rasterio.open(href) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=utm_crs,
                resampling=Resampling.bilinear,
            )
        # Convert DN to surface reflectance (0-1)
        refl = (dst_arr + boa_offset) / 10000.0
        bands[col] = np.clip(refl, 0.0001, 1.0)

    feats = compute_indices_arrays(bands)
    clear_mask = circle_mask & (~np.isin(chosen_scl, list(BAD_SCL_CLASSES)))
    # Open water pixels: SCL==6 (Water) OR positive NDWI & MNDWI
    water_mask = clear_mask & ((chosen_scl == 6) | ((feats["NDWI"] > 0.05) & (feats["MNDWI"] > 0.0)))

    return {
        "source": "Microsoft Planetary Computer (Real Sentinel-2 L2A)",
        "scene_id": chosen_item.id,
        "scene_date": chosen_item.datetime.strftime("%Y-%m-%d"),
        "scene_cloud_pct": round(float(chosen_item.properties.get("eo:cloud_cover", 0.0)), 2),
        "local_clear_pct": round(best_clear_frac * 100.0, 2),
        "crs": utm_crs,
        "pixel_size_m": res,
        "bounds_utm": (float(minx), float(miny), float(maxx), float(maxy)),
        "center_utm": (float(cx), float(cy)),
        "radius_m": float(radius_m),
        "circle_mask": circle_mask,
        "clear_mask": clear_mask,
        "water_mask": water_mask,
        "bands": bands,
        "features": feats,
    }


def simulate_sentinel2_circle(lat: float, lon: float, radius_m: float = 1000.0, seed: int = 7) -> dict:
    """Offline fallback: generate a realistic 10 m synthetic Sentinel-2 reservoir scene (1 km radius)."""
    rng = np.random.default_rng(seed)
    res = 10.0
    n = int(round((2 * radius_m) / res))
    coords = np.linspace(-radius_m + res / 2, radius_m - res / 2, n)
    xx, yy = np.meshgrid(coords, coords)
    circle_mask = (xx ** 2 + yy ** 2) <= (radius_m ** 2)

    # Create a reservoir body occupying ~60% of the 1 km circle with an inflow sediment/algal gradient
    water_shape = ((xx / (0.85 * radius_m)) ** 2 + ((yy + 0.1 * radius_m) / (0.65 * radius_m)) ** 2) <= 1.0
    water_mask = circle_mask & water_shape
    clear_mask = circle_mask.copy()

    # Spatial gradient: higher turbidity/algae near northern inflow arm (high yy)
    inflow_grad = np.clip((yy + radius_m) / (2 * radius_m), 0, 1)
    hotspot = np.exp(-(((xx - 0.25 * radius_m) ** 2 + (yy - 0.30 * radius_m) ** 2) / (2 * (0.28 * radius_m) ** 2)))
    turb = 10.0 + 35.0 * inflow_grad + 28.0 * hotspot + rng.normal(0, 1.5, size=(n, n))
    chla = 6.0 + 18.0 * inflow_grad + 22.0 * hotspot + rng.normal(0, 1.0, size=(n, n))
    colour = 10.0 + 24.0 * inflow_grad + 15.0 * hotspot + rng.normal(0, 1.0, size=(n, n))
    tss = turb * 1.5

    # Land background reflectance (green tropical forest)
    bands = {}
    land_vals = {"B2": 0.03, "B3": 0.06, "B4": 0.04, "B5": 0.09, "B6": 0.22, "B7": 0.28, "B8": 0.34, "B8A": 0.33, "B11": 0.16, "B12": 0.08}
    for col in BAND_COLS:
        bands[col] = np.full((n, n), land_vals[col], dtype=np.float32) + rng.normal(0, 0.005, size=(n, n)).astype(np.float32)

    w = water_mask
    bands["B2"][w] = np.clip(0.038 + 0.00045 * turb[w] - 0.00032 * colour[w], 0.005, 0.20)
    bands["B3"][w] = np.clip(0.044 + 0.00095 * turb[w] + 0.00035 * chla[w] + 0.00018 * colour[w], 0.008, 0.28)
    bands["B4"][w] = np.clip(0.022 + 0.00145 * turb[w] + 0.00015 * tss[w] - 0.00012 * chla[w], 0.005, 0.30)
    bands["B5"][w] = np.clip(0.020 + 0.00110 * turb[w] + 0.00135 * chla[w], 0.005, 0.32)
    bands["B6"][w] = np.clip(0.015 + 0.00075 * turb[w] + 0.00065 * chla[w], 0.004, 0.25)
    bands["B7"][w] = np.clip(0.013 + 0.00062 * turb[w] + 0.00050 * chla[w], 0.004, 0.22)
    bands["B8"][w] = np.clip(0.011 + 0.00058 * turb[w] + 0.00028 * chla[w], 0.003, 0.20)
    bands["B8A"][w] = np.clip(0.010 + 0.00050 * turb[w] + 0.00022 * chla[w], 0.003, 0.18)
    bands["B11"][w] = np.clip(0.007 + 0.00012 * turb[w], 0.002, 0.08)
    bands["B12"][w] = np.clip(0.005 + 0.00009 * turb[w], 0.001, 0.07)

    feats = compute_indices_arrays(bands)
    return {
        "source": "Offline Synthetic Sentinel-2 Demo Scene",
        "scene_id": "S2_OFFLINE_DEMO",
        "scene_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "scene_cloud_pct": 0.0,
        "local_clear_pct": 100.0,
        "crs": "LOCAL_METERS",
        "pixel_size_m": res,
        "bounds_utm": (-radius_m, -radius_m, radius_m, radius_m),
        "center_utm": (0.0, 0.0),
        "radius_m": float(radius_m),
        "circle_mask": circle_mask,
        "clear_mask": clear_mask,
        "water_mask": water_mask,
        "bands": bands,
        "features": feats,
    }
