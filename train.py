"""Train AirNex Random Forest water-quality models from training_v1/training_data.xlsx."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

from airnex_features import BAND_COLS, FEATURE_COLS, TARGET_COLS, compute_indices_df


def train_models(excel_path: Path, model_dir: Path, n_estimators: int = 300, random_state: int = 42) -> dict:
    if not excel_path.exists():
        raise FileNotFoundError(f"Training Excel not found: {excel_path}")

    df = pd.read_excel(excel_path, sheet_name="training_data")
    missing_bands = [c for c in BAND_COLS if c not in df.columns]
    missing_targets = [c for c in TARGET_COLS if c not in df.columns]
    if missing_bands:
        raise ValueError(f"Missing Sentinel-2 band columns in Excel: {missing_bands}")
    if missing_targets:
        raise ValueError(f"Missing lab target columns in Excel: {missing_targets}")

    # Recompute spectral indices to guarantee consistency even if user only supplied bands + lab targets
    df = compute_indices_df(df)
    df = df.dropna(subset=FEATURE_COLS + TARGET_COLS).reset_index(drop=True)

    X = df[FEATURE_COLS].values
    kf = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=random_state)

    models = {}
    metrics = {}

    print(f"Training AirNex Random Forest on {len(df)} samples ({len(FEATURE_COLS)} features)...")
    print("-" * 74)
    print(f"{'Target Parameter':<18} {'CV R2':>8} {'CV RMSE':>10} {'CV MAE':>10}  Top 3 Features")
    print("-" * 74)

    for target in TARGET_COLS:
        y = df[target].values
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=14,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
        y_cv = cross_val_predict(rf, X, y, cv=kf)
        r2 = float(r2_score(y, y_cv))
        rmse = float(np.sqrt(mean_squared_error(y, y_cv)))
        mae = float(mean_absolute_error(y, y_cv))

        rf.fit(X, y)
        models[target] = rf

        importances = sorted(
            zip(FEATURE_COLS, rf.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top3 = ", ".join(f"{k} ({v:.2f})" for k, v in importances[:3])
        metrics[target] = {
            "cv_r2": round(r2, 4),
            "cv_rmse": round(rmse, 4),
            "cv_mae": round(mae, 4),
            "top_features": [{"feature": k, "importance": round(float(v), 4)} for k, v in importances[:5]],
        }
        print(f"{target:<18} {r2:8.3f} {rmse:10.3f} {mae:10.3f}  {top3}")

    model_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "models": models,
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "n_train_samples": int(len(df)),
        "source_excel": str(excel_path),
    }
    model_path = model_dir / "rf_models.joblib"
    joblib.dump(bundle, model_path)

    metrics_path = model_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("-" * 74)
    print(f"Saved trained models : {model_path}")
    print(f"Saved CV metrics     : {metrics_path}")
    return metrics


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train AirNex Random Forest water-quality models.")
    parser.add_argument("--excel", type=Path, default=base_dir / "training_v1" / "training_data.xlsx")
    parser.add_argument("--out-dir", type=Path, default=base_dir / "training_v1" / "models")
    args = parser.parse_args()
    train_models(args.excel, args.out_dir)
