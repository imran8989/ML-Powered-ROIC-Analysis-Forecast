"""
train_model.py
==============
Phase 2: Train XGBoost and Random Forest models on the PSX dataset.
Uses Walk-Forward Validation (chronological backtesting) to prevent data leakage.
Predicts both Target_Economic_Spread_t1 and Target_ROIC_t1.

Outputs:
  - xgb_model.json          (trained XGBoost model)
  - rf_model.pkl             (trained Random Forest model)
  - predictions.csv          (all predictions + Sustainability Score)
  - walk_forward_results.csv (per-fold metrics for both models)
"""

import json
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DATA_PATH = "model_ready_data(clean).csv"

FEATURES = [
    "NOPAT_Margin",
    "Asset_Turnover",
    "NOPAT_Margin_Z",
    "Asset_Turnover_Z",
    "ROIC",
    "Economic_Spread",
    "KIBOR",
]

TARGETS = {
    "spread": "Target_Economic_Spread_t1",
    "roic":   "Target_ROIC_t1",
}

# Walk-Forward folds: (train_years, test_year)
WALK_FORWARD_FOLDS = [
    (list(range(2014, 2019)), 2019),   # Train 2014-2018, Test 2019
    (list(range(2014, 2020)), 2020),   # Train 2014-2019, Test 2020
    (list(range(2014, 2021)), 2021),   # Train 2014-2020, Test 2021
    (list(range(2014, 2022)), 2022),   # Train 2014-2021, Test 2022
]


# ==============================================================================
# MODEL DEFINITIONS
# ==============================================================================

def get_xgb_model():
    return XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

def get_rf_model():
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        min_samples_split=10,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )


# ==============================================================================
# WALK-FORWARD VALIDATION
# ==============================================================================

def walk_forward_validate(df, model_fn, model_name, target_col):
    """
    Run Walk-Forward Validation for a given model and target.
    Returns per-fold metrics and out-of-sample predictions.
    """
    print(f"\n  --- {model_name} | Target: {target_col} ---")

    all_preds = []
    fold_metrics = []

    for train_years, test_year in WALK_FORWARD_FOLDS:
        train_mask = df["Year"].isin(train_years)
        test_mask = df["Year"] == test_year

        df_train = df[train_mask].dropna(subset=FEATURES + [target_col])
        df_test = df[test_mask].dropna(subset=FEATURES + [target_col])

        if len(df_test) == 0:
            continue

        X_train = df_train[FEATURES].values
        y_train = df_train[target_col].values
        X_test = df_test[FEATURES].values
        y_test = df_test[target_col].values

        model = model_fn()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        fold_metrics.append({
            "Model": model_name,
            "Target": target_col,
            "Train": f"{min(train_years)}-{max(train_years)}",
            "Test": test_year,
            "N_train": len(df_train),
            "N_test": len(df_test),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        print(f"    Fold {test_year}: Train={len(df_train):,}, Test={len(df_test):,} "
              f"| MAE={mae:.4f} RMSE={rmse:.4f} R2={r2:.4f}")

        # Store predictions
        pred_df = df_test[["Ticker", "Company", "Sector", "Year"]].copy()
        pred_df[f"Actual_{target_col}"] = y_test
        pred_df[f"Pred_{target_col}_{model_name}"] = y_pred
        all_preds.append(pred_df)

    return fold_metrics, all_preds


# ==============================================================================
# TRAIN FINAL MODELS (on all available data)
# ==============================================================================

def train_final_model(df, model_fn, model_name, target_col):
    """Train on all data (2014-2022) for deployment."""
    df_clean = df.dropna(subset=FEATURES + [target_col])
    X = df_clean[FEATURES].values
    y = df_clean[target_col].values

    model = model_fn()
    model.fit(X, y)

    print(f"  Final {model_name} trained on {len(df_clean):,} rows for {target_col}")
    return model


# ==============================================================================
# SUSTAINABILITY SCORE
# ==============================================================================

def compute_sustainability_scores(predictions_df):
    """
    Classify companies as Compounders or Value Traps based on
    predicted Economic Spread.
    """
    # Use the XGBoost spread prediction as primary (can be changed to best model)
    spread_col = None
    for col in predictions_df.columns:
        if "Pred_Target_Economic_Spread_t1" in col and "XGBoost" in col:
            spread_col = col
            break

    if spread_col is None:
        # Fallback to any spread prediction column
        for col in predictions_df.columns:
            if "Pred_Target_Economic_Spread_t1" in col:
                spread_col = col
                break

    if spread_col is not None:
        predictions_df["Sustainability_Score"] = predictions_df[spread_col]
        predictions_df["Classification"] = np.where(
            predictions_df[spread_col] > 0, "Compounder", "Value Trap"
        )
    return predictions_df


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("#" * 70)
    print("#  PSX AI Quality Filter - Model Training")
    print("#" * 70)

    # Load data
    df = pd.read_csv(DATA_PATH)
    print(f"\nLoaded {DATA_PATH}: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"Years: {sorted(df['Year'].unique())}")

    # ── Walk-Forward Validation ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  WALK-FORWARD VALIDATION")
    print("=" * 70)

    all_metrics = []
    all_predictions = []

    models = [
        ("XGBoost", get_xgb_model),
        ("RandomForest", get_rf_model),
    ]

    for model_name, model_fn in models:
        for target_key, target_col in TARGETS.items():
            metrics, preds = walk_forward_validate(
                df, model_fn, model_name, target_col
            )
            all_metrics.extend(metrics)
            all_predictions.extend(preds)

    # Combine metrics
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv("walk_forward_results.csv", index=False)

    # Print summary
    print("\n" + "=" * 70)
    print("  WALK-FORWARD SUMMARY")
    print("=" * 70)

    summary = (
        metrics_df.groupby(["Model", "Target"])
        .agg({"MAE": "mean", "RMSE": "mean", "R2": "mean"})
        .round(4)
    )
    print(f"\n{summary.to_string()}")

    # ── Train Final Models ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  TRAINING FINAL MODELS (full data)")
    print("=" * 70)

    # XGBoost final models
    xgb_spread = train_final_model(df, get_xgb_model, "XGBoost", TARGETS["spread"])
    xgb_roic = train_final_model(df, get_xgb_model, "XGBoost", TARGETS["roic"])

    # Random Forest final models
    rf_spread = train_final_model(df, get_rf_model, "RandomForest", TARGETS["spread"])
    rf_roic = train_final_model(df, get_rf_model, "RandomForest", TARGETS["roic"])

    # Save models
    xgb_spread.save_model("xgb_spread_model.json")
    xgb_roic.save_model("xgb_roic_model.json")
    with open("rf_spread_model.pkl", "wb") as f:
        pickle.dump(rf_spread, f)
    with open("rf_roic_model.pkl", "wb") as f:
        pickle.dump(rf_roic, f)
    print("\n  Models saved: xgb_spread_model.json, xgb_roic_model.json, rf_spread_model.pkl, rf_roic_model.pkl")

    # ── Generate Full Predictions ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  GENERATING PREDICTIONS FOR ALL DATA")
    print("=" * 70)

    df_pred = df.dropna(subset=FEATURES).copy()
    X_all = df_pred[FEATURES].values

    df_pred["Pred_Spread_XGBoost"] = xgb_spread.predict(X_all)
    df_pred["Pred_Spread_RF"] = rf_spread.predict(X_all)
    df_pred["Pred_ROIC_XGBoost"] = xgb_roic.predict(X_all)
    df_pred["Pred_ROIC_RF"] = rf_roic.predict(X_all)

    # Sustainability Score & Classification
    df_pred["Sustainability_Score"] = df_pred["Pred_Spread_XGBoost"]
    df_pred["Classification"] = np.where(
        df_pred["Sustainability_Score"] > 0, "Compounder", "Value Trap"
    )

    df_pred.to_csv("predictions.csv", index=False)
    print(f"  Saved: predictions.csv ({len(df_pred):,} rows)")

    # Classification summary
    print("\n  Classification Summary:")
    class_summary = df_pred.groupby(["Year", "Classification"]).size().unstack(fill_value=0)
    print(class_summary.to_string())

    # ── Final Summary ────────────────────────────────────────────────────
    print("\n" + "#" * 70)
    print("#  TRAINING COMPLETE")
    print("#" * 70)

    # Find best model
    spread_summary = metrics_df[metrics_df["Target"] == TARGETS["spread"]]
    best = spread_summary.groupby("Model")["R2"].mean()
    best_model = best.idxmax()
    print(f"\n  Best model for Economic Spread: {best_model} (avg R2 = {best.max():.4f})")

    roic_summary = metrics_df[metrics_df["Target"] == TARGETS["roic"]]
    best_r = roic_summary.groupby("Model")["R2"].mean()
    best_roic_model = best_r.idxmax()
    print(f"  Best model for ROIC:            {best_roic_model} (avg R2 = {best_r.max():.4f})")

    total_comp = (df_pred["Classification"] == "Compounder").sum()
    total_trap = (df_pred["Classification"] == "Value Trap").sum()
    print(f"\n  Total Compounders : {total_comp:,}")
    print(f"  Total Value Traps: {total_trap:,}")
    print()


if __name__ == "__main__":
    main()
