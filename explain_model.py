"""
explain_model.py
================
Phase 3: Generate SHAP explanations for both XGBoost and Random Forest models.

Outputs:
  - shap_xgb_summary.png     (XGBoost SHAP summary plot)
  - shap_rf_summary.png      (Random Forest SHAP summary plot)
  - shap_explanations.csv    (per-company SHAP values)
"""

import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import shap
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

TARGET = "Target_Economic_Spread_t1"


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("#" * 70)
    print("#  PSX AI Quality Filter - SHAP Explanations")
    print("#" * 70)

    # Load data
    df = pd.read_csv(DATA_PATH)
    df_clean = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    X = df_clean[FEATURES]
    print(f"\nData loaded: {len(df_clean):,} rows, {len(FEATURES)} features")

    # ── Load Models ──────────────────────────────────────────────────────
    print("\nLoading models...")

    xgb_model = XGBRegressor()
    xgb_model.load_model("xgb_spread_model.json")

    with open("rf_spread_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    print("  XGBoost and Random Forest models loaded.")

    # ── XGBoost SHAP ─────────────────────────────────────────────────────
    print("\nComputing XGBoost SHAP values...")
    xgb_explainer = shap.TreeExplainer(xgb_model)
    xgb_shap_values = xgb_explainer.shap_values(X)

    # Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(xgb_shap_values, X, show=False, plot_size=(10, 6))
    plt.title("XGBoost - SHAP Feature Importance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("shap_xgb_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: shap_xgb_summary.png")

    # ── Random Forest SHAP ───────────────────────────────────────────────
    print("\nComputing Random Forest SHAP values...")
    rf_explainer = shap.TreeExplainer(rf_model)
    rf_shap_values = rf_explainer.shap_values(X)

    # Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(rf_shap_values, X, show=False, plot_size=(10, 6))
    plt.title("Random Forest - SHAP Feature Importance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("shap_rf_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: shap_rf_summary.png")

    # ── Per-Company SHAP Explanations CSV ────────────────────────────────
    print("\nBuilding per-company SHAP explanations...")

    # Use XGBoost SHAP for the explanations CSV (primary model)
    shap_df = pd.DataFrame(xgb_shap_values, columns=[f"SHAP_{f}" for f in FEATURES])
    shap_df["SHAP_base_value"] = xgb_explainer.expected_value

    # Combine with identifiers
    id_cols = ["Ticker", "Company", "Sector", "Year"]
    result = pd.concat([df_clean[id_cols].reset_index(drop=True), shap_df], axis=1)

    # Add predictions and actuals
    result["Actual_Spread"] = df_clean[TARGET].values
    result["Predicted_Spread"] = xgb_model.predict(X.values)
    result["Classification"] = np.where(
        result["Predicted_Spread"] > 0, "Compounder", "Value Trap"
    )

    # Add the top driver for each row
    shap_cols = [f"SHAP_{f}" for f in FEATURES]
    result["Top_Driver"] = result[shap_cols].apply(
        lambda row: FEATURES[np.argmax(np.abs(row.values))], axis=1
    )
    result["Top_Driver_Value"] = result[shap_cols].apply(
        lambda row: row.values[np.argmax(np.abs(row.values))], axis=1
    )

    result.to_csv("shap_explanations.csv", index=False)
    print(f"  Saved: shap_explanations.csv ({len(result):,} rows)")

    # ── Mean Absolute SHAP (global importance) ───────────────────────────
    print("\n  Global Feature Importance (Mean |SHAP|):")
    print("  " + "-" * 50)
    mean_shap = np.abs(xgb_shap_values).mean(axis=0)
    importance = sorted(zip(FEATURES, mean_shap), key=lambda x: -x[1])
    for feat, val in importance:
        bar = "#" * int(val * 100)
        print(f"    {feat:25s}  {val:.4f}  {bar}")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "#" * 70)
    print("#  SHAP ANALYSIS COMPLETE")
    print("#" * 70)
    print(f"  Files generated:")
    print(f"    - shap_xgb_summary.png")
    print(f"    - shap_rf_summary.png")
    print(f"    - shap_explanations.csv")
    print()


if __name__ == "__main__":
    main()
