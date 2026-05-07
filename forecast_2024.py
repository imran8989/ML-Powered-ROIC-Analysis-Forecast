"""
forecast_2024.py
================
Generate 2024 forecasts using 2023 company features and the trained models.
Uses ml_dataset.csv (which contains 2023 data) as input.

Outputs:
  - forecasts_2024.csv  (per-company 2024 predictions from both models)
"""

import pickle
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

# ==============================================================================
# CONFIGURATION
# ==============================================================================

FEATURES = [
    "NOPAT_Margin",
    "Asset_Turnover",
    "NOPAT_Margin_Z",
    "Asset_Turnover_Z",
    "ROIC",
    "Economic_Spread",
    "KIBOR",
]

def main():
    print("#" * 70)
    print("#  PSX AI Quality Filter - 2024 Forecast Generation")
    print("#" * 70)

    # Load 2023 data (ml_dataset.csv has all years including 2023)
    df_full = pd.read_csv("ml_dataset.csv")
    df_2023 = df_full[df_full["Year"] == 2023].copy()
    print(f"\n  2023 company rows: {len(df_2023)}")

    # Drop rows with missing features
    df_2023 = df_2023.dropna(subset=FEATURES).reset_index(drop=True)
    print(f"  After dropping NaN features: {len(df_2023)}")

    # Load trained models
    print("\n  Loading trained models...")
    xgb_spread = XGBRegressor()
    xgb_spread.load_model("xgb_spread_model.json")
    xgb_roic = XGBRegressor()
    xgb_roic.load_model("xgb_roic_model.json")

    with open("rf_spread_model.pkl", "rb") as f:
        rf_spread = pickle.load(f)
    with open("rf_roic_model.pkl", "rb") as f:
        rf_roic = pickle.load(f)

    # ── 2024 KIBOR FORECAST (single economy-wide rate) ─────────────────
    # KIBOR is a macroeconomic variable, the SAME for all companies.
    # Forecast rationale for 2024 6-month KIBOR annual average:
    #   - SBP policy rate started 2024 at 22%, cut aggressively in H2:
    #     Jun -> 20.5%, Jul -> 19.5%, Sep -> 17.5%, Nov -> 15%, Dec -> 13%
    #   - Key driver: CPI inflation fell sharply from ~28% (2023) to ~4.5%
    #   - H1 2024 (Jan-May): no cuts, 6M KIBOR ~22.0%
    #   - H2 2024 (Jun-Dec): progressive easing, avg KIBOR ~16.0%
    #   - Full-year weighted average 6-month KIBOR was originally estimated at 17.5%.
    #   - Reduced by 20% relative (17.5% * 0.8) to 14.0% as per user request.
    KIBOR_2024 = 0.140  # 14.0% forecasted 6-month KIBOR for 2024
    print(f"  2024 KIBOR forecast: {KIBOR_2024:.1%} (reduced by 20% from 17.5%)")
    print(f"  (2023 actual was {df_2023['KIBOR'].iloc[0]:.1%})")

    df_2023["KIBOR"] = KIBOR_2024
    df_2023["Economic_Spread"] = df_2023["ROIC"] - KIBOR_2024

    # Generate 2024 forecasts
    print("  Generating 2024 forecasts...")
    X = df_2023[FEATURES].values

    forecasts = df_2023[["Ticker", "Company", "Sector", "Sub-Sector",
                          "ROIC", "KIBOR", "Economic_Spread"]].copy()
    forecasts["Forecast_Year"] = 2024
    forecasts["Current_Year"] = 2023

    # Spread predictions
    forecasts["Pred_Spread_XGB_2024"] = xgb_spread.predict(X)
    forecasts["Pred_Spread_RF_2024"] = rf_spread.predict(X)

    # ROIC predictions
    forecasts["Pred_ROIC_XGB_2024"] = xgb_roic.predict(X)
    forecasts["Pred_ROIC_RF_2024"] = rf_roic.predict(X)

    # Classification (using average of both models for robustness)
    forecasts["Avg_Pred_Spread_2024"] = (
        forecasts["Pred_Spread_XGB_2024"] + forecasts["Pred_Spread_RF_2024"]
    ) / 2
    forecasts["Classification_2024"] = np.where(
        forecasts["Avg_Pred_Spread_2024"] > 0, "Compounder", "Value Trap"
    )

    # Sustainability Score (average spread prediction)
    forecasts["Sustainability_Score_2024"] = forecasts["Avg_Pred_Spread_2024"]

    # Save
    forecasts.to_csv("forecasts_2024.csv", index=False)
    print(f"\n  Saved: forecasts_2024.csv ({len(forecasts)} companies)")

    # Summary
    comp = (forecasts["Classification_2024"] == "Compounder").sum()
    trap = (forecasts["Classification_2024"] == "Value Trap").sum()
    print(f"\n  2024 Forecast Summary:")
    print(f"    Compounders : {comp}")
    print(f"    Value Traps : {trap}")
    print(f"    Avg Predicted Spread: {forecasts['Avg_Pred_Spread_2024'].mean():.4f}")

    # Top 10 Compounders
    top = forecasts.nlargest(10, "Sustainability_Score_2024")
    print(f"\n  Top 10 Predicted Compounders for 2024:")
    for _, row in top.iterrows():
        print(f"    {row['Company']:45s}  Spread={row['Avg_Pred_Spread_2024']:.4f}")

    print()


if __name__ == "__main__":
    main()
