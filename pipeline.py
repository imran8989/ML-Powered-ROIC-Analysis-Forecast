"""
pipeline.py
===========
Unified data pipeline for the PSX AI Quality Filter project.
Transforms raw SBP Balance Sheet Analysis Excel data into a
machine-learning-ready panel dataset.

Stages
------
1. Load & Filter   - read Excel, keep only individual companies (6-digit codes)
2. Pivot           - reshape to one row per (Ticker, Year)
3. Feature Eng.    - ROIC Tree: NOPAT, Invested Capital, ROIC, decomposition
4. Sector Z-Scores - within-sector, within-year normalisation
5. KIBOR & Spread  - merge macro data, compute Economic Spread, shift targets
6. Export          - save ml_dataset.csv and model_ready_data(clean).csv

Data: SBP Balance Sheet Analysis of Non-Financial Companies (2014-2023)
"""

import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

INPUT_FILE = "(Original Dataset)SBP companies data2005-23.xlsx"
SHEET_NAME = "2014-23"
OUTPUT_FULL = "ml_dataset.csv"
OUTPUT_READY = "model_ready_data(clean).csv"

YEAR_COLS = [str(y) for y in range(2014, 2024)]  # '2014' .. '2023'

# Exact Item Name strings from the SBP spreadsheet -> clean column names
ITEM_MAP = {
    "    1. Sales":                                         "Sales",
    "    6. EBIT (F3-F4+F5)":                              "EBIT",
    "    9. Tax expenses":                                  "Tax",
    " Total Assets (A+B) / Equity & Liabilities (C+D+E)":  "Total_Assets",
    "B. Current Assets (B1+B2+B3+B4+B5+B6)":               "Current_Assets",
    "E. Current Liabilities (E1+E2+E3+E4)":                "Current_Liabilities",
    "    1. Long term borrowings":                          "LT_Borrowings",
    "    2. Short term borrowings":                         "ST_Borrowings",
}

# Pakistan statutory corporate tax rate (used when effective rate is unreliable)
STATUTORY_TAX_RATE = 0.29

# 6-month KIBOR yearly averages (decimal), sourced from SBP historical data
KIBOR_LOOKUP = {
    2014: 0.1010,
    2015: 0.0710,
    2016: 0.0639,
    2017: 0.0610,
    2018: 0.0771,
    2019: 0.1262,
    2020: 0.0820,
    2021: 0.0777,
    2022: 0.1420,
    2023: 0.2150,
}


# ==============================================================================
# STAGE 1: LOAD & FILTER
# ==============================================================================

def stage_1_load_and_filter():
    """Read Excel and drop aggregate sector rows."""
    print("=" * 70)
    print("  STAGE 1: Load & Filter")
    print("=" * 70)

    df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME, engine="openpyxl")
    print(f"  Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Keep only rows with 6-digit company codes (drop 3-digit aggregate sectors)
    is_company = df["Sector/Organization Name"].astype(str).str.match(r"^\d{6}\s*-")
    n_total = df["Sector/Organization Name"].nunique()
    df = df[is_company].copy()
    n_companies = df["Sector/Organization Name"].nunique()
    print(f"  Filtered: {n_total} unique names -> {n_companies} individual companies")

    # Keep only the 8 financial items we need
    df = df[df["Item Name"].isin(ITEM_MAP.keys())].copy()
    print(f"  Kept {len(ITEM_MAP)} financial items ({df.shape[0]:,} data rows)")

    return df


# ==============================================================================
# STAGE 2: PIVOT TO PANEL FORMAT
# ==============================================================================

def stage_2_pivot(df):
    """Melt years into long format, then pivot items into columns."""
    print("\n" + "=" * 70)
    print("  STAGE 2: Pivot to Panel Format")
    print("=" * 70)

    # Extract ticker code and company name
    df["Ticker"] = df["Sector/Organization Name"].str.extract(r"^(\d{6})", expand=False)
    df["Company"] = df["Sector/Organization Name"].str.replace(
        r"^\d{6}\s*-\s*", "", regex=True
    )
    df["Item"] = df["Item Name"].map(ITEM_MAP)

    id_cols = ["Ticker", "Company", "Sector", "Sub-Sector", "Item"]

    # Melt: wide years -> long
    melted = df.melt(
        id_vars=id_cols,
        value_vars=[c for c in YEAR_COLS if c in df.columns],
        var_name="Year",
        value_name="Value",
    )
    melted["Year"] = melted["Year"].astype(int)

    # Pivot: items as rows -> items as columns
    pivoted = melted.pivot_table(
        index=["Ticker", "Company", "Sector", "Sub-Sector", "Year"],
        columns="Item",
        values="Value",
        aggfunc="first",
    ).reset_index()

    pivoted.columns.name = None
    print(f"  Panel shape: {pivoted.shape[0]:,} rows x {pivoted.shape[1]} columns")
    print(f"  Tickers: {pivoted['Ticker'].nunique()}, Years: {pivoted['Year'].min()}-{pivoted['Year'].max()}")

    return pivoted


# ==============================================================================
# STAGE 3: ROIC TREE FEATURE ENGINEERING
# ==============================================================================

def stage_3_engineer_features(df):
    """
    Compute the ROIC Decomposition Tree:
        NOPAT         = EBIT * (1 - Effective Tax Rate)
        Invested Cap. = Total Assets - NIBCL
        ROIC          = NOPAT / Invested Capital
        NOPAT Margin  = NOPAT / Sales
        Asset Turnover= Sales / Total Assets
    """
    print("\n" + "=" * 70)
    print("  STAGE 3: ROIC Tree Feature Engineering")
    print("=" * 70)

    # Total Debt (interest-bearing only)
    df["Total_Debt"] = df["LT_Borrowings"].fillna(0) + df["ST_Borrowings"].fillna(0)

    # Effective tax rate (bounded 0-1; use statutory rate when EBIT <= 0)
    df["Effective_Tax_Rate"] = np.where(
        df["EBIT"] > 0,
        (df["Tax"] / df["EBIT"]).clip(0, 1),
        STATUTORY_TAX_RATE,
    )

    # NOPAT
    df["NOPAT"] = df["EBIT"] * (1 - df["Effective_Tax_Rate"])

    # Non-Interest-Bearing Current Liabilities & Invested Capital
    df["NIBCL"] = df["Current_Liabilities"].fillna(0) - df["ST_Borrowings"].fillna(0)
    df["Invested_Capital"] = df["Total_Assets"] - df["NIBCL"]

    # ROIC
    df["ROIC"] = np.where(
        df["Invested_Capital"].abs() > 0,
        df["NOPAT"] / df["Invested_Capital"],
        np.nan,
    )

    # ROIC Decomposition
    df["NOPAT_Margin"] = np.where(
        df["Sales"].abs() > 0,
        df["NOPAT"] / df["Sales"],
        np.nan,
    )
    df["Asset_Turnover"] = np.where(
        df["Total_Assets"].abs() > 0,
        df["Sales"] / df["Total_Assets"],
        np.nan,
    )

    # Sanity check
    check = df.dropna(subset=["NOPAT_Margin", "Asset_Turnover", "ROIC"])
    if len(check) > 0:
        reconstructed = check["NOPAT_Margin"] * check["Asset_Turnover"]
        max_err = (check["ROIC"] - reconstructed).abs().max()
        print(f"  Max ROIC decomposition error: {max_err:.2e}")

    print(f"  ROIC computed for {df['ROIC'].notna().sum():,} / {len(df):,} rows")

    return df


# ==============================================================================
# STAGE 4: SECTOR Z-SCORES
# ==============================================================================

def stage_4_sector_z_scores(df):
    """Within-sector, within-year Z-scores for NOPAT Margin and Asset Turnover."""
    print("\n" + "=" * 70)
    print("  STAGE 4: Sector-Normalised Z-Scores")
    print("=" * 70)

    for raw_col, z_col in [
        ("NOPAT_Margin", "NOPAT_Margin_Z"),
        ("Asset_Turnover", "Asset_Turnover_Z"),
    ]:
        df[z_col] = (
            df.groupby(["Sector", "Year"])[raw_col]
              .transform(lambda x: stats.zscore(x, nan_policy="omit")
                         if x.notna().sum() >= 2 else np.nan)
        )

    n_valid = df["NOPAT_Margin_Z"].notna().sum()
    print(f"  Z-scores computed for {n_valid:,} / {len(df):,} observations")

    return df


# ==============================================================================
# STAGE 5: KIBOR MERGE & TARGET CREATION
# ==============================================================================

def stage_5_kibor_and_targets(df):
    """
    Merge KIBOR, compute Economic Spread, create t+1 shifted targets.
    """
    print("\n" + "=" * 70)
    print("  STAGE 5: KIBOR Merge & Target Creation")
    print("=" * 70)

    # Map KIBOR by year
    df["KIBOR"] = df["Year"].map(KIBOR_LOOKUP)
    print(f"  KIBOR mapped for years: {sorted(KIBOR_LOOKUP.keys())}")

    # Economic Spread = ROIC - KIBOR (current year value creation)
    df["Economic_Spread"] = df["ROIC"] - df["KIBOR"]

    # Sort by Ticker, Year before shifting
    df = df.sort_values(["Ticker", "Year"]).reset_index(drop=True)

    # Target 1: next year's Economic Spread (grouped by Ticker)
    df["Target_Economic_Spread_t1"] = (
        df.groupby("Ticker")["Economic_Spread"].shift(-1)
    )

    # Target 2: next year's raw ROIC (grouped by Ticker)
    df["Target_ROIC_t1"] = (
        df.groupby("Ticker")["ROIC"].shift(-1)
    )

    n_spread = df["Target_Economic_Spread_t1"].notna().sum()
    n_roic = df["Target_ROIC_t1"].notna().sum()
    print(f"  Target_Economic_Spread_t1: {n_spread:,} valid rows")
    print(f"  Target_ROIC_t1:            {n_roic:,} valid rows")

    # Show sample
    sample = df[["Ticker", "Year", "ROIC", "KIBOR", "Economic_Spread",
                  "Target_Economic_Spread_t1"]].head(10)
    print(f"\n  Sample:\n{sample.to_string(index=False)}")

    return df


# ==============================================================================
# STAGE 6: EXPORT
# ==============================================================================

def stage_6_export(df):
    """Save full dataset and filtered model-ready dataset."""
    print("\n" + "=" * 70)
    print("  STAGE 6: Export")
    print("=" * 70)

    # Column ordering
    id_cols = ["Ticker", "Company", "Sector", "Sub-Sector", "Year"]
    raw_financial = [
        "Sales", "EBIT", "Tax", "Total_Assets",
        "Current_Assets", "Current_Liabilities",
        "LT_Borrowings", "ST_Borrowings", "Total_Debt",
    ]
    derived = [
        "Effective_Tax_Rate", "NOPAT", "NIBCL", "Invested_Capital",
        "ROIC", "NOPAT_Margin", "Asset_Turnover",
    ]
    z_scores = ["NOPAT_Margin_Z", "Asset_Turnover_Z"]
    targets = [
        "KIBOR", "Economic_Spread",
        "Target_Economic_Spread_t1", "Target_ROIC_t1",
    ]
    col_order = [c for c in id_cols + raw_financial + derived + z_scores + targets
                 if c in df.columns]
    df = df[col_order]

    # --- Save full dataset ---
    df.to_csv(OUTPUT_FULL, index=False)
    print(f"  Saved: {OUTPUT_FULL}")
    print(f"    Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # --- Save model-ready dataset (drop NaN targets) ---
    df_ready = df.dropna(subset=["Target_Economic_Spread_t1"]).reset_index(drop=True)
    df_ready.to_csv(OUTPUT_READY, index=False)
    print(f"\n  Saved: {OUTPUT_READY}")
    print(f"    Shape: {df_ready.shape[0]:,} rows x {df_ready.shape[1]} columns")
    print(f"    Years remaining: {sorted(df_ready['Year'].unique())}")

    return df, df_ready


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("\n" + "#" * 70)
    print("#  PSX AI Quality Filter - Data Pipeline")
    print("#" * 70 + "\n")

    df = stage_1_load_and_filter()
    df = stage_2_pivot(df)
    df = stage_3_engineer_features(df)
    df = stage_4_sector_z_scores(df)
    df = stage_5_kibor_and_targets(df)
    df_full, df_ready = stage_6_export(df)

    # --- Summary ---
    print("\n" + "#" * 70)
    print("#  PIPELINE COMPLETE")
    print("#" * 70)
    print(f"  Tickers        : {df_ready['Ticker'].nunique():,}")
    print(f"  Sectors        : {df_ready['Sector'].nunique()}")
    print(f"  Year range     : {df_ready['Year'].min()} - {df_ready['Year'].max()}")
    print(f"  Total rows     : {df_ready.shape[0]:,}")
    print(f"  Features       : {df_ready.shape[1]} columns")
    print()
    print("  Key statistics:")
    for col in ["ROIC", "Economic_Spread", "Target_Economic_Spread_t1", "Target_ROIC_t1"]:
        vals = df_ready[col].dropna()
        print(f"    {col:35s}  mean={vals.mean():.4f}  std={vals.std():.4f}  n={len(vals):,}")
    print()


if __name__ == "__main__":
    main()
