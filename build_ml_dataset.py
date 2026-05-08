"""
build_ml_dataset.py
====================
Reads the '2014-23' sheet from the SBP Balance Sheet Analysis Excel file
and constructs a machine-learning-ready panel dataset for predicting
Economic Spread (ROIC - KIBOR).

Pipeline
--------
1. Load & filter   - keep only individual companies (6-digit codes)
2. Pivot           - one row per (Ticker, Year)
3. Feature eng.    - ROIC Tree: NOPAT Margin, Asset Turnover, Invested Capital, ROIC
4. Target var.     - Economic_Spread placeholder (ROIC - KIBOR, KIBOR merged later)
5. Sector Z-scores - Sector-normalised NOPAT Margin & Asset Turnover
6. Target shift    - shift target back by one year (t+1) to prevent look-ahead bias

Author : AI Analysis Project
Data   : SBP Balance Sheet Analysis of Non-Financial Companies (2014-2023)
"""

import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

# -- Configuration ------------------------------------------------------------
INPUT_FILE  = "(Original Dataset)SBP companies data2005-23.xlsx"
SHEET_NAME  = "2014-23"
OUTPUT_FILE = "ml_dataset.csv"
YEAR_COLS   = [str(y) for y in range(2014, 2024)]          # '2014' to '2023'

# Exact Item Name strings from the SBP spreadsheet
ITEM_MAP = {
    "    6. EBIT (F3-F4+F5)"                              : "EBIT",
    "    9. Tax expenses"                                  : "Tax",
    "    1. Sales"                                         : "Sales",
    " Total Assets (A+B) / Equity & Liabilities (C+D+E)"  : "Total_Assets",
    "B. Current Assets (B1+B2+B3+B4+B5+B6)"               : "Current_Assets",
    "E. Current Liabilities (E1+E2+E3+E4)"                : "Current_Liabilities",
    "    1. Long term borrowings"                          : "LT_Borrowings",
    "    2. Short term borrowings"                         : "ST_Borrowings",
}

# We define Total Debt = Long-term borrowings + Short-term borrowings
# (interest-bearing debt only, excluding trade payables & other liabilities)

# Assumed marginal tax rate for NOPAT calculation when effective rate is
# unreliable (negative EBIT edge-cases). Set to Pakistan's corporate rate.
STATUTORY_TAX_RATE = 0.29


# -- 1. Load & Filter ---------------------------------------------------------
def load_and_filter(path: str, sheet: str) -> pd.DataFrame:
    """Read the Excel sheet and drop aggregate sector rows."""
    print(f"[1/6] Loading '{sheet}' from '{path}' ...")
    df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")

    # Only keep rows whose Sector/Organization Name starts with a 6-digit code
    # (individual companies). Aggregate sectors have 3-digit codes (703, 704, etc).
    is_company = df["Sector/Organization Name"].astype(str).str.match(r"^\d{6}\s*-")
    n_before = df["Sector/Organization Name"].nunique()
    df = df[is_company].copy()
    n_after = df["Sector/Organization Name"].nunique()
    print(f"       Filtered: {n_before} unique names -> {n_after} individual companies")

    # Only keep the financial items we need
    df = df[df["Item Name"].isin(ITEM_MAP.keys())].copy()
    print(f"       Kept {len(ITEM_MAP)} financial items ({df.shape[0]:,} rows)")
    return df


# -- 2. Pivot to (Ticker x Year) ----------------------------------------------
def pivot_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Melt the year columns into long format, then pivot so each row
    is one (Ticker, Year) observation with one column per financial item.
    """
    print("[2/6] Pivoting data ...")

    # Extract the numeric ticker code from 'Sector/Organization Name'
    df["Ticker"] = df["Sector/Organization Name"].str.extract(r"^(\d{6})", expand=False)
    df["Company"] = df["Sector/Organization Name"].str.replace(
        r"^\d{6}\s*-\s*", "", regex=True
    )
    df["Item"] = df["Item Name"].map(ITEM_MAP)

    # Preserve Sector & Sub-Sector for later grouping
    id_cols = ["Ticker", "Company", "Sector", "Sub-Sector", "Item"]

    # Melt year columns into long format
    melted = df.melt(
        id_vars=id_cols,
        value_vars=[c for c in YEAR_COLS if c in df.columns],
        var_name="Year",
        value_name="Value",
    )
    melted["Year"] = melted["Year"].astype(int)

    # Pivot items into columns
    pivoted = melted.pivot_table(
        index=["Ticker", "Company", "Sector", "Sub-Sector", "Year"],
        columns="Item",
        values="Value",
        aggfunc="first",
    ).reset_index()

    pivoted.columns.name = None
    print(f"       Result shape: {pivoted.shape}")
    return pivoted


# -- 3. Feature Engineering: ROIC Tree ----------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the ROIC Decomposition Tree:

        NOPAT         = EBIT * (1 - Effective Tax Rate)
        Invested Cap. = Total Assets - (Current Liab. - ST Borrowings)
                      = Total Assets - Non-Interest-Bearing Current Liab.
        ROIC          = NOPAT / Invested Capital

    Decomposed as:
        NOPAT Margin  = NOPAT / Sales
        Asset_Turnover = Sales / Total_Assets   (traditional formula)
        ROIC ~ NOPAT_Margin * (Total_Assets / Invested_Capital) * Asset_Turnover
    """
    print("[3/6] Engineering ROIC Tree features ...")

    # -- Total Debt (interest-bearing) --
    df["Total_Debt"] = df["LT_Borrowings"].fillna(0) + df["ST_Borrowings"].fillna(0)

    # -- Effective tax rate (bounded) --
    # Use statutory rate when EBIT <= 0 (effective rate is meaningless)
    df["Effective_Tax_Rate"] = np.where(
        df["EBIT"] > 0,
        (df["Tax"] / df["EBIT"]).clip(0, 1),         # bound between 0% and 100%
        STATUTORY_TAX_RATE,
    )

    # -- NOPAT --
    df["NOPAT"] = df["EBIT"] * (1 - df["Effective_Tax_Rate"])

    # -- Invested Capital --
    # Invested Capital = Total Assets - Non-interest-bearing current liabilities
    # NIBCL = Current Liabilities - Short-term borrowings
    df["NIBCL"] = df["Current_Liabilities"].fillna(0) - df["ST_Borrowings"].fillna(0)
    df["Invested_Capital"] = df["Total_Assets"] - df["NIBCL"]

    # -- ROIC --
    df["ROIC"] = np.where(
        df["Invested_Capital"].abs() > 0,
        df["NOPAT"] / df["Invested_Capital"],
        np.nan,
    )

    # -- ROIC Decomposition --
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

    # Sanity check: ROIC ~ NOPAT_Margin * Asset_Turnover
    check = df.dropna(subset=["NOPAT_Margin", "Asset_Turnover", "ROIC"])
    reconstructed = check["NOPAT_Margin"] * check["Asset_Turnover"]
    max_err = (check["ROIC"] - reconstructed).abs().max()
    print(f"       Max ROIC decomposition error: {max_err:.2e}")

    return df


# -- 4. Target Variable -------------------------------------------------------
def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the Economic Spread target = ROIC - KIBOR.
    KIBOR will be merged from a separate CSV later; for now we store ROIC
    and leave a KIBOR placeholder column (NaN).
    """
    print("[4/6] Creating target variable (Economic Spread = ROIC - KIBOR) ...")
    df["KIBOR"] = np.nan                         # placeholder -- merge later
    df["Economic_Spread"] = df["ROIC"] - df["KIBOR"]   # will be NaN until KIBOR merged
    print("       KIBOR column added as NaN placeholder -- merge your KIBOR CSV later")
    return df


# -- 5. Sector-Normalised Z-Scores --------------------------------------------
def sector_z_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute within-sector Z-scores for NOPAT Margin and Asset Turnover,
    grouped by (Sector, Year) so the normalisation is cross-sectional
    within each year-sector cohort.
    """
    print("[5/6] Computing sector-normalised Z-scores ...")

    for raw_col, z_col in [
        ("NOPAT_Margin",  "NOPAT_Margin_Z"),
        ("Asset_Turnover", "Asset_Turnover_Z"),
    ]:
        df[z_col] = (
            df.groupby(["Sector", "Year"])[raw_col]
              .transform(lambda x: stats.zscore(x, nan_policy="omit")
                         if x.notna().sum() >= 2 else np.nan)
        )

    n_valid = df["NOPAT_Margin_Z"].notna().sum()
    print(f"       Z-scores computed for {n_valid:,} / {len(df):,} observations")
    return df


# -- 6. Shift Target (t -> t+1) -----------------------------------------------
def shift_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Target_Economic_Spread_t1 by shifting Economic Spread back by
    one year *within each Ticker*. This ensures that Year-t features are
    aligned with the Year-(t+1) outcome, preventing look-ahead bias.
    """
    print("[6/6] Shifting target variable (t -> t+1) ...")
    df = df.sort_values(["Ticker", "Year"]).reset_index(drop=True)

    df["Target_Economic_Spread_t1"] = (
        df.groupby("Ticker")["Economic_Spread"]
          .shift(-1)                                # next year's spread
    )

    # Also shift ROIC as a usable proxy target when KIBOR isn't merged yet
    df["Target_ROIC_t1"] = (
        df.groupby("Ticker")["ROIC"]
          .shift(-1)
    )

    lost = df["Target_ROIC_t1"].isna().sum() - df["ROIC"].isna().sum()
    print(f"       Rows lost to shifting (last year per ticker): ~{lost:,}")
    return df


# -- Main ---------------------------------------------------------------------
def main():
    print("=" * 72)
    print("  SBP Financial Data -> ML Dataset Builder")
    print("=" * 72)

    df = load_and_filter(INPUT_FILE, SHEET_NAME)
    df = pivot_data(df)
    df = engineer_features(df)
    df = create_target(df)
    df = sector_z_scores(df)
    df = shift_target(df)

    # -- Final column ordering -------------------------------------------------
    id_cols = ["Ticker", "Company", "Sector", "Sub-Sector", "Year"]

    raw_financial = [
        "Sales", "EBIT", "Tax", "Total_Assets",
        "Current_Assets", "Current_Liabilities",
        "LT_Borrowings", "ST_Borrowings", "Total_Debt",
    ]

    derived_features = [
        "Effective_Tax_Rate", "NOPAT", "NIBCL", "Invested_Capital",
        "ROIC", "NOPAT_Margin", "Asset_Turnover",
    ]

    z_scores = ["NOPAT_Margin_Z", "Asset_Turnover_Z"]

    targets = [
        "KIBOR", "Economic_Spread",
        "Target_Economic_Spread_t1", "Target_ROIC_t1",
    ]

    col_order = id_cols + raw_financial + derived_features + z_scores + targets
    # Keep only existing columns (guards against any future schema changes)
    col_order = [c for c in col_order if c in df.columns]
    df = df[col_order]

    # -- Save ------------------------------------------------------------------
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n{'=' * 72}")
    print(f"  [OK] Dataset saved to '{OUTPUT_FILE}'")
    print(f"     Shape : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"     Tickers : {df['Ticker'].nunique():,}")
    print(f"     Years   : {df['Year'].min()} - {df['Year'].max()}")
    print(f"{'=' * 72}")

    # -- Quick summary stats ---------------------------------------------------
    print("\n--- Feature Summary Statistics ---\n")
    summary_cols = ["ROIC", "NOPAT_Margin", "Asset_Turnover",
                    "NOPAT_Margin_Z", "Asset_Turnover_Z", "Target_ROIC_t1"]
    print(df[summary_cols].describe().round(4).to_string())

    print("\n[*] Next Step: Merge your KIBOR CSV to fill the 'KIBOR' column,")
    print("    then recompute Economic_Spread = ROIC - KIBOR and")
    print("    Target_Economic_Spread_t1 = shift(Economic_Spread, -1).")


if __name__ == "__main__":
    main()
