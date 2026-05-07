import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────────
ML_DATASET_PATH  = r"d:\Pros\Imran\ml_dataset.csv"
MACRO_DATA_PATH  = r"d:\Pros\Imran\macro_data.csv"
OUTPUT_PATH      = r"d:\Pros\Imran\model_ready_data.csv"

# ─── Step 1: Load ml_dataset and drop empty placeholder columns ───────────────
print("Step 1: Loading ml_dataset.csv and dropping placeholder columns...")
df = pd.read_csv(ML_DATASET_PATH)

placeholder_cols = ["KIBOR", "Economic_Spread", "Target_Economic_Spread_t1", "Target_ROIC_t1"]
df.drop(columns=placeholder_cols, inplace=True)

print(f"  -> Shape after dropping placeholders: {df.shape}")

# ─── Step 2: Load macro_data and merge on Year (left join) ───────────────────
print("\nStep 2: Loading macro_data.csv and merging on 'Year'...")
macro = pd.read_csv(MACRO_DATA_PATH)

print(f"  -> macro_data columns : {list(macro.columns)}")
print(f"  -> macro_data shape   : {macro.shape}")

df = df.merge(macro, on="Year", how="left")

print(f"  -> Shape after merge  : {df.shape}")

# ─── Step 3: Calculate Economic_Spread = ROIC - KIBOR ────────────────────────
print("\nStep 3: Calculating Economic_Spread = ROIC - KIBOR...")
df["Economic_Spread"] = df["ROIC"] - df["KIBOR"]

print(f"  -> Economic_Spread sample:\n{df[['Ticker', 'Year', 'ROIC', 'KIBOR', 'Economic_Spread']].head(10).to_string(index=False)}")

# ─── Step 4: Create Target_Economic_Spread_t1 (shift by -1, grouped by Ticker)─
print("\nStep 4: Creating Target_Economic_Spread_t1 (next-year target, grouped by Ticker)...")
df = df.sort_values(["Ticker", "Year"]).reset_index(drop=True)

df["Target_Economic_Spread_t1"] = (
    df.groupby("Ticker")["Economic_Spread"]
    .shift(-1)          # shift UP by 1: each row gets next year's value
)

print(f"  -> NaN count in Target_Economic_Spread_t1: {df['Target_Economic_Spread_t1'].isna().sum()}")

# ─── Step 5: Drop rows where Target_Economic_Spread_t1 is NaN ────────────────
print("\nStep 5: Dropping rows where Target_Economic_Spread_t1 is NaN (last year per ticker)...")
df_clean = df.dropna(subset=["Target_Economic_Spread_t1"]).reset_index(drop=True)

print(f"  -> Rows before filter : {len(df)}")
print(f"  -> Rows after filter  : {len(df_clean)}")
print(f"  -> Rows dropped       : {len(df) - len(df_clean)}")

# Verify no 2023 rows remain (they should all be gone)
years_remaining = df_clean["Year"].unique()
print(f"  -> Years remaining    : {sorted(years_remaining)}")

# ─── Step 6: Export to model_ready_data.csv ───────────────────────────────────
print(f"\nStep 6: Saving to {OUTPUT_PATH}...")
df_clean.to_csv(OUTPUT_PATH, index=False)

print(f"\n✅ Done! model_ready_data.csv saved.")
print(f"   Final dataset shape : {df_clean.shape}")
print(f"   Final columns       : {list(df_clean.columns)}")
