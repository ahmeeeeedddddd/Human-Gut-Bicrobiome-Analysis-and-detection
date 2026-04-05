import pandas as pd

# ============================================================
# 1.1. Data Understanding
# ============================================================

# 1.1.1. Read Data
print("=" * 60)
print("1.1.1. Read Data")
print("=" * 60)
df = pd.read_csv("Human Gut Microbiome Atlas.csv")
print("Dataset loaded successfully.\n")

# ---- Auto-detect columns ----
# Non-bacteria columns are non-numeric OR known identifiers
# We detect metadata as columns that are NOT purely float/int abundance values
KNOWN_META = ["External ID", "Participant ID", "week_num", "diagnosis",
              "fecalcal", "dysbiosis_score", "antibiotics"]

# Only keep metadata cols that actually exist in this CSV
METADATA_COLS = [col for col in KNOWN_META if col in df.columns]
bacteria_cols  = [col for col in df.columns if col not in METADATA_COLS]

print(f"Auto-detected {len(METADATA_COLS)} metadata columns: {METADATA_COLS}")
print(f"Auto-detected {len(bacteria_cols)} bacterial feature columns.\n")

# ============================================================

# 1.1.2. Random Sample Data
print("=" * 60)
print("1.1.2. Random Sample Data")
print("=" * 60)
preview_cols = METADATA_COLS + bacteria_cols[:2]
print(df[preview_cols].sample(5).to_string())
print()

# ============================================================

# 1.1.3. Size of Data
print("=" * 60)
print("1.1.3. Size of Data")
print("=" * 60)
print(f"Rows               : {df.shape[0]}")
print(f"Columns            : {df.shape[1]}")
print(f"  - Metadata cols  : {len(METADATA_COLS)}")
print(f"  - Bacteria cols  : {len(bacteria_cols)}")
print()

# ============================================================

# 1.1.4. Information of Data
print("=" * 60)
print("1.1.4. Information of Data")
print("=" * 60)
df.info(verbose=False)
print()

# ============================================================

# 1.1.5. Check Names of Columns
print("=" * 60)
print("1.1.5. Check Names of Columns")
print("=" * 60)
print("--- Metadata Columns ---")
print(METADATA_COLS)
print(f"\n--- Bacterial Feature Columns (first 10 of {len(bacteria_cols)}) ---")
print(bacteria_cols[:10])
print("...")
print()

# ============================================================

# 1.1.6. Check Description
print("=" * 60)
print("1.1.6. Check Description")
print("=" * 60)

# Numeric metadata only (exclude ID/diagnosis string cols)
numeric_meta = [col for col in METADATA_COLS
                if col not in ["External ID", "Participant ID", "diagnosis", "antibiotics"]]
if numeric_meta:
    print("--- Numeric Metadata Features ---")
    print(df[numeric_meta].describe())

if "antibiotics" in df.columns:
    print("\n--- Antibiotics (Binary) ---")
    print(df["antibiotics"].value_counts())

print(f"\n--- Top 5 Most Abundant Bacterial Species (by mean) ---")
top5 = df[bacteria_cols].mean().sort_values(ascending=False).head(5).index.tolist()
print(df[top5].describe())
print()

# ============================================================

# 1.1.7. Number of Unique Values per Column
print("=" * 60)
print("1.1.7. Number of Unique Values per Column")
print("=" * 60)
print("--- Metadata Columns ---")
print(df[METADATA_COLS].nunique())
print(f"\n--- Bacterial Columns ---")
bacteria_unique = df[bacteria_cols].nunique()
print(f"  Min unique values : {bacteria_unique.min()}")
print(f"  Max unique values : {bacteria_unique.max()}")
print(f"  Mean unique values: {bacteria_unique.mean():.1f}")
print()

# ============================================================

# 1.1.8. Check Balance of Data
print("=" * 60)
print("1.1.8. Check Balance of Data")
print("=" * 60)
counts      = df["diagnosis"].value_counts()
percentages = df["diagnosis"].value_counts(normalize=True) * 100
balance_df  = pd.DataFrame({
    "Count": counts,
    "Percentage (%)": percentages.round(2)
})
print(balance_df)
print()