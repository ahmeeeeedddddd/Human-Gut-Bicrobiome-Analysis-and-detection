import pandas as pd
import numpy as np

# ============================================================
# 1.2. Data Cleaning
# ============================================================

# (Loading data is prerequisite)
df = pd.read_csv("Human Gut Microbiome Atlas.csv")
print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.\n")

# 1.2.1. Remove Duplicate Rows
print("=" * 60)
print("1.2.1. Remove Duplicate Rows")
print("=" * 60)
duplicates_count = df.duplicated().sum()
if duplicates_count > 0:
    df = df.drop_duplicates()
    print(f"Removed {duplicates_count} duplicate rows.")
else:
    print("No duplicates found.")
print()

# 1.2.2. Fix Column Names
print("=" * 60)
print("1.2.2. Fix Column Names")
print("=" * 60)

# Identifying Metadata vs Bacteria
KNOWN_META = ["External ID", "Participant ID", "week_num", "diagnosis",
              "fecalcal", "dysbiosis_score", "antibiotics"]
EXISTING_META = [col for col in KNOWN_META if col in df.columns]
bacteria_cols = [col for col in df.columns if col not in EXISTING_META]

# Renaming Metadata Columns to snake_case
rename_dict = {
    "External ID": "external_id",
    "Participant ID": "participant_id",
    "week_num": "week_num",
    "diagnosis": "diagnosis",
    "fecalcal": "fecalcal",
    "dysbiosis_score": "dysbiosis_score",
    "antibiotics": "antibiotics"
}
df = df.rename(columns=rename_dict)

# Standardize column strings (strip spaces)
df.columns = df.columns.str.strip()
print(f"Metadata columns detected: {EXISTING_META}")
print(f"Bacterial columns detected: {len(bacteria_cols)}")
print("Column names cleaned.\n")

# 1.2.3. Correct Data Types
print("=" * 60)
print("1.2.3. Correct Data Types")
print("=" * 60)
if 'week_num' in df.columns:
    df['week_num'] = pd.to_numeric(df['week_num'], errors='coerce').fillna(0).astype(int)
if 'antibiotics' in df.columns:
    df['antibiotics'] = df['antibiotics'].astype(bool)
print("Data types corrected (where applicable).\n")

# 1.2.4. Handle Missing Values
print("=" * 60)
print("1.2.4. Handle Missing Values")
print("=" * 60)
# Check for nulls in metadata
meta_cols_current = [rename_dict.get(c, c) for c in EXISTING_META]
null_counts = df[meta_cols_current].isnull().sum()
print(f"Nulls in metadata:\n{null_counts}")

# Impute fecalcal with median
if 'fecalcal' in df.columns:
    df['fecalcal'] = df['fecalcal'].fillna(df['fecalcal'].median())

# Impute dysbiosis_score with mean
if 'dysbiosis_score' in df.columns:
    df['dysbiosis_score'] = df['dysbiosis_score'].fillna(df['dysbiosis_score'].mean())

# Bacterial columns missing values -> fill with 0
df[bacteria_cols] = df[bacteria_cols].fillna(0)
print("Missing values handled (imputing medians/means/zeros).\n")

# 1.2.5. Remove Invalid Values
print("=" * 60)
print("1.2.5. Remove Invalid Values")
print("=" * 60)
# Bacterial abundances should be >= 0
neg_counts = (df[bacteria_cols] < 0).sum().sum()
if neg_counts > 0:
    df[bacteria_cols] = df[bacteria_cols].clip(lower=0)
    print(f"Clipped {neg_counts} negative bacterial abundance values to 0.")
else:
    print("No negative bacterial abundance values found.")
print()

# 1.2.6. Standardize Categorical Values
print("=" * 60)
print("1.2.6. Standardize Categorical Values")
print("=" * 60)
# Ensure diagnosis labels are clean
if 'diagnosis' in df.columns:
    df['diagnosis'] = df['diagnosis'].str.strip().str.replace("_", " ").str.title()
    print("Standardized 'diagnosis' labels:")
    print(df['diagnosis'].unique())
print()
 
# 1.2.7. Fix Inconsistent Units
print("=" * 60)
print("1.2.7. Fix Inconsistent Units")
print("=" * 60)
# In microbiome data, we often ensure relative abundance sums to 1 or 100
# Here we check if sums are roughly consistent (e.g. all 1.0 or all 100.0)
sample_sums = df[bacteria_cols].sum(axis=1)
if sample_sums.std() > 0.01:
    print("Detected inconsistent units (sums vary). Normalizing to Proportions (0-1)...")
    df[bacteria_cols] = df[bacteria_cols].div(sample_sums, axis=0).fillna(0)
else:
    print("Units appear consistent (standardized relative abundance).")
print()

# 1.2.8. Outlier Flagging (IQR Method)
print("=" * 60)
print("1.2.8. Outlier Flagging (IQR Method)")
print("=" * 60)
def flag_outliers_iqr(series):
    if series.isnull().all():
        return pd.Series([False] * len(series))
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return (series < lower_bound) | (series > upper_bound)

if 'fecalcal' in df.columns:
    df['fecalcal_outlier'] = flag_outliers_iqr(df['fecalcal'])
    print(f"Flagged {df['fecalcal_outlier'].sum()} outliers in 'fecalcal' using IQR.")
print()

# Save cleaned data
output_file = "Cleaned_Gut_Microbiome_Atlas.csv"
df.to_csv(output_file, index=False)
print(f"Cleaned data saved to {output_file}")
print("=" * 60)
