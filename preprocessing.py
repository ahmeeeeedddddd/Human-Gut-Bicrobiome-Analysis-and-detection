import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
from imblearn.over_sampling import SMOTE
import os

# ============================================================
# 1.4. Data Preprocessing
# ============================================================

# 1.4.1. Reading Data
print("=" * 60)
print("1.4. Reading Data for Preprocessing")
print("=" * 60)
df = pd.read_csv("Cleaned_Gut_Microbiome_Atlas.csv")
print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.\n")

# Identify bacteria columns (exclude meta)
metadata_cols = ['external_id', 'participant_id', 'week_num', 'diagnosis', 'fecalcal', 'fecalcal_outlier']
bacteria_cols = [col for col in df.columns if col not in metadata_cols]

# 1.4.1. Encoding Categorical Variables
print("=" * 60)
print("1.4.1. Encoding Categorical Variables")
print("=" * 60)
le = LabelEncoder()
df['diagnosis_encoded'] = le.fit_transform(df['diagnosis'])
print("Diagnosis classes encoded:")
for i, item in enumerate(le.classes_):
    print(f"  {item} -> {i}")
print()

# 1.4.2. Feature Scaling
print("=" * 60)
print("1.4.2. Feature Scaling")
print("=" * 60)
scaler = StandardScaler()
# We scale the bacterial features and fecalcal
cols_to_scale = bacteria_cols + ['fecalcal']
df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
print(f"Applied StandardScaler to {len(cols_to_scale)} features.\n")

# 1.4.3. Outlier Detection & Treatment
print("=" * 60)
print("1.4.3. Outlier Detection & Treatment")
print("=" * 60)
# Using Isolation Forest for multivariate outlier detection
iso = IsolationForest(contamination=0.05, random_state=42)
outliers = iso.fit_predict(df[bacteria_cols])
# -1 means outlier, 1 means inlier
df_clean = df[outliers == 1].copy()
print(f"Detected and removed {sum(outliers == -1)} multivariate outliers.")
print(f"Remaining rows: {df_clean.shape[0]}\n")

# 1.4.4. Handle Imbalanced Data
print("=" * 60)
print("1.4.4. Handle Imbalanced Data")
print("=" * 60)
X = df_clean[bacteria_cols + ['fecalcal']]
y = df_clean['diagnosis_encoded']

print(f"Class distribution before balancing:\n{y.value_counts()}")

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

print(f"\nClass distribution after SMOTE balancing:\n{y_res.value_counts()}")
print()

# 1.4.5. Train & Test Split
print("=" * 60)
print("1.4.5. Train & Test Split")
print("=" * 60)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size : {X_test.shape[0]} samples")

# Save the preprocessed data for modeling
if not os.path.exists('preprocessed_data'):
    os.makedirs('preprocessed_data')

X_train.to_csv('preprocessed_data/X_train.csv', index=False)
X_test.to_csv('preprocessed_data/X_test.csv', index=False)
y_train.to_csv('preprocessed_data/y_train.csv', index=False)
y_test.to_csv('preprocessed_data/y_test.csv', index=False)

print("\nPreprocessed data saved to 'preprocessed_data/' directory.")
print("=" * 60)
print("1.4. Preprocessing Complete.")
print("=" * 60)
