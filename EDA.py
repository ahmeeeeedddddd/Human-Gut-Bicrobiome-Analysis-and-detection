import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import skew, kurtosis
from mpl_toolkits.mplot3d import Axes3D
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.decomposition import PCA

# ============================================================
# 1.3. EDA
# ============================================================

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Create output directories if they don't exist
output_dirs = ['eda/univariate', 'eda/bivariate', 'eda/multivariate']
for d in output_dirs:
    if not os.path.exists(d):
        os.makedirs(d)

# Load Cleaned Data
df = pd.read_csv("Cleaned_Gut_Microbiome_Atlas.csv")

# Identify bacteria columns
metadata_cols = ['external_id', 'participant_id', 'week_num', 'diagnosis', 'fecalcal', 'fecalcal_outlier']
bacteria_cols = [col for col in df.columns if col not in metadata_cols]

# ============================================================
# 1.3.1. Univariate Analysis
# ============================================================
print("\n" + "=" * 60)
print("1.3.1. Univariate Analysis")
print("=" * 60)

# 1.3.1.1. Distribution of numerical features
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='fecalcal', kde=True, color='teal')
plt.title('1.3.1.1. Distribution of numerical features', fontsize=16)
plt.savefig('eda/univariate/1.3.1.1. Distribution of numerical features.png')
print("Saved: eda/univariate/1.3.1.1. Distribution of numerical features.png")

# 1.3.1.2. Count plots for categorical features
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='diagnosis', palette='viridis', hue='diagnosis', legend=False)
plt.title('1.3.1.2. Count plots for categorical features', fontsize=16)
plt.savefig('eda/univariate/1.3.1.2. Count plots for categorical features.png')
print("Saved: eda/univariate/1.3.1.2. Count plots for categorical features.png")

# 1.3.1.3. Skewness and Kurtosis
fecal_skew = skew(df['fecalcal'].dropna())
fecal_kurt = kurtosis(df['fecalcal'].dropna())
print(f"\n1.3.1.3. Skewness and Kurtosis (Fecalcal):")
print(f"  Skewness: {fecal_skew:.2f}")
print(f"  Kurtosis: {fecal_kurt:.2f}")

# 1.3.1.4. Log for skewed numerical features
if abs(fecal_skew) > 1:
    print("\n1.3.1.4. Log for skewed numerical features: Applying Log transformation...")
    df['log_fecalcal'] = np.log1p(df['fecalcal'])
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='log_fecalcal', kde=True, color='orange')
    plt.title('1.3.1.4. Log for skewed numerical features', fontsize=16)
    plt.savefig('eda/univariate/1.3.1.4. Log for skewed numerical features.png')
    print("Saved: eda/univariate/1.3.1.4. Log for skewed numerical features.png")

# ============================================================
# 1.3.2. Bivariate Analysis
# ============================================================
print("\n" + "=" * 60)
print("1.3.2. Bivariate Analysis")
print("=" * 60)

# Select a subset of top bacteria for analysis
top10_species = df[bacteria_cols].mean().sort_values(ascending=False).head(10).index.tolist()

# 1.3.2.1. Correlation matrix Heatmap
corr_cols = ['fecalcal', 'week_num'] + top10_species
corr_matrix = df[corr_cols].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, fmt='.2f')
plt.title('1.3.2.1. Correlation matrix Heatmap', fontsize=16)
plt.savefig('eda/bivariate/1.3.2.1. Correlation matrix Heatmap.png')
print("Saved: eda/bivariate/1.3.2.1. Correlation matrix Heatmap.png")

# 1.3.2.2. Scatter plots
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='fecalcal', y=top10_species[0], hue='diagnosis', alpha=0.7)
plt.title('1.3.2.2. Scatter plots', fontsize=16)
plt.savefig('eda/bivariate/1.3.2.2. Scatter plots.png')
print("Saved: eda/bivariate/1.3.2.2. Scatter plots.png")

# 1.3.2.3. Boxplot (categorical vs numerical)
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='diagnosis', y='fecalcal', palette='husl', hue='diagnosis', legend=False)
plt.title('1.3.2.3. Boxplot (categorical vs numerical)', fontsize=16)
plt.savefig('eda/bivariate/1.3.2.3. Boxplot (categorical vs numerical).png')
print("Saved: eda/bivariate/1.3.2.3. Boxplot (categorical vs numerical).png")

# 1.3.2.4. Barplot (categorical vs target)
melted_top = df[top10_species + ['diagnosis']].melt(id_vars='diagnosis')
plt.figure(figsize=(12, 8))
sns.barplot(data=melted_top, x='value', y='variable', hue='diagnosis', palette='magma')
plt.title('1.3.2.4. Barplot (categorical vs target)', fontsize=16)
plt.savefig('eda/bivariate/1.3.2.4. Barplot (categorical vs target).png')
print("Saved: eda/bivariate/1.3.2.4. Barplot (categorical vs target).png")

# 1.3.2.5. Barplot (categorical vs target) - Alternative view
# Showing mean fecalcal per diagnosis
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='diagnosis', y='fecalcal', palette='coolwarm', hue='diagnosis', errorbar=None)
plt.title('1.3.2.5. Barplot (categorical vs target) - Fecalcal Mean', fontsize=16)
plt.savefig('eda/bivariate/1.3.2.5. Barplot (categorical vs target).png')
print("Saved: eda/bivariate/1.3.2.5. Barplot (categorical vs target).png")

# ============================================================
# 1.3.3. Multivariate Analysis
# ============================================================
print("\n" + "=" * 60)
print("1.3.3. Multivariate Analysis")
print("=" * 60)

# 1.3.3.1. 3D Scatter Plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
color_list = df['diagnosis'].map(lambda x: 'red' if 'CD' in x else ('blue' if 'UC' in x else 'green'))
ax.scatter(df[top10_species[0]], df[top10_species[1]], df[top10_species[2]], c=color_list, marker='o', alpha=0.6)
ax.set_xlabel(top10_species[0])
ax.set_ylabel(top10_species[1])
ax.set_zlabel(top10_species[2])
plt.title('1.3.3.1. 3D Scatter Plot', fontsize=16)
plt.savefig('eda/multivariate/1.3.3.1. 3D Scatter Plot.png')
print("Saved: eda/multivariate/1.3.3.1. 3D Scatter Plot.png")

# 1.3.3.2. Check Multicollinearity (VIF)
vif_data = df[top10_species].assign(const=1)
vif_scores = pd.DataFrame()
vif_scores["feature"] = vif_data.columns
vif_scores["VIF"] = [variance_inflation_factor(vif_data.values, i) for i in range(len(vif_data.columns))]
print("\n1.3.3.2. Check Multicollinearity (VIF):")
print(vif_scores[vif_scores['feature'] != 'const'])

# 1.3.3.3. Use PCA [if need]
pca = PCA(n_components=2)
pca_result = pca.fit_transform(df[bacteria_cols])
df['pca1'] = pca_result[:, 0]
df['pca2'] = pca_result[:, 1]
plt.figure(figsize=(10, 8))
sns.scatterplot(data=df, x='pca1', y='pca2', hue='diagnosis', palette='Set1', alpha=0.7)
plt.title('1.3.3.3. Use PCA [if need]', fontsize=16)
plt.savefig('eda/multivariate/1.3.3.3. Use PCA [if need].png')
print("Saved: eda/multivariate/1.3.3.3. Use PCA [if need].png")

print("\n" + "=" * 60)
print("EDA Complete. All sections (1.3.1 - 1.3.3) match document structure.")
print("=" * 60)
