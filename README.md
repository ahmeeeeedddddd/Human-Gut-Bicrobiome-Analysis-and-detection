# Human Gut Microbiome Analysis and Detection

This project repository contains a complete pipeline for analyzing human gut microbiome data to detect and classify inflammatory bowel diseases (IBD) like Crohn's Disease (CD) and Ulcerative Colitis (UC).

## Project Structure

The repository is organized into several key scripts and an output directory for visualizations:

- **`eda/`**: Dedicated output directory for Exploratory Data Analysis results.
  - `univariate/`: Distribution plots, count plots, and skewness analysis.
  - `bivariate/`: Heatmaps, scatter plots, and boxplots showing relationships between features and the target.
  - `multivariate/`: 3D visualizations, Collinearity checks (VIF), and PCA results.
- **`EDA.py`**: The main script for generating the complete EDA report, following the structured numbering (1.3.1 - 1.3.3).
- **`understanding.py`**: Initial data exploration and understanding of the raw dataset.
- **`cleaning.py`**: Data cleaning script to handle missing values, outliers, and duplicates.
- **`preprocessing.py`**: Prepares the data for modeling (feature engineering, scaling, etc.).
- **`model.py`**: Core machine learning model building and evaluation logic.
- **`explainable_ai.py`**: Implementation of XAI techniques (SHAP, Permutation Importance) to interpret model results.

## Getting Started

### Prerequisites

You will need Python 3.10+ and the following libraries:
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `statsmodels`, `scikit-learn`, `xgboost` (if applicable)

### Installation

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn
```

### Running the Analysis

1.  **Data Understanding**: `python understanding.py`
2.  **Data Cleaning**: `python cleaning.py`
3.  **Exploratory Data Analysis**: `python EDA.py`
    - This will generate all plots in the `eda/` folder.
4.  **Preprocessing**: `python preprocessing.py`
5.  **Modeling**: `python model.py`
6.  **XAI**: `python explainable_ai.py`

## EDA Highlights

The EDA is divided into three main categories, as per the standard detection pipeline:
1.  **Univariate Analysis**: Analyzing the distribution of individual features.
2.  **Bivariate Analysis**: Comparing features against the target (Diagnosis).
3.  **Multivariate Analysis**: Examining complex relationships and dimensionality reduction (PCA).

All output plots follow the naming convention of the analysis sections for easy reference.
