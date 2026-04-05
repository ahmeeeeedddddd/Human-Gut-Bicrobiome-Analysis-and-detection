import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib
import warnings
import re
warnings.filterwarnings("ignore")

from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree
import shap

# Ensure output directories exist
os.makedirs("plots/xai", exist_ok=True)

# ============================================================
# Loading Model and Preprocessed Data
# ============================================================
print("=" * 60)
print("Loading Model and Data for XAI")
print("=" * 60)

best_model = joblib.load("models/xgb_classifier.pkl")
X_train = pd.read_csv("preprocessed_data/X_train.csv")
X_test  = pd.read_csv("preprocessed_data/X_test.csv")
y_test  = pd.read_csv("preprocessed_data/y_test.csv").squeeze()

# Create clean column names for XGBoost / SHAP direct usage
clean_cols = [re.sub(r'[\[\]<>]', '', col) for col in X_test.columns]

# Extract the fitted XGBClassifier from the pipeline step
xgb_model = best_model.named_steps["xgb_clf"]
scaler    = best_model.named_steps["scaler"]

# For explainability, we need the scaled features since the model was trained on them
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=clean_cols)
X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=clean_cols)

print(f"Model and Data loaded successfully.\n")

# ============================================================
# 3. Explainable AI - 3.1. Classification
# ============================================================

# ------------------------------------------------------------
# 3.1.1. Feature Importance
# ------------------------------------------------------------
print("=" * 60)
print("3.1.1. Feature Importance")
print("=" * 60)

importances = xgb_model.feature_importances_
feat_names  = np.array(clean_cols)
feat_names_original = X_test.columns

top_n = 15
top_idx = np.argsort(importances)[::-1][:top_n]

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(feat_names[top_idx][::-1], importances[top_idx][::-1], color="darkcyan")
ax.set_xlabel("F-score (XGBoost Feature Importance)")
ax.set_title(f"Top {top_n} Built-in Feature Importances")
plt.tight_layout()
plt.savefig("plots/xai/1_feature_importance.png", dpi=150)
plt.close()
print("Saved: plots/xai/1_feature_importance.png\n")

# Store top features for later steps (like PDPs)
top_features_clean = feat_names[top_idx]
top_features_orig  = feat_names_original[top_idx]

# ------------------------------------------------------------
# 3.1.2. Permutation Importance
# ------------------------------------------------------------
print("=" * 60)
print("3.1.2. Permutation Importance")
print("=" * 60)

# Permutation importance is usually done on the full pipeline
result = permutation_importance(
    best_model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1, scoring='f1_weighted'
)

perm_importances = result.importances_mean
top_idx_perm = np.argsort(perm_importances)[::-1][:top_n]

fig, ax = plt.subplots(figsize=(10, 6))
ax.boxplot(
    result.importances[top_idx_perm].T,
    vert=False,
    labels=feat_names[top_idx_perm],
    patch_artist=True,
    boxprops=dict(facecolor="lightblue", color="black"),
    medianprops=dict(color="red")
)
ax.invert_yaxis()
ax.set_xlabel("Decrease in F1 (weighted) Score")
ax.set_title(f"Top {top_n} Permutation Importances (Test Set)")
plt.tight_layout()
plt.savefig("plots/xai/2_permutation_importance.png", dpi=150)
plt.close()
print("Saved: plots/xai/2_permutation_importance.png\n")

# ------------------------------------------------------------
# 3.1.3. SHAP Values (Global Explanation)
# ------------------------------------------------------------
print("=" * 60)
print("3.1.3. SHAP Values")
print("=" * 60)

# ------------------------------------------------------------
# 3.1.3. SHAP Values (Global Explanation)
# ------------------------------------------------------------
print("=" * 60)
print("3.1.3. SHAP Values")
print("=" * 60)

try:
    # TreeExplainer handles XGBoost multi-class
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_scaled)
    
    print(f"X_test_scaled shape: {X_test_scaled.shape}")
    if isinstance(shap_values, list):
        print(f"shap_values is a list of {len(shap_values)} arrays.")
        print(f"First array shape: {shap_values[0].shape}")
    else:
        print(f"shap_values shape: {shap_values.shape}")

    # SHAP summary plot for all classes (Global importance)
    plt.figure(figsize=(10, 6))
    # Passing .values to avoid index/column issues in some SHAP versions
    shap.summary_plot(shap_values, X_test_scaled.values, feature_names=clean_cols, max_display=10, show=False)
    plt.savefig("plots/xai/3_shap_summary_all_classes.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Saved Global SHAP Summary: plots/xai/3_shap_summary_all_classes.png")

    # Local explanation check
    idx = 0
    pred_class = xgb_model.predict(X_test_scaled.iloc[[idx]].values)[0]
    
    plt.figure(figsize=(10, 6))
    current_shap = shap_values[pred_class] if isinstance(shap_values, list) else shap_values
    shap.summary_plot(current_shap[idx:idx+1], X_test_scaled.values[idx:idx+1], feature_names=clean_cols, plot_type="bar", show=False)
    plt.title(f"SHAP Importance for Instance {idx} (Class {pred_class})")
    plt.savefig(f"plots/xai/3_shap_instance_{idx}.png", bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved Local SHAP Bar: plots/xai/3_shap_instance_{idx}.png\n")

except Exception as e:
    print(f"⚠️ SHAP Error skipped: {e}")
    print("Moving to next section...\n")

# ------------------------------------------------------------
# 3.1.4. Partial Dependence Plots (PDPs)
# ------------------------------------------------------------
print("=" * 60)
print("3.1.4. Partial Dependence Plots (PDPs)")
print("=" * 60)

# We map PDPs on the top 4 structural features using their original names (so best_model can find them in X_test)
features_for_pdp = top_features_orig[:4]
clean_names_for_pdp = top_features_clean[:4]

print(f"Generating PDPs for top {len(features_for_pdp)} features...")

fig, ax = plt.subplots(figsize=(12, 8))
display = PartialDependenceDisplay.from_estimator(
    best_model, 
    X_test, 
    features_for_pdp, 
    kind='average',
    target=0, # Must specify target class for multi-class PDP
    ax=ax,
    n_jobs=-1
)

# Overwrite the axes labels to use the clean names so the plot looks nicer
for i, feature_name in enumerate(clean_names_for_pdp):
    if i < len(display.axes_[0]):
        display.axes_[0, i].set_xlabel(feature_name)

fig.suptitle("Partial Dependence Plots (Top 4 Features)", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("plots/xai/4_partial_dependence_plots.png", dpi=150)
plt.close()
print("Saved: plots/xai/4_partial_dependence_plots.png\n")


# ------------------------------------------------------------
# 3.1.5. Decision Tree Surrogate
# ------------------------------------------------------------
print("=" * 60)
print("3.1.5. Decision Tree Surrogate")
print("=" * 60)

xgb_train_preds = best_model.predict(X_train)

# Use clean_cols for the surrogate so the plot text has no brackets
X_train_clean = X_train.copy()
X_train_clean.columns = clean_cols

surrogate_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
surrogate_tree.fit(X_train_clean, xgb_train_preds)

surrogate_test_preds = surrogate_tree.predict(X_test.set_axis(clean_cols, axis=1))
xgb_test_preds = best_model.predict(X_test)

fidelity_score = np.mean(surrogate_test_preds == xgb_test_preds)
print(f"Surrogate Tree Fidelity (Test Set Match Rate): {fidelity_score * 100:.2f}%\n")

fig, ax = plt.subplots(figsize=(18, 10))
plot_tree(
    surrogate_tree, 
    feature_names=clean_cols, 
    class_names=[str(c) for c in np.unique(xgb_train_preds)], 
    filled=True, 
    rounded=True, 
    fontsize=10,
    ax=ax
)
plt.title(f"Decision Tree Surrogate (Global Explanation Approximation)\nFidelity: {fidelity_score*100:.2f}%", fontsize=16)
plt.savefig("plots/xai/5_decision_tree_surrogate.png", dpi=300, bbox_inches='tight')
plt.close()
print("Saved: plots/xai/5_decision_tree_surrogate.png\n")

print("=" * 60)
print("Section 3: Explainable AI pipeline finished.")
print("=" * 60)
