# ============================================================
#  CUSTOMER CHURN PREDICTION — MODEL TRAINING & COMPARISON
#  Reads: telco_churn_cleaned.csv (output of eda.py)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection   import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing     import StandardScaler
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics           import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    precision_recall_curve, f1_score,
    precision_score, recall_score, accuracy_score
)
from imblearn.over_sampling    import SMOTE
import joblib

# ── Plot style ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0a0f1e", "axes.facecolor": "#111827",
    "axes.edgecolor":   "#1e2d45", "axes.labelcolor": "#94a3b8",
    "xtick.color":      "#64748b", "ytick.color":     "#64748b",
    "text.color":       "#e2e8f0", "grid.color":      "#1e2d45",
    "grid.linestyle":   "--",      "grid.alpha":      0.5,
    "axes.titlecolor":  "#e2e8f0", "axes.titlesize":  12,
    "axes.titleweight": "bold",
})

RED    = "#ef4444"
GREEN  = "#10b981"
BLUE   = "#38bdf8"
PURPLE = "#818cf8"
AMBER  = "#f59e0b"


# ════════════════════════════════════════════════════════════
#  STEP 1 — LOAD CLEANED DATA
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1 — LOADING CLEANED DATASET")
print("="*60)

#importing load_dataset.py file to load the cleaned dataset
import load_dataset
from load_dataset import df
#i have already cleaned the data in eda.py file so i will not do any cleaning here i'll comment the cleaning part
"""
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)
print(f'  NaNs remaining: {df.isnull().sum().sum()}')
print(f"\n  Shape  : {df.shape}")
print(f"  Churn  : {df['Churn'].sum()} churned / {len(df)} total ({df['Churn'].mean()*100:.1f}%)")
"""

# ════════════════════════════════════════════════════════════
#  STEP 2 — FEATURE / TARGET SPLIT
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2 — FEATURE & TARGET SPLIT")
print("="*60)

X = df.drop(columns=['Churn'])
y = df['Churn']

print(f"\n  Features : {X.shape[1]} columns")
print(f"  Target   : Churn (0 = Retained, 1 = Churned)")
print(f"\n  Feature list:\n  {list(X.columns)}")


# ════════════════════════════════════════════════════════════
#  STEP 3 — TRAIN / TEST SPLIT
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3 — TRAIN / TEST SPLIT")
print("="*60)

# stratify=y ensures both splits have same churn ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size   = 0.20,
    random_state= 42,
    stratify    = y       # ← important for imbalanced data
)

print(f"\n  Train set : {X_train.shape[0]} rows  | Churn rate: {y_train.mean()*100:.1f}%")
print(f"  Test  set : {X_test.shape[0]}  rows  | Churn rate: {y_test.mean()*100:.1f}%")
print(f"\n  WHY stratify=y?")
print(f"  Without it, one split might get 40% churn and other 20%.")
print(f"  stratify ensures both have ~{y.mean()*100:.1f}% churn — same as full dataset.")


# ════════════════════════════════════════════════════════════
#  STEP 4 — HANDLE CLASS IMBALANCE WITH SMOTE
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4 — SMOTE (Handling Class Imbalance)")
print("="*60)

print(f"\n  Before SMOTE:")
print(f"    Retained (0): {sum(y_train == 0)}")
print(f"    Churned  (1): {sum(y_train == 1)}")

# SMOTE only on training data — NEVER on test data
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print(f"\n  After SMOTE:")
print(f"    Retained (0): {sum(y_train_res == 0)}")
print(f"    Churned  (1): {sum(y_train_res == 1)}")
print(f"\n  WHY only on training data?")
print(f"  Test data must stay real — it simulates production.")
print(f"  Applying SMOTE on test would fake results (data leakage).")


# ════════════════════════════════════════════════════════════
#  STEP 5 — FEATURE SCALING
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 5 — FEATURE SCALING")
print("="*60)

# Scaling needed for Logistic Regression
# Tree-based models (RF, GBM) don't need it but it doesn't hurt
scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train_res)  # fit+transform on train
X_test_sc   = scaler.transform(X_test)            # only transform on test

print(f"\n  StandardScaler applied.")
print(f"  WHY fit only on train?")
print(f"  If we fit on test data too, the model 'sees' test distribution.")
print(f"  That's data leakage — always fit scaler on train only.")


# ════════════════════════════════════════════════════════════
#  STEP 6 — DEFINE MODELS
# ════════════════════════════════════════════════════════════
from xgboost import XGBClassifier
print("\n" + "="*60)
print("  STEP 6 — MODEL DEFINITIONS")
print("="*60)

models = {
    "Logistic Regression": {
        "model"     : LogisticRegression(max_iter=1000, random_state=42, C=1.0),
        "scaled"    : True,      # needs scaled input
        "color"     : BLUE,
    },
    "Random Forest": {
        "model"     : RandomForestClassifier(
                            n_estimators = 100,
                            max_depth    = 10,
                            random_state = 42,
                            n_jobs       = -1
                      ),
        "scaled"    : False,     # tree models don't need scaling
        "color"     : GREEN,
    },
    "Gradient Boosting": {
        "model"     : GradientBoostingClassifier(
                            n_estimators   = 100,
                            learning_rate  = 0.1,
                            max_depth      = 4,
                            random_state   = 42
                      ),
        "scaled"    : False,
        "color"     : AMBER,
    },

    "XGBoost": {
        "model"     : XGBClassifier(
            n_estimators   = 300,
            max_depth      = 5,
            learning_rate  = 0.05,
            subsample      = 0.8,
            colsample_bytree=0.8,
            scale_pos_weight= sum(y_train_res==0)/sum(y_train_res==1),
            eval_metric    = 'logloss',
            random_state   = 42,
            n_jobs         = -1,
            tree_method    = 'hist'
        ),
        "scaled"    : False,
        "color"     : PURPLE,
    }
}

for name, cfg in models.items():
    print(f"\n  [{name}]")
    print(f"    Needs scaling : {cfg['scaled']}")
    print(f"    Params        : {cfg['model'].get_params()}")


# ════════════════════════════════════════════════════════════
#  STEP 7 — TRAIN & EVALUATE ALL MODELS
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 7 — TRAINING & EVALUATION")
print("="*60)

results = {}
cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, cfg in models.items():
    print(f"\n  Training: {name} ...")

    m       = cfg["model"]
    X_tr    = X_train_sc  if cfg["scaled"] else X_train_res
    X_te    = X_test_sc   if cfg["scaled"] else X_test

    # Train
    m.fit(X_tr, y_train_res)

    # Predictions
    y_pred  = m.predict(X_te)
    y_proba = m.predict_proba(X_te)[:, 1]

    # Cross-validation AUC on training data
    cv_scores = cross_val_score(m, X_tr, y_train_res,
                                cv=cv, scoring='roc_auc', n_jobs=-1)

    # Store all metrics
    results[name] = {
        "model"      : m,
        "y_pred"     : y_pred,
        "y_proba"    : y_proba,
        "accuracy"   : accuracy_score(y_test, y_pred),
        "precision"  : precision_score(y_test, y_pred),
        "recall"     : recall_score(y_test, y_pred),
        "f1"         : f1_score(y_test, y_pred),
        "roc_auc"    : roc_auc_score(y_test, y_proba),
        "cv_auc_mean": cv_scores.mean(),
        "cv_auc_std" : cv_scores.std(),
        "color"      : cfg["color"],
        "scaled"     : cfg["scaled"],
    }

    r = results[name]
    print(f"    Accuracy  : {r['accuracy']:.4f}")
    print(f"    Precision : {r['precision']:.4f}  ← of predicted churners, how many actually churned")
    print(f"    Recall    : {r['recall']:.4f}  ← of actual churners, how many did we catch")
    print(f"    F1 Score  : {r['f1']:.4f}  ← balance of precision & recall")
    print(f"    ROC-AUC   : {r['roc_auc']:.4f}  ← overall discrimination ability")
    print(f"    CV AUC    : {r['cv_auc_mean']:.4f} ± {r['cv_auc_std']:.4f}")


# ════════════════════════════════════════════════════════════
#  STEP 8 — PICK BEST MODEL
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 8 — BEST MODEL SELECTION")
print("="*60)

# Use ROC-AUC as primary metric for imbalanced classification
best_name = max(results, key=lambda n: results[n]['roc_auc'])
best      = results[best_name]

print(f"\n  Best model : {best_name}")
print(f"  ROC-AUC    : {best['roc_auc']:.4f}")
print(f"\n  Why ROC-AUC over Accuracy?")
print(f"  Accuracy is misleading on imbalanced data.")
print(f"  A model predicting 'no churn' for everyone gets {(1-y_test.mean())*100:.1f}% accuracy")
print(f"  but catches ZERO churners. ROC-AUC measures true discrimination.")

print(f"\n  Full Classification Report — {best_name}:")
print(classification_report(y_test, best['y_pred'],
                             target_names=['Retained','Churned']))


# ════════════════════════════════════════════════════════════
#  STEP 9 — VISUALIZATIONS
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 9 — GENERATING PLOTS")
print("="*60)

# ── Plot 1: Model Comparison ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="#0a0f1e")
fig.suptitle("Model Comparison", fontsize=15, fontweight="bold")

# Metrics bar chart
ax   = axes[0]
metrics    = ['accuracy','precision','recall','f1','roc_auc']
labels     = ['Accuracy','Precision','Recall','F1','ROC-AUC']
x          = np.arange(len(metrics))
bar_width  = 0.25
offsets    = [-bar_width, 0, bar_width]

for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metrics]
    bars = ax.bar(x + offsets[i], vals, bar_width,
                  label=name, color=res['color'], alpha=0.85, edgecolor='none')

ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0.4, 1.0); ax.set_ylabel("Score")
ax.set_title("All Metrics — Side by Side"); ax.legend(fontsize=9)
ax.axhline(0.5, color='#374151', linestyle='--', linewidth=1)

# ROC Curves
ax = axes[1]
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    ax.plot(fpr, tpr, color=res['color'], lw=2.5,
            label=f"{name} (AUC={res['roc_auc']:.3f})")
ax.plot([0,1],[0,1], color='#374151', lw=1.5, linestyle='--', label='Random Baseline')
ax.fill_between([0,1],[0,1], alpha=0.05, color='#374151')
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves"); ax.legend(fontsize=9)

# Cross-validation AUC
ax    = axes[2]
names = list(results.keys())
short = ["LR", "RF", "GBM"]
means = [results[n]['cv_auc_mean'] for n in names]
stds  = [results[n]['cv_auc_std']  for n in names]
colors= [results[n]['color']       for n in names]
bars  = ax.bar(short, means, color=colors, alpha=0.85, edgecolor='none', width=0.5)
ax.errorbar(short, means, yerr=stds, fmt='none',
            color='white', capsize=6, capthick=2, elinewidth=2)
for b, v in zip(bars, means):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.005,
            f"{v:.3f}", ha='center', fontweight='bold', fontsize=11)
ax.set_ylim(0.5, 1.0); ax.set_title("5-Fold CV ROC-AUC")
ax.set_ylabel("Mean AUC"); ax.axhline(0.5, color='#374151', linestyle='--')

plt.tight_layout()
plt.savefig('model_comparison.png', bbox_inches='tight', dpi=150, facecolor='#0a0f1e')
plt.close()
print("  ✓ Saved model_comparison.png")

# ── Plot 2: Best Model Deep Dive ───────────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6), facecolor="#0a0f1e")
fig2.suptitle(f"Best Model Deep Dive — {best_name}", fontsize=15, fontweight="bold")

# Confusion Matrix
ax  = axes2[0]
cm  = confusion_matrix(y_test, best['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Retained','Churned'],
            yticklabels=['Retained','Churned'],
            linewidths=2, linecolor='#0a0f1e',
            annot_kws={'size':16,'weight':'bold'})
ax.set_title(f"Confusion Matrix\n{best_name}")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

# Add TN/FP/FN/TP labels
tn, fp, fn, tp = cm.ravel()
print(f"\n  Confusion Matrix breakdown ({best_name}):")
print(f"    True  Negative (TN): {tn}  → correctly predicted 'will NOT churn'")
print(f"    False Positive (FP): {fp}  → predicted churn but actually stayed")
print(f"    False Negative (FN): {fn}  → predicted stay  but actually churned ← costly!")
print(f"    True  Positive (TP): {tp}  → correctly predicted 'will churn'")

# Precision-Recall curve
ax  = axes2[1]
for name, res in results.items():
    p, r, _ = precision_recall_curve(y_test, res['y_proba'])
    ax.plot(r, p, color=res['color'], lw=2.5, label=name)
ax.axhline(y_test.mean(), color='#374151', linestyle='--', label='No-skill baseline')
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves"); ax.legend(fontsize=9)

# Feature importance
ax  = axes2[2]
m_obj = best['model']
if hasattr(m_obj, 'feature_importances_'):
    imp = pd.Series(m_obj.feature_importances_, index=X.columns)
    imp = imp.sort_values(ascending=True).tail(15)
    colors_bar = [RED if v > imp.quantile(0.75) else BLUE for v in imp.values]
    ax.barh(imp.index, imp.values, color=colors_bar, alpha=0.85, edgecolor='none')
    ax.set_title(f"Top 15 Feature Importances\n({best_name})")
    ax.set_xlabel("Importance Score")
    for i, v in enumerate(imp.values):
        ax.text(v+0.001, i, f"{v:.3f}", va='center', fontsize=8)
elif hasattr(m_obj, 'coef_'):
    coef = pd.Series(np.abs(m_obj.coef_[0]), index=X.columns)
    coef = coef.sort_values(ascending=True).tail(15)
    ax.barh(coef.index, coef.values, color=BLUE, alpha=0.85, edgecolor='none')
    ax.set_title("Top 15 Feature Coefficients\n(Logistic Regression)")
    ax.set_xlabel("Absolute Coefficient")

plt.tight_layout()
plt.savefig('model_deepdive.png', bbox_inches='tight', dpi=150, facecolor='#0a0f1e')
plt.close()
print("  ✓ Saved model_deepdive.png")


# ════════════════════════════════════════════════════════════
#  STEP 10 — SAVE BEST MODEL
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 10 — SAVING BEST MODEL")
print("="*60)

# Save model + scaler for deployment
joblib.dump(best['model'], 'best_model.pkl')
joblib.dump(scaler,        'scaler.pkl')
print(f"\n  ✓ Model saved  → best_model.pkl  ({best_name})")
print(f"  ✓ Scaler saved → scaler.pkl")

# Save model comparison summary to CSV
summary = pd.DataFrame([
    {
        "Model"    : name,
        "Accuracy" : round(r["accuracy"],  4),
        "Precision": round(r["precision"], 4),
        "Recall"   : round(r["recall"],    4),
        "F1"       : round(r["f1"],        4),
        "ROC_AUC"  : round(r["roc_auc"],   4),
        "CV_AUC"   : round(r["cv_auc_mean"],4),
    }
    for name, r in results.items()
])
summary.to_csv('model_comparison.csv', index=False)
print(f"  ✓ Summary saved → model_comparison.csv")

print(f"\n  {'='*60}")
print(f"  FINAL RESULTS SUMMARY")
print(f"  {'='*60}")
print(f"\n{summary.to_string(index=False)}")

print(f"\n  🏆 Best Model : {best_name}")
print(f"     ROC-AUC    : {best['roc_auc']:.4f}")
print(f"     Recall     : {best['recall']:.4f}  ← catching {int(best['recall']*y_test.sum())} of {y_test.sum()} actual churners")
print(f"\n  Files generated:")
print(f"    model_comparison.png")
print(f"    model_deepdive.png")
print(f"    model_comparison.csv")
print(f"    best_model.pkl")
print(f"    scaler.pkl")
print(f"  {'='*60}\n")


