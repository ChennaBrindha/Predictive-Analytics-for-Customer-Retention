# ============================================================
#  FILE A  |  XGBOOST HYPERPARAMETER TUNING WITH OPTUNA
#  Job: find the best hyperparameters. Nothing else.
#
#  Input  : telco_churn_features.csv
#  Output : best_xgb_params.json     (hyperparameters only)
#           y_prob_xgb.npy           (probabilities → for threshold tuning)
#           y_test.npy               (true labels   → for threshold tuning)
#           optuna_tuning_history.png
#
#  Install: pip install optuna
#  Run next: threshold_tuning.py (File B)
# ============================================================

import json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


# ════════════════════════════════════════════════════════════
#  STEP 1 — LOAD DATA
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1 — LOAD DATA")
print("="*60)

df = pd.read_csv('telco_churn_features.csv')
X  = df.drop('Churn', axis=1)
y  = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

spw = (y_train == 0).sum() / (y_train == 1).sum()
print(f"  Shape           : {df.shape}")
print(f"  Train/Test      : {len(X_train)} / {len(X_test)}")
print(f"  scale_pos_weight: {spw:.2f}")


# ════════════════════════════════════════════════════════════
#  STEP 2 — OBJECTIVE FUNCTION
#  Optuna calls this once per trial with a new param combo.
#  We return mean 5-fold CV ROC-AUC — Optuna tries to maximise it.
# ════════════════════════════════════════════════════════════
def objective(trial):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators",  100, 600),
        "max_depth":         trial.suggest_int("max_depth",       3,  10),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 20),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3,  log=True),
        "reg_alpha":         trial.suggest_float("reg_alpha",     1e-8, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda",    1e-8, 10.0, log=True),
        "gamma":             trial.suggest_float("gamma",         0.0,  5.0),
        "subsample":         trial.suggest_float("subsample",     0.5,  1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.4, 1.0),
        "scale_pos_weight":  spw,
        "eval_metric":       "logloss",
        "random_state":      42,
        "n_jobs":            -1,
        "tree_method":       "hist",
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        XGBClassifier(**params), X_train, y_train,
        cv=cv, scoring="roc_auc", n_jobs=-1
    )
    return scores.mean()


# ════════════════════════════════════════════════════════════
#  STEP 3 — RUN THE STUDY
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2 — OPTUNA STUDY  (100 trials, maximise ROC-AUC)")
print("="*60)

study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5),
)

def progress_cb(study, trial):
    if trial.number % 10 == 0:
        print(f"  Trial {trial.number:>3}  |  best AUC so far: {study.best_value:.4f}")

study.optimize(objective, n_trials=100, callbacks=[progress_cb])


# ════════════════════════════════════════════════════════════
#  STEP 4 — BEST TRIAL RESULTS
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3 — BEST TRIAL")
print("="*60)

best = study.best_trial
print(f"\n  Best CV ROC-AUC : {best.value:.4f}")
print(f"  Trial number    : {best.number}")
print(f"\n  Best hyperparameters:")
for k, v in best.params.items():
    print(f"    {k:<24} {v}")


# ════════════════════════════════════════════════════════════
#  STEP 5 — RETRAIN ONCE WITH BEST PARAMS
#  (this is the ONLY model training in this file)
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4 — RETRAIN ON FULL TRAIN SET")
print("="*60)

best_params = {**best.params, "scale_pos_weight": spw,
               "eval_metric": "logloss", "random_state": 42,
               "n_jobs": -1, "tree_method": "hist"}

tuned_xgb = XGBClassifier(**best_params)
tuned_xgb.fit(X_train, y_train)

y_prob_tuned = tuned_xgb.predict_proba(X_test)[:, 1]
test_auc     = roc_auc_score(y_test, y_prob_tuned)
print(f"\n  Tuned XGBoost — Test ROC-AUC : {test_auc:.4f}")

# Baseline comparison (File 4 default settings) — for reference only
baseline_xgb = XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=spw, eval_metric='logloss',
    random_state=42, n_jobs=-1
)
baseline_xgb.fit(X_train, y_train)
baseline_auc = roc_auc_score(y_test, baseline_xgb.predict_proba(X_test)[:, 1])
print(f"  Baseline XGBoost (File 4)    : {baseline_auc:.4f}")
print(f"  Improvement                  : +{(test_auc - baseline_auc)*100:.2f}pp AUC")


# ════════════════════════════════════════════════════════════
#  STEP 6 — SAVE EVERYTHING THE NEXT FILE NEEDS
#  best_xgb_params.json → hyperparameters only (no threshold!)
#  y_prob_xgb.npy       → probabilities for threshold tuning
#  y_test.npy           → true labels for threshold tuning
# ════════════════════════════════════════════════════════════
with open("best_xgb_params.json", "w") as f:
    json.dump(best_params, f, indent=2)

np.save("y_prob_xgb.npy", y_prob_tuned)
np.save("y_test.npy", y_test.values)

print(f"\n  ✓ Saved best_xgb_params.json  (hyperparameters)")
print(f"  ✓ Saved y_prob_xgb.npy        (probabilities, for File B)")
print(f"  ✓ Saved y_test.npy            (true labels, for File B)")


# ════════════════════════════════════════════════════════════
#  STEP 7 — PLOT: OPTIMISATION HISTORY
# ════════════════════════════════════════════════════════════
plt.rcParams.update({
    "figure.facecolor": "#0a0f1e", "axes.facecolor":  "#111827",
    "axes.edgecolor":   "#1e2d45", "axes.labelcolor": "#94a3b8",
    "xtick.color":      "#64748b", "ytick.color":     "#64748b",
    "text.color":       "#e2e8f0", "grid.color":      "#1e2d45",
    "grid.linestyle":   "--",      "grid.alpha":      0.5,
})

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor="#0a0f1e")
fig.suptitle("Optuna — XGBoost Tuning History", fontsize=14,
             fontweight="bold", color="#e2e8f0")

trial_values = [t.value for t in study.trials]
running_best = pd.Series(trial_values).cummax().tolist()

ax = axes[0]
ax.scatter(range(len(trial_values)), trial_values,
           color="#818cf8", alpha=0.4, s=18, label="Trial AUC")
ax.plot(running_best, color="#38bdf8", lw=2, label="Running best")
ax.axhline(test_auc,     color="#f59e0b", lw=1.5, ls="--",
           label=f"Tuned test AUC {test_auc:.3f}")
ax.axhline(baseline_auc, color="#10b981", lw=1.5, ls=":",
           label=f"Baseline AUC  {baseline_auc:.3f}")
ax.set_title("Optimisation history")
ax.set_xlabel("Trial")
ax.set_ylabel("CV ROC-AUC")
ax.legend(fontsize=8)

importances = optuna.importance.get_param_importances(study)
names  = list(importances.keys())[:10]
values = [importances[n] for n in names]

ax2 = axes[1]
colors = ["#f59e0b" if v == max(values) else "#818cf8" for v in values]
ax2.barh(names[::-1], values[::-1], color=colors[::-1], alpha=0.85)
ax2.set_title("Hyperparameter importances\n(which params matter most)")
ax2.set_xlabel("Relative importance")

plt.tight_layout()
plt.savefig("optuna_tuning_history.png", bbox_inches="tight",
            dpi=150, facecolor="#0a0f1e")
plt.close()
print("  ✓ Saved optuna_tuning_history.png")

print(f"""
  ══════════════════════════════════════════════════════════
  THIS FILE'S JOB IS DONE.
  Next: run threshold_tuning.py — it loads y_prob_xgb.npy
  and y_test.npy, no retraining needed.
  ══════════════════════════════════════════════════════════
""")