# ============================================================
#  FILE B  |  THRESHOLD TUNING
#  Job: find the best decision threshold. No training here.
#
#  Run AFTER tune_xgboost_optuna.py (File A)
#
#  Input  : y_prob_xgb.npy   (saved by File A)
#           y_test.npy       (saved by File A)
#  Output : threshold_analysis.png
#           best_threshold.json
# ============================================================

import json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    precision_recall_curve, confusion_matrix,
    f1_score, precision_score, recall_score
)

# ── Plot style ───────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0a0f1e", "axes.facecolor":  "#111827",
    "axes.edgecolor":   "#1e2d45", "axes.labelcolor": "#94a3b8",
    "xtick.color":      "#64748b", "ytick.color":     "#64748b",
    "text.color":       "#e2e8f0", "grid.color":      "#1e2d45",
    "grid.linestyle":   "--",      "grid.alpha":      0.5,
    "axes.titlecolor":  "#e2e8f0", "axes.titlesize":  12,
    "axes.titleweight": "bold",
})
C = {"blue": "#38bdf8", "green": "#10b981", "amber": "#f59e0b",
     "red":  "#ef4444", "gray": "#475569"}


# ════════════════════════════════════════════════════════════
#  STEP 1 — LOAD SAVED PROBABILITIES (no model, no retraining)
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1 — LOAD SAVED PROBABILITIES")
print("="*60)

y_prob = np.load('y_prob_xgb.npy')
y_test = np.load('y_test.npy')

print(f"  ✓ Loaded y_prob_xgb.npy — {len(y_prob)} customers")
print(f"  Churn rate in test : {y_test.mean()*100:.1f}%  ({y_test.sum()} churners)")


# ════════════════════════════════════════════════════════════
#  STEP 2 — SCAN ALL THRESHOLDS
#  For every possible cutoff, compute precision, recall, F1.
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2 — SCAN THRESHOLDS")
print("="*60)

precisions, recalls, pr_thresholds = precision_recall_curve(y_test, y_prob)
precisions = precisions[:-1]   # align array lengths
recalls    = recalls[:-1]

f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)

# Option A — maximise F1 (balanced choice)
idx_best_f1 = np.argmax(f1_scores)
thresh_f1   = pr_thresholds[idx_best_f1]

# Option B — maximise recall while precision stays >= 0.40
valid_mask = precisions >= 0.40
if valid_mask.any():
    idx_best_rec  = np.argmax(recalls * valid_mask)
    thresh_recall = pr_thresholds[idx_best_rec]
else:
    thresh_recall = thresh_f1
    print("  ⚠ No threshold meets precision>=0.40; using F1 threshold")

thresh_default = 0.50

print(f"\n  Default threshold    : {thresh_default:.2f}")
print(f"  Best F1 threshold    : {thresh_f1:.2f}  "
      f"(P={precisions[idx_best_f1]:.3f}  R={recalls[idx_best_f1]:.3f}  "
      f"F1={f1_scores[idx_best_f1]:.3f})")
if valid_mask.any():
    print(f"  Best Recall threshold: {thresh_recall:.2f}  "
          f"(P={precisions[idx_best_rec]:.3f}  R={recalls[idx_best_rec]:.3f}  "
          f"F1={f1_scores[idx_best_rec]:.3f})")


# ════════════════════════════════════════════════════════════
#  STEP 3 — METRICS AT EACH THRESHOLD
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3 — METRICS AT EACH THRESHOLD")
print("="*60)

def metrics_at(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred),
        "F1":        f1_score(y_true, y_pred),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Caught":      f"{tp}/{tp+fn} ({tp/(tp+fn)*100:.1f}%)",
        "FalseAlarms": fp,
    }

thresholds = {
    "Default (0.50)":                     thresh_default,
    f"Best F1 ({thresh_f1:.2f})":         thresh_f1,
    f"Best Recall ({thresh_recall:.2f})": thresh_recall,
}

rows = []
for label, t in thresholds.items():
    m = metrics_at(y_test, y_prob, t)
    rows.append({"Label": label, **m})
    print(f"\n  {label}")
    print(f"    Precision      : {m['Precision']:.4f}")
    print(f"    Recall         : {m['Recall']:.4f}")
    print(f"    F1             : {m['F1']:.4f}")
    print(f"    Churners caught: {m['Caught']}")
    print(f"    False alarms   : {m['FalseAlarms']}")


# ════════════════════════════════════════════════════════════
#  STEP 4 — BUSINESS COST ANALYSIS
#  Translate TP/FP into estimated $ impact so the threshold
#  choice is a business decision, not just a metric.
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4 — BUSINESS COST ANALYSIS")
print("="*60)

REVENUE_PER_CUSTOMER = 65   # avg monthly revenue ($) — change to your real number
RETENTION_OFFER_COST = 20   # cost per retention offer ($)
CHURN_MONTHS_LOST    = 12   # avg months of revenue lost per churner

print(f"\n  Revenue/customer/month : ${REVENUE_PER_CUSTOMER}")
print(f"  Retention offer cost   : ${RETENTION_OFFER_COST}")
print(f"  Months lost to churn   : {CHURN_MONTHS_LOST}")
print(f"\n  {'Threshold':<25} {'Revenue Saved':>14} {'Offer Cost':>12} {'Net Benefit':>12}")
print("  " + "─"*65)
for row in rows:
    rev  = row["TP"] * REVENUE_PER_CUSTOMER * CHURN_MONTHS_LOST
    cost = (row["TP"] + row["FP"]) * RETENTION_OFFER_COST
    net  = rev - cost
    print(f"  {row['Label']:<25} ${rev:>12,} ${cost:>11,} ${net:>11,}")


# ════════════════════════════════════════════════════════════
#  STEP 5 — SAVE CHOSEN THRESHOLD
#  Change which line is active to pick F1-optimal vs recall-optimal.
# ════════════════════════════════════════════════════════════
chosen_threshold = thresh_f1          # ← balanced choice (default)
# chosen_threshold = thresh_recall    # ← uncomment to prioritise catching churners

with open("best_threshold.json", "w") as f:
    json.dump({
        "chosen_threshold":   round(float(chosen_threshold), 4),
        "thresh_default":     0.50,
        "thresh_best_f1":     round(float(thresh_f1), 4),
        "thresh_best_recall": round(float(thresh_recall), 4),
    }, f, indent=2)
print(f"\n  ✓ Saved best_threshold.json  (chosen = {chosen_threshold:.2f})")


# ════════════════════════════════════════════════════════════
#  STEP 6 — PLOTS
# ════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 14), facecolor="#0a0f1e")
fig.suptitle("Telco Churn — Threshold Tuning Analysis",
             fontsize=15, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# Plot 1: Precision-Recall curve
ax0 = fig.add_subplot(gs[0, 0])
ax0.plot(recalls, precisions, color=C["blue"], lw=2, label="PR curve")
ax0.scatter(recalls[idx_best_f1], precisions[idx_best_f1],
            color=C["amber"], s=120, zorder=5, label=f"Best F1 @ {thresh_f1:.2f}")
if valid_mask.any():
    ax0.scatter(recalls[idx_best_rec], precisions[idx_best_rec],
                color=C["green"], s=120, zorder=5,
                label=f"Best Recall @ {thresh_recall:.2f}")
ax0.axhline(y_test.mean(), color=C["gray"], ls="--", lw=1,
            label=f"No-skill baseline ({y_test.mean():.2f})")
ax0.set_title("Precision-Recall Curve")
ax0.set_xlabel("Recall")
ax0.set_ylabel("Precision")
ax0.legend(fontsize=8)

# Plot 2: metrics vs threshold
ax1 = fig.add_subplot(gs[0, 1])
ax1.plot(pr_thresholds, f1_scores,  color=C["amber"], lw=2, label="F1")
ax1.plot(pr_thresholds, precisions, color=C["blue"],  lw=2, label="Precision")
ax1.plot(pr_thresholds, recalls,    color=C["green"], lw=2, label="Recall")
ax1.axvline(thresh_f1,      color=C["amber"], ls="--", lw=1.2,
            label=f"Best F1 @ {thresh_f1:.2f}")
ax1.axvline(thresh_default, color=C["gray"],  ls=":",  lw=1.2, label="Default 0.50")
if valid_mask.any():
    ax1.axvline(thresh_recall, color=C["green"], ls="--", lw=1.2,
                label=f"Best Recall @ {thresh_recall:.2f}")
ax1.set_title("Metrics vs Threshold")
ax1.set_xlabel("Threshold")
ax1.set_ylabel("Score")
ax1.set_xlim(0, 1)
ax1.legend(fontsize=7.5)

# Plot 3: score distribution by class
ax2 = fig.add_subplot(gs[0, 2])
ax2.hist(y_prob[y_test == 0], bins=40, alpha=0.6,
         color=C["green"], label="Non-churners", density=True)
ax2.hist(y_prob[y_test == 1], bins=40, alpha=0.6,
         color=C["red"],   label="Churners",     density=True)
ax2.axvline(thresh_default, color=C["gray"],  ls=":",  lw=1.5,
            label=f"Default {thresh_default:.2f}")
ax2.axvline(thresh_f1,      color=C["amber"], ls="--", lw=1.5,
            label=f"Best F1 {thresh_f1:.2f}")
if valid_mask.any():
    ax2.axvline(thresh_recall, color=C["green"], ls="--", lw=1.5,
                label=f"Best Recall {thresh_recall:.2f}")
ax2.set_title("Score Distribution by Class")
ax2.set_xlabel("Predicted Churn Probability")
ax2.set_ylabel("Density")
ax2.legend(fontsize=7.5)

# Plots 4-6: confusion matrices at each threshold
for i, (label, t) in enumerate(thresholds.items()):
    ax = fig.add_subplot(gs[1, i])
    y_pred = (y_prob >= t).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                linewidths=1, linecolor='#0a0f1e', cbar=False,
                xticklabels=['Retained', 'Churned'],
                yticklabels=['Retained', 'Churned'],
                annot_kws={'size': 13, 'weight': 'bold'})
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(f"{label}\n"
                 f"F1={f1_score(y_test,y_pred):.3f}  "
                 f"Recall={recall_score(y_test,y_pred):.3f}  "
                 f"(TP={tp}, FN={fn})")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")

plt.savefig('threshold_analysis.png', bbox_inches='tight',
            dpi=150, facecolor='#0a0f1e')
plt.close()
print("  ✓ Saved threshold_analysis.png")

print(f"""
  ══════════════════════════════════════════════════════════
  THIS FILE'S JOB IS DONE.
  best_threshold.json now holds the cutoff to use when
  scoring new customers with the tuned XGBoost model.
  ══════════════════════════════════════════════════════════
""")