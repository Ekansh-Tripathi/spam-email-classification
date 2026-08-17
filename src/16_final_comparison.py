import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# LOAD RESULTS
# =========================================================

lr = pd.read_csv(
    "results/logistic_regression_results.csv"
)

nb = pd.read_csv(
    "results/naive_bayes_results.csv"
)

bert = pd.read_csv(
    "results/distilbert_results.csv"
)

results = pd.concat(
    [lr, nb, bert],
    ignore_index=True
)

print("=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(
    results[
        [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "Training_Time"
        ]
    ].to_string(index=False)
)


# =========================================================
# 1. METRIC COMPARISON
# =========================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]

plot_data = results.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)


plt.figure(figsize=(11, 6))

sns.barplot(
    data=plot_data,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title(
    "Performance Comparison of Spam Classification Models"
)

plt.xlabel("Evaluation Metric")
plt.ylabel("Score")

plt.ylim(0, 1.05)

plt.tight_layout()

plt.savefig(
    "results/final_metric_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =========================================================
# 2. TRAINING TIME COMPARISON
# =========================================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results,
    x="Model",
    y="Training_Time"
)

plt.title(
    "Training Time Comparison"
)

plt.xlabel("Model")
plt.ylabel("Training Time (seconds)")

plt.tight_layout()

plt.savefig(
    "results/final_training_time_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =========================================================
# 3. F1-SCORE COMPARISON
# =========================================================

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="F1-score"
)

plt.title(
    "F1-Score Comparison"
)

plt.xlabel("Model")
plt.ylabel("F1-score")

plt.ylim(0, 1.05)

plt.tight_layout()

plt.savefig(
    "results/final_f1_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =========================================================
# SAVE FINAL TABLE
# =========================================================

results.to_csv(
    "results/final_model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL RESULTS SAVED")
print("=" * 70)

print(
    "results/final_model_comparison.csv"
)

print(
    "results/final_metric_comparison.png"
)

print(
    "results/final_training_time_comparison.png"
)

print(
    "results/final_f1_comparison.png"
)