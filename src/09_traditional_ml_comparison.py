import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# Load saved results
# ---------------------------------------------------------

lr = pd.read_csv("results/logistic_regression_results.csv")
nb = pd.read_csv("results/naive_bayes_results.csv")

results = pd.concat([lr, nb], ignore_index=True)

print("\n" + "=" * 60)
print("TRADITIONAL ML MODEL COMPARISON")
print("=" * 60)

print(results.to_string(index=False))


# ---------------------------------------------------------
# Metric comparison
# ---------------------------------------------------------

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


plt.figure(figsize=(10, 6))

sns.barplot(
    data=plot_data,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title("Traditional Machine Learning Model Comparison")
plt.xlabel("Evaluation Metric")
plt.ylabel("Score")
plt.ylim(0, 1.05)

plt.tight_layout()

plt.savefig(
    "results/traditional_ml_metric_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------
# Training time comparison
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.barplot(
    data=results,
    x="Model",
    y="Training_Time"
)

plt.title("Traditional ML Training Time Comparison")
plt.xlabel("Model")
plt.ylabel("Training Time (seconds)")

plt.tight_layout()

plt.savefig(
    "results/traditional_ml_training_time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()