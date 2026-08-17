import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# Load training history
# ---------------------------------------------------------

history = pd.read_csv(
    "results/distilbert_training_history.csv"
)

print("=" * 60)
print("DISTILBERT TRAINING HISTORY")
print("=" * 60)

print(history.to_string(index=False))


# ---------------------------------------------------------
# Loss graph
# ---------------------------------------------------------

plt.figure(figsize=(9, 5))

sns.lineplot(
    data=history,
    x="epoch",
    y="train_loss",
    marker="o",
    label="Training Loss"
)

sns.lineplot(
    data=history,
    x="epoch",
    y="val_loss",
    marker="o",
    label="Validation Loss"
)

plt.title("DistilBERT Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(history["epoch"])

plt.tight_layout()

plt.savefig(
    "results/distilbert_loss_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------
# Accuracy graph
# ---------------------------------------------------------

plt.figure(figsize=(9, 5))

sns.lineplot(
    data=history,
    x="epoch",
    y="train_accuracy",
    marker="o",
    label="Training Accuracy"
)

sns.lineplot(
    data=history,
    x="epoch",
    y="val_accuracy",
    marker="o",
    label="Validation Accuracy"
)

plt.title("DistilBERT Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.xticks(history["epoch"])

plt.tight_layout()

plt.savefig(
    "results/distilbert_accuracy_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------
# Epoch training time
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.barplot(
    data=history,
    x="epoch",
    y="epoch_time"
)

plt.title("DistilBERT Training Time per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Time (seconds)")

plt.tight_layout()

plt.savefig(
    "results/distilbert_epoch_time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()