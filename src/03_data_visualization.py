import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# Load cleaned dataset
# ---------------------------------------------------------

DATA_PATH = "data/clean_email.csv"

df = pd.read_csv(DATA_PATH)


# ---------------------------------------------------------
# Class distribution
# ---------------------------------------------------------

class_counts = df["Category"].value_counts()

print("\nClass Distribution:")
print(class_counts)

print("\nClass Percentage:")
print((class_counts / len(df) * 100).round(2))


# ---------------------------------------------------------
# Create visualization
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.barplot(
    x=class_counts.index,
    y=class_counts.values
)

plt.title("Spam vs Ham Class Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")

# Add values above bars
for i, value in enumerate(class_counts.values):
    plt.text(
        i,
        value + 50,
        str(value),
        ha="center",
        fontweight="bold"
    )

plt.tight_layout()

# Save graph
plt.savefig(
    "results/class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()