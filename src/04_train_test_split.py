import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# Load cleaned dataset
# ---------------------------------------------------------

DATA_PATH = "data/clean_email.csv"

df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------
# Separate features and labels
# ---------------------------------------------------------

X = df["Message"]
y = df["Category"]

# ---------------------------------------------------------
# Train-Test Split
# 80% Training / 20% Testing
# Stratified by category
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ---------------------------------------------------------
# Display split information
# ---------------------------------------------------------

print("=" * 60)
print("DATA SPLIT")
print("=" * 60)

print("Total samples :", len(df))
print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))

print("\n" + "=" * 60)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 60)

print(y_train.value_counts())
print("\nTraining percentages:")
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\n" + "=" * 60)
print("TESTING CLASS DISTRIBUTION")
print("=" * 60)

print(y_test.value_counts())
print("\nTesting percentages:")
print((y_test.value_counts(normalize=True) * 100).round(2))

# ---------------------------------------------------------
# Save split datasets
# ---------------------------------------------------------

train_df = pd.DataFrame({
    "Category": y_train,
    "Message": X_train
})

test_df = pd.DataFrame({
    "Category": y_test,
    "Message": X_test
})

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)

print("data/train.csv")
print("data/test.csv")