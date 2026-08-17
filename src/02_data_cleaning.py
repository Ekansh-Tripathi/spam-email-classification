import pandas as pd

DATA_PATH = "data/email.csv"
OUTPUT_PATH = "data/clean_email.csv"

# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("ORIGINAL DATASET")
print("=" * 60)
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ---------------------------------------------------------
# 2. Remove invalid categories
# ---------------------------------------------------------

valid_categories = ["ham", "spam"]

df = df[df["Category"].isin(valid_categories)].copy()

print("\n" + "=" * 60)
print("AFTER REMOVING INVALID CATEGORIES")
print("=" * 60)
print("Rows:", len(df))


# ---------------------------------------------------------
# 3. Remove exact duplicate rows
# ---------------------------------------------------------

before_duplicates = len(df)

df = df.drop_duplicates().copy()

duplicates_removed = before_duplicates - len(df)

print("\n" + "=" * 60)
print("DUPLICATE REMOVAL")
print("=" * 60)
print("Duplicates removed:", duplicates_removed)
print("Rows remaining:", len(df))


# ---------------------------------------------------------
# 4. Remove empty messages
# ---------------------------------------------------------

df["Message"] = df["Message"].str.strip()

before_empty = len(df)

df = df[df["Message"] != ""].copy()

empty_removed = before_empty - len(df)

print("\n" + "=" * 60)
print("EMPTY MESSAGE REMOVAL")
print("=" * 60)
print("Empty messages removed:", empty_removed)


# ---------------------------------------------------------
# 5. Check final dataset
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL CLEAN DATASET")
print("=" * 60)

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nClass distribution:")
print(df["Category"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())


# ---------------------------------------------------------
# 6. Save cleaned dataset
# ---------------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 60)
print("DATASET SAVED")
print("=" * 60)

print("Saved to:", OUTPUT_PATH)