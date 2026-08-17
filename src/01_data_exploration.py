import pandas as pd

# Dataset path
DATA_PATH = "data/email.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(df.columns.tolist())

print("\n" + "=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)
print(df.dtypes)

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
df.info()

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\n" + "=" * 60)
print("DUPLICATE ROWS")
print("=" * 60)
print(df.duplicated().sum())

print("\n" + "=" * 60)
print("UNIQUE VALUES IN EACH COLUMN")
print("=" * 60)

for column in df.columns:
    print(f"\n{column}:")
    print("Number of unique values:", df[column].nunique())

    if df[column].nunique() <= 20:
        print("Unique values:", df[column].unique())

print("\n" + "=" * 60)
print("CATEGORY DISTRIBUTION")
print("=" * 60)
print(df["Category"].value_counts(dropna=False))


print("\n" + "=" * 60)
print("SUSPICIOUS CATEGORY ROWS")
print("=" * 60)

valid_categories = ["ham", "spam"]

suspicious_rows = df[~df["Category"].isin(valid_categories)]

print("Number of suspicious rows:", len(suspicious_rows))
print("\nSuspicious rows:")
print(suspicious_rows.to_string(index=False))


print("\n" + "=" * 60)
print("DUPLICATE ANALYSIS")
print("=" * 60)

duplicate_mask = df.duplicated(keep=False)

print("Total rows involved in duplicate groups:", duplicate_mask.sum())

print("\nSample duplicate rows:")
print(
    df[duplicate_mask]
    .sort_values(["Message", "Category"])
    .head(20)
    .to_string(index=False)
)


print("\n" + "=" * 60)
print("EMPTY / WHITESPACE MESSAGES")
print("=" * 60)

empty_messages = df["Message"].str.strip().eq("").sum()

print("Empty messages:", empty_messages)


print("\n" + "=" * 60)
print("MESSAGE LENGTH ANALYSIS")
print("=" * 60)

df["message_length"] = df["Message"].str.len()

print(df["message_length"].describe())