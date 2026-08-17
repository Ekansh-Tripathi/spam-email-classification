import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# =========================================================
# Configuration
# =========================================================

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 8
RANDOM_STATE = 42


# =========================================================
# 1. Load training data
# =========================================================

df = pd.read_csv("data/train.csv")

print("=" * 60)
print("ORIGINAL TRAINING DATA")
print("=" * 60)

print("Total training samples:", len(df))
print(df["Category"].value_counts())


# =========================================================
# 2. Convert labels
# =========================================================

label_map = {
    "ham": 0,
    "spam": 1
}

df["label"] = df["Category"].map(label_map)


# =========================================================
# 3. Train / Validation Split
# =========================================================

train_df, val_df = train_test_split(
    df,
    test_size=0.10,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)


print("\n" + "=" * 60)
print("DISTILBERT TRAIN / VALIDATION SPLIT")
print("=" * 60)

print("Training samples  :", len(train_df))
print("Validation samples:", len(val_df))

print("\nTraining distribution:")
print(train_df["Category"].value_counts())

print("\nValidation distribution:")
print(val_df["Category"].value_counts())


# =========================================================
# 4. Load tokenizer
# =========================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# =========================================================
# 5. Custom PyTorch Dataset
# =========================================================

class SpamDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):
        self.texts = dataframe["Message"].tolist()
        self.labels = dataframe["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        text = str(self.texts[index])
        label = self.labels[index]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }

        return item


# =========================================================
# 6. Create PyTorch datasets
# =========================================================

train_dataset = SpamDataset(
    train_df,
    tokenizer,
    MAX_LENGTH
)

val_dataset = SpamDataset(
    val_df,
    tokenizer,
    MAX_LENGTH
)


# =========================================================
# 7. Create DataLoaders
# =========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =========================================================
# 8. Test one batch
# =========================================================

batch = next(iter(train_loader))


print("\n" + "=" * 60)
print("DATALOADER CHECK")
print("=" * 60)

print("Input IDs shape     :", batch["input_ids"].shape)
print("Attention mask shape:", batch["attention_mask"].shape)
print("Labels shape        :", batch["labels"].shape)

print("\nFirst batch labels:")
print(batch["labels"])

print("\nFirst input IDs:")
print(batch["input_ids"][0])

print("\n" + "=" * 60)
print("DISTILBERT DATA PIPELINE READY")
print("=" * 60)