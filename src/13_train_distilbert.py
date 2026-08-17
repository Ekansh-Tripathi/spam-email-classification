import time
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 8

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

EPOCHS = 3

RANDOM_STATE = 42


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DEVICE")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("data/train.csv")

label_map = {
    "ham": 0,
    "spam": 1
}

df["label"] = df["Category"].map(label_map)


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

train_df, val_df = train_test_split(
    df,
    test_size=0.10,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)


print("\n" + "=" * 60)
print("DATA SPLIT")
print("=" * 60)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))


# =========================================================
# TOKENIZER
# =========================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# =========================================================
# CUSTOM PYTORCH DATASET
# =========================================================

class SpamDataset(Dataset):

    def __init__(
        self,
        dataframe,
        tokenizer,
        max_length
    ):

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

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                label,
                dtype=torch.long
            )
        }


# =========================================================
# DATASETS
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
# DATALOADERS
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
# LOAD DISTILBERT
# =========================================================

print("\n" + "=" * 60)
print("LOADING DISTILBERT")
print("=" * 60)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)


# =========================================================
# FREEZE FIRST FOUR LAYERS
# =========================================================

for param in model.distilbert.parameters():

    param.requires_grad = False


# =========================================================
# UNFREEZE LAST TWO LAYERS
# =========================================================

for layer in model.distilbert.transformer.layer[-2:]:

    for param in layer.parameters():

        param.requires_grad = True


# =========================================================
# CLASSIFICATION HEAD
# =========================================================

for param in model.pre_classifier.parameters():

    param.requires_grad = True


for param in model.classifier.parameters():

    param.requires_grad = True


# =========================================================
# MOVE MODEL TO GPU
# =========================================================

model = model.to(device)


# =========================================================
# OPTIMIZER
# =========================================================

optimizer = torch.optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# =========================================================
# TRAINING HISTORY
# =========================================================

history = {
    "epoch": [],
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": [],
    "epoch_time": []
}


# =========================================================
# TRAINING LOOP
# =========================================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

total_training_start = time.time()


for epoch in range(EPOCHS):

    epoch_start = time.time()

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
    )

    # -----------------------------------------------------
    # TRAIN MODE
    # -----------------------------------------------------

    model.train()

    total_train_loss = 0.0

    train_predictions = []
    train_true_labels = []


    for batch_index, batch in enumerate(train_loader):

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"].to(device)


        # -------------------------------------------------
        # Clear gradients
        # -------------------------------------------------

        optimizer.zero_grad()


        # -------------------------------------------------
        # Forward pass
        # -------------------------------------------------

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )


        loss = outputs.loss

        logits = outputs.logits


        # -------------------------------------------------
        # Backward pass
        # -------------------------------------------------

        loss.backward()


        # -------------------------------------------------
        # Update parameters
        # -------------------------------------------------

        optimizer.step()


        # -------------------------------------------------
        # Store loss
        # -------------------------------------------------

        total_train_loss += loss.item()


        # -------------------------------------------------
        # Store predictions
        # -------------------------------------------------

        predictions = torch.argmax(
            logits,
            dim=1
        )

        train_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        train_true_labels.extend(
            labels.detach().cpu().numpy()
        )


        # -------------------------------------------------
        # Progress
        # -------------------------------------------------

        if (batch_index + 1) % 50 == 0:

            print(
                f"Batch {batch_index + 1}/{len(train_loader)}"
            )


    # -----------------------------------------------------
    # TRAIN METRICS
    # -----------------------------------------------------

    train_loss = (
        total_train_loss / len(train_loader)
    )

    train_accuracy = accuracy_score(
        train_true_labels,
        train_predictions
    )


    # =====================================================
    # VALIDATION
    # =====================================================

    model.eval()

    total_val_loss = 0.0

    val_predictions = []
    val_true_labels = []


    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            labels = batch["labels"].to(device)


            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )


            loss = outputs.loss

            logits = outputs.logits


            total_val_loss += loss.item()


            predictions = torch.argmax(
                logits,
                dim=1
            )


            val_predictions.extend(
                predictions.cpu().numpy()
            )

            val_true_labels.extend(
                labels.cpu().numpy()
            )


    # -----------------------------------------------------
    # VALIDATION METRICS
    # -----------------------------------------------------

    val_loss = (
        total_val_loss / len(val_loader)
    )

    val_accuracy = accuracy_score(
        val_true_labels,
        val_predictions
    )


    # -----------------------------------------------------
    # Epoch time
    # -----------------------------------------------------

    epoch_time = time.time() - epoch_start


    # -----------------------------------------------------
    # Store history
    # -----------------------------------------------------

    history["epoch"].append(
        epoch + 1
    )

    history["train_loss"].append(
        train_loss
    )

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_loss"].append(
        val_loss
    )

    history["val_accuracy"].append(
        val_accuracy
    )

    history["epoch_time"].append(
        epoch_time
    )


    # -----------------------------------------------------
    # Print results
    # -----------------------------------------------------

    print("\nEpoch Results")

    print(
        "Train Loss     :",
        round(train_loss, 4)
    )

    print(
        "Train Accuracy :",
        round(train_accuracy, 4)
    )

    print(
        "Val Loss       :",
        round(val_loss, 4)
    )

    print(
        "Val Accuracy   :",
        round(val_accuracy, 4)
    )

    print(
        "Epoch Time     :",
        round(epoch_time, 2),
        "seconds"
    )


# =========================================================
# TOTAL TRAINING TIME
# =========================================================

total_training_time = (
    time.time() - total_training_start
)


print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    "Total training time:",
    round(total_training_time, 2),
    "seconds"
)


# =========================================================
# SAVE TRAINING HISTORY
# =========================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    "results/distilbert_training_history.csv",
    index=False
)


# =========================================================
# SAVE MODEL
# =========================================================

torch.save(
    model.state_dict(),
    "models/distilbert_spam_classifier.pt"
)


print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)

print(
    "results/distilbert_training_history.csv"
)

print(
    "models/distilbert_spam_classifier.pt"
)