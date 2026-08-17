import time
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_NAME = "distilbert-base-uncased"

MODEL_PATH = "models/distilbert_spam_classifier.pt"

MAX_LENGTH = 128

BATCH_SIZE = 8


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DISTILBERT FINAL EVALUATION")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# =========================================================
# LOAD TEST DATA
# =========================================================

test_df = pd.read_csv(
    "data/test.csv"
)

label_map = {
    "ham": 0,
    "spam": 1
}

test_df["label"] = test_df["Category"].map(
    label_map
)

print("\nTest samples:", len(test_df))

print("\nTest distribution:")
print(
    test_df["Category"].value_counts()
)


# =========================================================
# TOKENIZER
# =========================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# =========================================================
# DATASET
# =========================================================

class SpamTestDataset(Dataset):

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
            "input_ids": encoding[
                "input_ids"
            ].squeeze(0),

            "attention_mask": encoding[
                "attention_mask"
            ].squeeze(0),

            "labels": torch.tensor(
                label,
                dtype=torch.long
            )
        }


# =========================================================
# DATALOADER
# =========================================================

test_dataset = SpamTestDataset(
    test_df,
    tokenizer,
    MAX_LENGTH
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =========================================================
# LOAD MODEL
# =========================================================

print("\nLoading trained DistilBERT...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("Model loaded successfully.")


# =========================================================
# FINAL PREDICTION
# =========================================================

all_predictions = []

all_labels = []

inference_start = time.time()


with torch.no_grad():

    for batch in test_loader:

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch[
            "labels"
        ].to(device)


        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )


        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )


        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


inference_time = (
    time.time() - inference_start
)


# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    pos_label=1
)

recall = recall_score(
    all_labels,
    all_predictions,
    pos_label=1
)

f1 = f1_score(
    all_labels,
    all_predictions,
    pos_label=1
)


# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)


# =========================================================
# PRINT RESULTS
# =========================================================

print("\n" + "=" * 60)
print("DISTILBERT TEST RESULTS")
print("=" * 60)

print(
    "Accuracy :",
    round(accuracy, 4)
)

print(
    "Precision:",
    round(precision, 4)
)

print(
    "Recall   :",
    round(recall, 4)
)

print(
    "F1-score :",
    round(f1, 4)
)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "ham",
            "spam"
        ]
    )
)

print(
    "Inference time:",
    round(inference_time, 4),
    "seconds"
)


# =========================================================
# SAVE RESULTS
# =========================================================

results = {
    "Model": "DistilBERT",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "Training_Time": 84.66,
    "Inference_Time": inference_time
}

results_df = pd.DataFrame(
    [results]
)

results_df.to_csv(
    "results/distilbert_results.csv",
    index=False
)


# =========================================================
# CONFUSION MATRIX VISUALIZATION
# =========================================================

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=[
        "Ham",
        "Spam"
    ],
    yticklabels=[
        "Ham",
        "Spam"
    ]
)

plt.title(
    "DistilBERT - Confusion Matrix"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "Actual Label"
)

plt.tight_layout()

plt.savefig(
    "results/distilbert_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nResults saved to:")
print(
    "results/distilbert_results.csv"
)

print(
    "results/distilbert_confusion_matrix.png"
)