import torch

from transformers import AutoModelForSequenceClassification


# =========================================================
# Configuration
# =========================================================

MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 2

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01


# =========================================================
# Device
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DEVICE INFORMATION")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================================================
# Load DistilBERT
# =========================================================

print("\n" + "=" * 60)
print("LOADING DISTILBERT")
print("=" * 60)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)


# =========================================================
# Layer Freezing
# =========================================================

# Freeze all DistilBERT parameters first

for param in model.distilbert.parameters():
    param.requires_grad = False


# Unfreeze the last two transformer layers

for layer in model.distilbert.transformer.layer[-2:]:
    for param in layer.parameters():
        param.requires_grad = True


# Classification head remains trainable

for param in model.pre_classifier.parameters():
    param.requires_grad = True

for param in model.classifier.parameters():
    param.requires_grad = True


# =========================================================
# Parameter Statistics
# =========================================================

total_parameters = 0
trainable_parameters = 0

for param in model.parameters():

    total_parameters += param.numel()

    if param.requires_grad:
        trainable_parameters += param.numel()


print("\n" + "=" * 60)
print("MODEL PARAMETER INFORMATION")
print("=" * 60)

print(
    "Total parameters:",
    f"{total_parameters:,}"
)

print(
    "Trainable parameters:",
    f"{trainable_parameters:,}"
)

print(
    "Frozen parameters:",
    f"{total_parameters - trainable_parameters:,}"
)

print(
    "Trainable percentage:",
    round(
        trainable_parameters / total_parameters * 100,
        2
    ),
    "%"
)


# =========================================================
# Move model to GPU
# =========================================================

model = model.to(device)


# =========================================================
# Optimizer
# =========================================================

optimizer = torch.optim.AdamW(
    filter(
        lambda parameter: parameter.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


print("\n" + "=" * 60)
print("TRAINING CONFIGURATION")
print("=" * 60)

print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Frozen transformer layers: 4")
print("Trainable transformer layers: 2")
print("Classification head: Trainable")

print("\n" + "=" * 60)
print("DISTILBERT MODEL READY")
print("=" * 60)