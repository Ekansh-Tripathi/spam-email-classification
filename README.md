from pathlib import Path

readme = r"""# 📧 Spam Email Classification — Traditional ML vs DistilBERT

A comparative Natural Language Processing (NLP) project that evaluates **traditional machine learning techniques** against a **transformer-based deep learning model** for binary spam email classification.

The project implements three classifiers:

- **Logistic Regression** with TF-IDF features
- **Naive Bayes** with TF-IDF features
- **DistilBERT** fine-tuned using PyTorch with a custom training loop

The objective is to understand the difference between classical feature engineering and contextual representation learning while comparing **classification performance and computational cost**.

---

## 📌 Project Objective

The goal of this project is to classify email messages into two categories:

- `ham` — legitimate/non-spam email
- `spam` — unwanted/spam email

The study compares:

1. **Traditional NLP + Machine Learning**
   - Text preprocessing
   - TF-IDF feature extraction
   - Logistic Regression
   - Naive Bayes

2. **Transformer-Based Deep Learning**
   - DistilBERT tokenizer
   - Pretrained `distilbert-base-uncased`
   - Partial layer freezing
   - PyTorch custom training loop
   - GPU-based fine-tuning

The models are evaluated using the same metrics to make the comparison consistent.

---

## 📊 Dataset

The project uses the **Spam Email Classification** dataset from Kaggle.

**Dataset:** Spam Email Classification  
**Source:** Kaggle — `ashfakyeafi/spam-email-classification`

### Dataset preprocessing

The original dataset contained **5,573 records**.

During data cleaning:

- 1 invalid category record was removed.
- 415 duplicate records were removed.
- No missing or empty messages were found.

After preprocessing:

| Category | Samples |
|---|---:|
| Ham | 4,516 |
| Spam | 641 |
| **Total** | **5,157** |

The dataset is imbalanced because legitimate emails are much more common than spam emails. Therefore, a **stratified 80:20 train-test split** was used to preserve a similar class distribution in both sets.

### Final split

| Dataset | Samples |
|---|---:|
| Training | 4,125 |
| Testing | 1,032 |

For DistilBERT, the training portion was further divided into training and validation sets:

| Dataset | Samples |
|---|---:|
| DistilBERT Training | 3,712 |
| Validation | 413 |
| Final Testing | 1,032 |

The final test set was kept separate and used only for model evaluation.

---

# 🏗️ Project Architecture

```text
                         Spam Email Dataset
                                │
                                ▼
                       Data Exploration
                                │
                                ▼
                         Data Cleaning
                                │
                                ▼
                     Stratified 80:20 Split
                         /              \
                        /                \
                       ▼                  ▼
             Traditional ML          DistilBERT
                    │                     │
              Text Processing        Tokenization
                    │                     │
                  TF-IDF             Max Length 128
                    │                     │
             ┌──────┴──────┐         Fine-Tuning
             ▼             ▼             │
       Logistic        Naive Bayes       ▼
       Regression                    PyTorch
             │                         Custom
             │                     Training Loop
             └──────────┬──────────────┘
                        ▼
                 Model Evaluation
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
       Metrics      Confusion      Training
     Comparison      Matrices        Cost