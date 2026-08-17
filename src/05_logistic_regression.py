import pandas as pd
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------
# 1. Load train and test data
# ---------------------------------------------------------

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

X_train = train_df["Message"]
y_train = train_df["Category"]

X_test = test_df["Message"]
y_test = test_df["Category"]


# ---------------------------------------------------------
# 2. Text preprocessing
# ---------------------------------------------------------

def preprocess_text(text):
    """
    Basic text normalization.

    We intentionally keep punctuation, numbers,
    and stopwords because they can carry useful
    information for spam detection.
    """

    text = str(text).lower()
    text = " ".join(text.split())

    return text


X_train_clean = X_train.apply(preprocess_text)
X_test_clean = X_test.apply(preprocess_text)


# ---------------------------------------------------------
# 3. TF-IDF Vectorization
# ---------------------------------------------------------

vectorizer = TfidfVectorizer(
    lowercase=False,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

start_vectorization = time.time()

X_train_tfidf = vectorizer.fit_transform(X_train_clean)
X_test_tfidf = vectorizer.transform(X_test_clean)

vectorization_time = time.time() - start_vectorization


print("=" * 60)
print("TF-IDF INFORMATION")
print("=" * 60)

print("Training samples:", X_train_tfidf.shape[0])
print("Testing samples :", X_test_tfidf.shape[0])
print("Number of TF-IDF features:", X_train_tfidf.shape[1])
print("Vectorization time:", round(vectorization_time, 4), "seconds")


# ---------------------------------------------------------
# 4. Logistic Regression
# ---------------------------------------------------------

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

start_training = time.time()

model.fit(X_train_tfidf, y_train)

training_time = time.time() - start_training


# ---------------------------------------------------------
# 5. Prediction
# ---------------------------------------------------------

y_pred = model.predict(X_test_tfidf)


# ---------------------------------------------------------
# 6. Evaluation
# ---------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="spam"
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="spam"
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="spam"
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
)


print("\n" + "=" * 60)
print("LOGISTIC REGRESSION RESULTS")
print("=" * 60)

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1-score :", round(f1, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["ham", "spam"]
    )
)

print("Training time:", round(training_time, 4), "seconds")


# ---------------------------------------------------------
# 7. Save results
# ---------------------------------------------------------

results = {
    "Model": "Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "Training_Time": training_time
}

results_df = pd.DataFrame([results])

results_df.to_csv(
    "results/logistic_regression_results.csv",
    index=False
)

print("\nResults saved to:")
print("results/logistic_regression_results.csv")