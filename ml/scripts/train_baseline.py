import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)

SEED = 42
DATA = os.path.join("ml", "data")
RESULTS = "results"
MODEL_DIR = os.path.join("ml", "model_registry")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

train = pd.read_csv(os.path.join(DATA, "train.csv"), keep_default_na=False)
val = pd.read_csv(os.path.join(DATA, "val.csv"), keep_default_na=False)
test = pd.read_csv(os.path.join(DATA, "test.csv"), keep_default_na=False)
labels = ["non_harassing", "insult", "identity_abuse", "threat", "sexual"]

print("Training TF-IDF + Logistic Regression baseline...")
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000,
                      sublinear_tf=True)
X_train = vec.fit_transform(train["text"])
clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                         random_state=SEED)
clf.fit(X_train, train["label"])


def evaluate(df, name):
    X = vec.transform(df["text"])
    start = time.time()
    pred = clf.predict(X)
    ms = (time.time() - start) / len(df) * 1000
    rep = classification_report(df["label"], pred, labels=labels,
                                digits=3, zero_division=0)
    summary = {
        "split": name,
        "accuracy": round(accuracy_score(df["label"], pred), 4),
        "macro_f1": round(f1_score(df["label"], pred, labels=labels,
                                   average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(df["label"], pred, labels=labels,
                                      average="weighted", zero_division=0), 4),
        "ms_per_message": round(ms, 4),
    }
    return pred, rep, summary


# Validation results are for choosing settings; test is reported once.
_, val_rep, val_sum = evaluate(val, "validation")
test_pred, test_rep, test_sum = evaluate(test, "test")

print("\nVALIDATION\n", val_rep, val_sum)
print("\nTEST\n", test_rep, test_sum)

with open(os.path.join(RESULTS, "baseline_report.txt"), "w") as f:
    f.write("VALIDATION\n" + val_rep + "\n" + json.dumps(val_sum) + "\n\n")
    f.write("TEST\n" + test_rep + "\n" + json.dumps(test_sum) + "\n")
with open(os.path.join(RESULTS, "baseline_metrics.json"), "w") as f:
    json.dump({"validation": val_sum, "test": test_sum}, f, indent=2)

cm = confusion_matrix(test["label"], test_pred, labels=labels)
fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Baseline (TF-IDF + LR) confusion matrix - test set")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "baseline_confusion_matrix.png"), dpi=200)

joblib.dump({"vectorizer": vec, "model": clf},
            os.path.join(MODEL_DIR, "baseline.joblib"))
print("\nSaved reports to results/ and model to ml/model_registry/")