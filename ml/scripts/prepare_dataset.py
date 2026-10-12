import os
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
N_SAMPLE = 100000
OUT_DIR = os.path.join("ml", "data")
RESULTS_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("Downloading civil_comments (first run takes a few minutes)...")
ds = load_dataset("google/civil_comments", split="train")
df = ds.to_pandas().sample(n=N_SAMPLE, random_state=SEED)
report = {"sampled_rows": len(df)}


def to_label(row):
    # Priority order: most serious category first
    if row["threat"] >= 0.5:
        return "threat"
    if row["sexual_explicit"] >= 0.5:
        return "sexual"
    if row["identity_attack"] >= 0.5:
        return "identity_abuse"
    if row["insult"] >= 0.5:
        return "insult"
    if row["toxicity"] < 0.1:
        return "non_harassing"
    return None  # ambiguous: dropped


df["label"] = df.apply(to_label, axis=1)
df = df[["text", "label"]].dropna()
report["after_dropping_ambiguous"] = len(df)

df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]
before = len(df)
df = df.drop_duplicates(subset="text")
report["duplicates_removed"] = before - len(df)
report["final_rows"] = len(df)

train, temp = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=SEED)
val, test = train_test_split(temp, test_size=0.5, stratify=temp["label"], random_state=SEED)

train.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
val.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
test.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

lines = [f"{k}: {v}" for k, v in report.items()]
lines.append("\nLabel distribution (all):\n" + df["label"].value_counts().to_string())
lines.append("\nSplit sizes: train=%d val=%d test=%d" % (len(train), len(val), len(test)))
lines.append("\nMean text length (chars): %.1f" % df["text"].str.len().mean())
text = "\n".join(lines)
print(text)
with open(os.path.join(RESULTS_DIR, "dataset_report.txt"), "w") as f:
    f.write(text)