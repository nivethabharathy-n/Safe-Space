"""Shrink the trained model for web hosting. Run from the project root:
    python ml/scripts/export_onnx.py
Reads  backend/models/safespace_distilbert/model.safetensors
Writes backend/models/safespace_distilbert/model.onnx (8-bit, under GitHub's 100 MB limit)
"""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "backend" / "models" / "safespace_distilbert"
TEST_CSV = ROOT / "ml" / "data" / "test.csv"
OUT = MODEL_DIR / "model.onnx"

meta = json.loads((MODEL_DIR / "safespace_meta.json").read_text(encoding="utf-8"))
labels, max_len = meta["labels"], meta["max_len"]
tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), attn_implementation="eager").eval()
model.config.return_dict = False

sample = tok(["hello there", "a slightly longer example message"], padding=True, return_tensors="pt")
with tempfile.TemporaryDirectory() as tmp:
    full = Path(tmp) / "full.onnx"
    torch.onnx.export(
        model, (sample["input_ids"], sample["attention_mask"]), str(full),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False)
    quantize_dynamic(str(full), str(OUT), weight_type=QuantType.QInt8)
print(f"Saved {OUT}  ({OUT.stat().st_size / 1e6:.0f} MB)")

# Check that the small model still behaves like the original.
if TEST_CSV.exists():
    with open(TEST_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    texts, truth = [r["text"] for r in rows], [r["label"] for r in rows]
else:
    texts, truth = ["hello, how are you?", "you are a stupid idiot", "I will find you and hurt you",
                    "see you at college tomorrow", "nobody likes your kind"], None

session = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
before, after = [], []
print(f"Comparing on {len(texts)} messages...")
for i in range(0, len(texts), 32):
    enc = tok(texts[i : i + 32], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    with torch.no_grad():
        before += model(enc["input_ids"], enc["attention_mask"])[0].argmax(-1).tolist()
    feed = {k: enc[k].numpy().astype(np.int64) for k in ("input_ids", "attention_mask")}
    after += session.run(None, feed)[0].argmax(-1).tolist()

agree = float(np.mean(np.array(before) == np.array(after)))
print(f"Small model agrees with the original on {agree:.1%} of messages.")
if truth:
    from sklearn.metrics import classification_report
    for name, pred in (("ORIGINAL", before), ("SMALL (the one on the website)", after)):
        print("\n" + name)
        print(classification_report(truth, [labels[p] for p in pred], labels=labels, digits=3, zero_division=0))
