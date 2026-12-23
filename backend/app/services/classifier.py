"""Loads the fine-tuned DistilBERT model and classifies messages (module 9)."""
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger("safespace.classifier")

DEFAULT_LABELS = ["non_harassing", "insult", "identity_abuse", "threat", "sexual"]
# When a threshold rule fires for several classes, the most serious one wins.
PRIORITY = ["threat", "sexual", "identity_abuse", "insult"]


@dataclass
class Prediction:
    category: str
    confidence: float
    probabilities: Dict[str, float]


class ModelNotReady(RuntimeError):
    """Raised when no trained model has been loaded."""


class TransformerClassifier:
    def __init__(self, model_dir: Path, thresholds: Optional[Dict[str, float]] = None):
        self.model_dir = Path(model_dir)
        self.thresholds = thresholds or {}
        self.labels: List[str] = list(DEFAULT_LABELS)
        self.max_len = 128
        self._model = None
        self._tok = None
        self._torch = None
        self.error: Optional[str] = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        """Load the model once. Returns False (and records why) if it cannot be loaded."""
        try:
            if not (self.model_dir / "config.json").exists():
                self.error = f"no model found in {self.model_dir}"
                log.warning(self.error)
                return False
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            meta_path = self.model_dir / "safespace_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.labels = meta.get("labels", self.labels)
                self.max_len = int(meta.get("max_len", self.max_len))
            self._tok = AutoTokenizer.from_pretrained(str(self.model_dir))
            self._model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
            self._model.eval()
            self._torch = torch
            if self._model.config.num_labels != len(self.labels):
                raise ValueError("model has %d outputs but %d labels" % (self._model.config.num_labels, len(self.labels)))
            self.error = None
            log.info("model loaded from %s", self.model_dir)
            return True
        except Exception as exc:  # keep the API alive; report via /health
            self._model = None
            self.error = f"{type(exc).__name__}: {exc}"
            log.error("model load failed: %s", self.error)
            return False

    def predict(self, texts: List[str]) -> List[Prediction]:
        if not self.ready:
            raise ModelNotReady(self.error or "model not loaded")
        torch = self._torch
        out: List[Prediction] = []
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            enc = self._tok(batch, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1).cpu().tolist()
            for row in probs:
                out.append(self._decide(row))
        return out

    def _decide(self, row: List[float]) -> Prediction:
        probs = {lab: round(float(p), 4) for lab, p in zip(self.labels, row)}
        best = max(range(len(row)), key=lambda k: row[k])
        cat = self.labels[best]
        for lab in PRIORITY:  # optional, validation-tuned thresholds
            thr = self.thresholds.get(lab)
            if thr is not None and lab in probs and probs[lab] >= thr:
                cat = lab
                break
        return Prediction(category=cat, confidence=round(float(probs[cat]), 4), probabilities=probs)


class OnnxClassifier(TransformerClassifier):
    """Runs the exported ONNX model. Needs no torch, so it is small enough for serverless hosting."""

    def load(self) -> bool:
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            meta_path = self.model_dir / "safespace_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.labels = meta.get("labels", self.labels)
                self.max_len = int(meta.get("max_len", self.max_len))
            tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            tok.enable_truncation(max_length=self.max_len)
            tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
            session = ort.InferenceSession(str(self.model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
            outputs = session.get_outputs()[0].shape[-1]
            if outputs != len(self.labels):
                raise ValueError("model has %s outputs but %d labels" % (outputs, len(self.labels)))
            self._np, self._tok, self._model = np, tok, session
            self.error = None
            log.info("ONNX model loaded from %s", self.model_dir)
            return True
        except Exception as exc:  # keep the API alive; report via /health
            self._model = None
            self.error = f"{type(exc).__name__}: {exc}"
            log.error("model load failed: %s", self.error)
            return False

    def predict(self, texts: List[str]) -> List[Prediction]:
        if not self.ready:
            raise ModelNotReady(self.error or "model not loaded")
        np = self._np
        out: List[Prediction] = []
        for i in range(0, len(texts), 32):
            enc = self._tok.encode_batch(list(texts[i : i + 32]))
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            logits = self._model.run(None, feed)[0]
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            for row in (exp / exp.sum(axis=-1, keepdims=True)).tolist():
                out.append(self._decide(row))
        return out


def make_classifier(model_dir: Path, thresholds: Optional[Dict[str, float]] = None) -> TransformerClassifier:
    """Use model.onnx when it is present, otherwise the original torch model."""
    cls = OnnxClassifier if (Path(model_dir) / "model.onnx").exists() else TransformerClassifier
    return cls(model_dir, thresholds)
