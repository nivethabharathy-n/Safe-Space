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
