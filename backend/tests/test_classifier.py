"""Builds a tiny random DistilBERT so the real loading and prediction code is exercised (no download needed)."""
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from app.services.classifier import ModelNotReady, TransformerClassifier

LABELS = ["non_harassing", "insult", "identity_abuse", "threat", "sexual"]


@pytest.fixture
def tiny_model(tmp_path):
    from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "you", "idiot", "kill", "i", "will"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"), do_lower_case=True)
    cfg = DistilBertConfig(vocab_size=len(vocab), dim=16, hidden_dim=32, n_layers=1, n_heads=2,
                           max_position_embeddings=32, num_labels=5)
    DistilBertForSequenceClassification(cfg).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    (tmp_path / "safespace_meta.json").write_text(json.dumps({"labels": LABELS, "max_len": 16}), encoding="utf-8")
    return tmp_path


def test_missing_model_is_not_ready(tmp_path):
    clf = TransformerClassifier(tmp_path / "nothing")
    assert clf.load() is False and clf.ready is False and "no model" in clf.error
    with pytest.raises(ModelNotReady):
        clf.predict(["hi"])


def test_loads_and_predicts(tiny_model):
    clf = TransformerClassifier(tiny_model)
    assert clf.load() is True and clf.ready
    preds = clf.predict(["hello you", "i will kill you " * 20])
    assert len(preds) == 2
    for p in preds:
        assert p.category in LABELS and abs(sum(p.probabilities.values()) - 1) < 0.01


def test_threshold_overrides_argmax(tiny_model):
    clf = TransformerClassifier(tiny_model, thresholds={"threat": 0.0})
    clf.load()
    assert clf.predict(["hello"])[0].category == "threat"


def test_label_count_mismatch_is_reported(tiny_model):
    (tiny_model / "safespace_meta.json").write_text(json.dumps({"labels": LABELS[:3]}), encoding="utf-8")
    clf = TransformerClassifier(tiny_model)
    assert clf.load() is False and "outputs" in clf.error
