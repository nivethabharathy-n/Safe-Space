import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.classifier import ModelNotReady, Prediction

LABELS = ["non_harassing", "insult", "identity_abuse", "threat", "sexual"]


class FakeClassifier:
    """Keyword stand-in so the API logic can be tested without the real model."""
    ready = True
    error = None

    def predict(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            if "kill" in low or "hurt you" in low:
                cat = "threat"
            elif "nude" in low or "sexy" in low:
                cat = "sexual"
            elif "your kind" in low:
                cat = "identity_abuse"
            elif "idiot" in low or "stupid" in low:
                cat = "insult"
            else:
                cat = "non_harassing"
            probs = {l: 0.02 for l in LABELS}
            probs[cat] = 0.92
            out.append(Prediction(cat, 0.92, probs))
        return out


class NotReady:
    ready = False
    error = "no model"

    def predict(self, texts):
        raise ModelNotReady("no model")

    def load(self):
        return False


@pytest.fixture
def settings(tmp_path):
    return Settings(db_path=tmp_path / "t.db", admin_api_key="secret", model_dir=tmp_path / "none")


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, classifier=FakeClassifier())) as c:
        yield c


@pytest.fixture
def client_no_model(settings):
    with TestClient(create_app(settings, classifier=NotReady())) as c:
        yield c
