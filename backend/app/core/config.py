"""Application settings, read from environment variables."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]  # the "backend" folder


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    app_name: str = "Safe Space"
    version: str = "1.0.0"
    model_dir: Path = field(default_factory=lambda: Path(os.getenv("SAFESPACE_MODEL_DIR", BASE_DIR / "models" / "safespace_distilbert")))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("SAFESPACE_DB_PATH",
        "/tmp/safespace.db" if os.getenv("VERCEL") else BASE_DIR / "data" / "safespace.db")))
    admin_api_key: str = field(default_factory=lambda: os.getenv("ADMIN_API_KEY", ""))
    allowed_origins: list = field(default_factory=lambda: [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()])
    store_events: bool = field(default_factory=lambda: _bool("STORE_EVENTS", True))
    max_text_chars: int = 5000
    max_conversation_messages: int = 200
    # Optional per-class probability thresholds, e.g. {"threat": 0.3}. Empty = plain argmax.
    # Choose values on the VALIDATION set only. Left empty because we have not tuned them.
    class_thresholds: dict = field(default_factory=lambda: json.loads(os.getenv("CLASS_THRESHOLDS", "{}")))


def get_settings() -> Settings:
    return Settings()
