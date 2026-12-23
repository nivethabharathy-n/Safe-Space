import os


class Settings:
    APP_NAME = "Safe Space API"
    VERSION = "0.1.0"
    # Configurable maximum message length (characters)
    MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "2000"))
    # Frontend addresses allowed to call this API (CORS)
    ALLOWED_ORIGINS = os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173"
    ).split(",")


settings = Settings()