from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app.core.config import settings


class MessageRequest(BaseModel):
    text: str
    language: Optional[str] = Field(default=None, max_length=10)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message text must not be empty.")
        if len(value) > settings.MAX_MESSAGE_CHARS:
            raise ValueError(
                f"Message is too long (maximum {settings.MAX_MESSAGE_CHARS} characters)."
            )
        return value