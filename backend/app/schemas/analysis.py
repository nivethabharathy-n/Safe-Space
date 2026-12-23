"""Request and response models."""
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

Category = Literal["non_harassing", "insult", "identity_abuse", "threat", "sexual"]
Severity = Literal["none", "low", "medium", "high"]
MAX_TEXT = 5000


def _clean(v: str) -> str:
    v = " ".join(v.split())
    if not v:
        raise ValueError("text must not be empty")
    return v


class AnalyzeRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT)

    @field_validator("text")
    @classmethod
    def _v(cls, v: str) -> str:
        return _clean(v)


class ConversationMessage(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT)
    sender: Optional[str] = Field(default=None, max_length=64)
    sent_at: Optional[float] = Field(default=None, description="Unix time in seconds (optional)")

    @field_validator("text")
    @classmethod
    def _v(cls, v: str) -> str:
        return _clean(v)


class ConversationRequest(BaseModel):
    messages: List[ConversationMessage] = Field(..., min_length=1, max_length=200)


class Explanation(BaseModel):
    summary: str
    top_categories: List[Dict[str, float]]


class Guidance(BaseModel):
    headline: str
    steps: List[str]
    prevention: List[str]
    help_resources: List[str]
    disclaimer: str


class AnalyzeResponse(BaseModel):
    event_id: Optional[int]
    category: Category
    confidence: float
    probabilities: Dict[str, float]
    severity: Severity
    severity_score: int
    show_warning: bool
    explanation: Explanation
    guidance: Guidance


class MessageResult(BaseModel):
    index: int
    sender: Optional[str]
    category: Category
    confidence: float
    severity: Severity
    severity_score: int


class ContextIndicators(BaseModel):
    repetition: bool
    escalation: bool
    threat_after_abuse: bool
    sustained_pattern: bool
    burst: bool
    harassing_messages: int
    total_messages: int
    notes: List[str]


class ConversationResponse(BaseModel):
    event_id: Optional[int]
    messages: List[MessageResult]
    context: ContextIndicators
    overall_severity: Severity
    overall_score: int
    show_warning: bool
    explanation: Explanation
    guidance: Guidance


class FeedbackRequest(BaseModel):
    event_id: int = Field(..., ge=1)
    is_correct: bool
    suggested_category: Optional[Category] = None


class FeedbackResponse(BaseModel):
    status: str
