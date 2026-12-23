"""Severity assessment (module 11). A transparent rule score, NOT a validated clinical or legal measure."""
from typing import Tuple

BASE_WEIGHT = {"non_harassing": 0, "insult": 30, "identity_abuse": 50, "sexual": 60, "threat": 75}
CONTEXT_BONUS = {"repetition": 10, "escalation": 10, "threat_after_abuse": 15, "sustained_pattern": 10, "burst": 5}


def level_for(score: int) -> str:
    if score <= 0:
        return "none"
    if score < 40:
        return "low"
    if score < 65:
        return "medium"
    return "high"


def message_severity(category: str, confidence: float) -> Tuple[int, str]:
    """Base weight of the category, scaled from 60% to 100% by the model's confidence."""
    w = BASE_WEIGHT.get(category, 0)
    score = int(round(w * (0.6 + 0.4 * max(0.0, min(1.0, confidence)))))
    return score, level_for(score)


def conversation_severity(max_message_score: int, flags: dict) -> Tuple[int, str]:
    """Worst message score plus a bonus for each pattern found, capped at 100."""
    if max_message_score <= 0:
        return 0, "none"
    bonus = sum(CONTEXT_BONUS[k] for k, on in flags.items() if on and k in CONTEXT_BONUS)
    score = min(100, max_message_score + bonus)
    return score, level_for(score)
