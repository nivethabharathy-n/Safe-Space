"""Context analysis across several messages (module 10). Rule-based; thresholds are our own choices."""
import re
from collections import Counter
from typing import List, Optional

from app.services import severity as sev


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def analyse(items: List[dict]) -> dict:
    """items: [{category, score, sender, sent_at, text}] in conversation order.

    The text is used only for an in-memory near-duplicate check and is never stored.
    """
    n = len(items)
    harassing = [it for it in items if it["category"] != "non_harassing"]
    h = len(harassing)
    notes: List[str] = []

    # repetition: same sender (or same thread if no sender) sends 3+ harassing messages, or repeats the same text
    per_sender = Counter(it["sender"] or "_" for it in harassing)
    dup = Counter(_norm(it["text"]) for it in harassing if _norm(it["text"]))
    repetition = (max(per_sender.values(), default=0) >= 3) or (max(dup.values(), default=0) >= 2)
    if repetition:
        notes.append("The same sender sent several harassing messages, or repeated a message.")

    # escalation: at least 3 harassing messages and the later half is clearly more severe than the earlier half
    escalation = False
    if h >= 3:
        scores = [it["score"] for it in harassing]
        mid = len(scores) // 2
        first, second = scores[:mid], scores[mid:]
        if sum(second) / len(second) - sum(first) / len(first) >= 15:
            escalation = True
            notes.append("Messages are getting more severe over time.")

    # threat after abuse: a threat comes after at least one earlier harassing message
    threat_after_abuse = False
    seen_abuse = False
    for it in items:
        if it["category"] == "threat" and seen_abuse:
            threat_after_abuse = True
            break
        if it["category"] != "non_harassing":
            seen_abuse = True
    if threat_after_abuse:
        notes.append("A threat appeared after earlier abusive messages.")

    # sustained pattern: at least 3 messages and half or more are harassing
    sustained_pattern = n >= 3 and h / n >= 0.5
    if sustained_pattern:
        notes.append("Half or more of the messages are harassing.")

    # burst: 3 harassing messages within 10 minutes (only if timestamps were supplied)
    burst = False
    times = sorted(it["sent_at"] for it in harassing if it.get("sent_at") is not None)
    for i in range(len(times) - 2):
        if times[i + 2] - times[i] <= 600:
            burst = True
            notes.append("Three or more harassing messages arrived within 10 minutes.")
            break

    flags = {
        "repetition": repetition,
        "escalation": escalation,
        "threat_after_abuse": threat_after_abuse,
        "sustained_pattern": sustained_pattern,
        "burst": burst,
    }
    max_score = max((it["score"] for it in items), default=0)
    score, level = sev.conversation_severity(max_score, flags)
    return {**flags, "harassing_messages": h, "total_messages": n, "notes": notes,
            "overall_score": score, "overall_severity": level}
