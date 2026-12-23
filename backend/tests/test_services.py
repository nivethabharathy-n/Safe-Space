import json

from app.services import context, guidance, severity


def test_severity_levels():
    assert severity.message_severity("non_harassing", 0.99) == (0, "none")
    assert severity.message_severity("insult", 1.0)[1] == "low"
    assert severity.message_severity("threat", 1.0) == (75, "high")
    # lower confidence lowers the score
    assert severity.message_severity("threat", 0.5)[0] < 75


def test_conversation_score_is_capped():
    score, level = severity.conversation_severity(75, {k: True for k in severity.CONTEXT_BONUS})
    assert score == 100 and level == "high"
    assert severity.conversation_severity(0, {"repetition": True}) == (0, "none")


def _item(cat, score=0, sender=None, t=None, text="x"):
    return {"category": cat, "score": score, "sender": sender, "sent_at": t, "text": text}


def test_context_no_pattern_for_benign():
    r = context.analyse([_item("non_harassing", text=str(i)) for i in range(5)])
    assert not any([r["repetition"], r["escalation"], r["threat_after_abuse"], r["sustained_pattern"], r["burst"]])
    assert r["overall_severity"] == "none"


def test_context_duplicate_text_is_repetition():
    r = context.analyse([_item("insult", 30, text="You idiot!"), _item("insult", 30, text="you idiot")])
    assert r["repetition"] is True


def test_context_threat_first_is_not_threat_after_abuse():
    r = context.analyse([_item("threat", 75), _item("non_harassing")])
    assert r["threat_after_abuse"] is False


def test_guidance_content():
    g = guidance.build("threat", "high", {"escalation": True})
    text = " ".join(g["steps"]).lower()
    assert "emergency" in text and "getting worse" in text and g["disclaimer"]
    assert guidance.build("insult", "low")["help_resources"] == guidance.RESOURCES_IN[3:]
