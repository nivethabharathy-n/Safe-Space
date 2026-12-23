"""Victim-centred support (module 13) and prevention (module 14)."""
from typing import Optional
DISCLAIMER = ("This is an automatic screening result, not a verdict. It can be wrong. You decide whether to open, "
              "reply to, or report a message.")

# Verify these before any real deployment; numbers differ by country.
RESOURCES_IN = [
    "Emergency (India): 112",
    "Women Helpline (India): 181",
    "Childline (India): 1098",
    "Report cybercrime (India): https://cybercrime.gov.in",
]

BASE_STEPS = [
    "You do not have to read or answer the message.",
    "Save evidence first: take screenshots with the date and sender visible.",
    "Block the sender and use the platform's report option.",
    "Tell someone you trust, such as a friend, family member, teacher or colleague.",
]
PREVENTION = [
    "Keep accounts private and review who can contact you.",
    "Do not share personal details such as your address, school or workplace with people you do not know.",
    "Turn on two-step verification on your accounts.",
    "A message that pressures you, threatens you or asks for private photos is a warning sign, even if the sender seems friendly.",
]
CHILD_NOTE = "If you are a child or looking after one, tell a trusted adult now and contact Childline (1098 in India)."


def build(category: str, level: str, context: Optional[dict] = None) -> dict:
    context = context or {}
    if level == "none":
        return {"headline": "No harassment detected in this message.", "steps": [],
                "prevention": PREVENTION[:2], "help_resources": [], "disclaimer": DISCLAIMER}
    steps = list(BASE_STEPS)
    headline = {"low": "This message may be disrespectful.",
                "medium": "This message looks harmful.",
                "high": "This message looks seriously harmful."}[level]
    if category == "threat" or context.get("threat_after_abuse"):
        steps.insert(0, "If you feel in immediate danger, contact local emergency services right away.")
        steps.append("Share the saved evidence with the police or a trusted authority.")
    if category == "sexual":
        steps.append("Do not send photos or personal information. If you are a minor, tell a trusted adult now.")
    if category == "identity_abuse":
        steps.append("Abuse aimed at who you are can be reported to the platform as hate or harassment.")
    if context.get("repetition") or context.get("sustained_pattern"):
        steps.append("This is a repeated pattern, so keep a dated log of every message.")
    if context.get("escalation"):
        steps.append("The messages are getting worse. Consider reporting now instead of waiting.")
    steps.append(CHILD_NOTE)
    resources = RESOURCES_IN if level in {"medium", "high"} else RESOURCES_IN[3:]
    return {"headline": headline, "steps": steps, "prevention": PREVENTION,
            "help_resources": resources, "disclaimer": DISCLAIMER}


def explain(category: str, confidence: float, probs: dict, level: str) -> dict:
    top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
    names = {"non_harassing": "not harassing", "insult": "an insult", "identity_abuse": "abuse aimed at identity",
             "threat": "a threat", "sexual": "sexual harassment"}
    if category == "non_harassing":
        s = "The model found no harassment in this message (confidence {:.0%}).".format(confidence)
    else:
        s = "The model thinks this is {} (confidence {:.0%}), so the concern level is {}.".format(
            names[category], confidence, level)
    return {"summary": s, "top_categories": [{k: v} for k, v in top]}
