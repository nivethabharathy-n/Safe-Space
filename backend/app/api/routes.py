"""HTTP endpoints (module 20)."""
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from app.core.config import BASE_DIR
from app.core.security import require_admin
from app.schemas.analysis import (AnalyzeRequest, AnalyzeResponse, ConversationRequest, ConversationResponse,
                                  FeedbackRequest, FeedbackResponse)
from app.services import context as ctx
from app.services import guidance, severity
from app.services.classifier import ModelNotReady

router = APIRouter()


def _classifier(request: Request):
    clf = request.app.state.classifier
    if not clf.ready:
        raise HTTPException(status_code=503, detail="model_not_ready")
    return clf


@router.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "app" / "static" / "index.html")


@router.get("/health")
def health(request: Request):
    clf = request.app.state.classifier
    return {"status": "ok", "model_ready": clf.ready, "app": request.app.state.settings.app_name,
            "version": request.app.state.settings.version}


@router.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(body: AnalyzeRequest, request: Request):
    clf = _classifier(request)
    try:
        pred = clf.predict([body.text])[0]
    except ModelNotReady:
        raise HTTPException(status_code=503, detail="model_not_ready")
    score, level = severity.message_severity(pred.category, pred.confidence)
    event_id = request.app.state.store.add_event("single", pred.category, level, pred.confidence, 1)
    return {
        "event_id": event_id, "category": pred.category, "confidence": pred.confidence,
        "probabilities": pred.probabilities, "severity": level, "severity_score": score,
        "show_warning": level != "none",
        "explanation": guidance.explain(pred.category, pred.confidence, pred.probabilities, level),
        "guidance": guidance.build(pred.category, level),
    }

@router.post("/api/analyze-conversation", response_model=ConversationResponse)
def analyze_conversation(body: ConversationRequest, request: Request):
    clf = _classifier(request)
    msgs = body.messages
    try:
        preds = clf.predict([m.text for m in msgs])
    except ModelNotReady:
        raise HTTPException(status_code=503, detail="model_not_ready")
    items, results = [], []
    for i, (m, p) in enumerate(zip(msgs, preds)):
        score, level = severity.message_severity(p.category, p.confidence)
        items.append({"category": p.category, "score": score, "sender": m.sender, "sent_at": m.sent_at, "text": m.text})
        results.append({"index": i, "sender": m.sender, "category": p.category, "confidence": p.confidence,
                        "severity": level, "severity_score": score}3)
    c = ctx.analyse(items)
    worst = max(items, key=lambda it: it["score"])
    worst_pred = preds[items.index(worst)]
    flags = {k: c[k] for k in ("repetition", "escalation", "threat_after_abuse", "sustained_pattern", "burst")}
    event_id = request.app.state.store.add_event("conversation", worst["category"], c["overall_severity"],
                                                 worst_pred.confidence, len(msgs), flags)
    expl = guidance.explain(worst["category"], worst_pred.confidence, worst_pred.probabilities, c["overall_severity"])
    if c["notes"]:
        expl["summary"] += " " + " ".join(c["notes"])
    return {
        "event_id": event_id, "messages": results,
        "context": {k: c[k] for k in ("repetition", "escalation", "threat_after_abuse", "sustained_pattern", "burst",
                                      "harassing_messages", "total_messages", "notes")},
        "overall_severity": c["overall_severity"], "overall_score": c["overall_score"],
        "show_warning": c["overall_severity"] != "none", "explanation": expl,
        "guidance": guidance.build(worst["category"], c["overall_severity"], c),
    }


@router.post("/api/feedback", response_model=FeedbackResponse)
def feedback(body: FeedbackRequest, request: Request):
    ok = request.app.state.store.add_feedback(body.event_id, body.is_correct, body.suggested_category)
    if not ok:
        raise HTTPException(status_code=404, detail="event_not_found_or_storage_disabled")
    return {"status": "saved"}

@router.get("/api/admin/stats", dependencies=[Depends(require_admin)])
def admin_stats(request: Request):
    return request.app.state.store.stats()


@router.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(BASE_DIR / "app" / "static" / "admin.html")
