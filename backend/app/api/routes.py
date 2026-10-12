from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.schemas.analysis import MessageRequest

router = APIRouter(prefix="/api/v1")


@router.get("/health")
def health():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.VERSION,
    }


@router.post("/analyze/message")
def analyze_message(request: MessageRequest):
    # The input is validated by MessageRequest before reaching this point.
    # No classifier exists yet (it is built in Phase 6), so we do NOT
    # return a fake prediction.
    return JSONResponse(
        status_code=503,
        content={
            "status": "model_not_ready",
            "message": "The classification model has not been loaded yet.",
        },
    )