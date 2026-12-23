"""Safe Space API entry point. Run from the backend folder:  uvicorn app.main:app --reload"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.services.classifier import TransformerClassifier
from app.services.store import Store

logging.basicConfig(level=logging.INFO)


def create_app(settings: Settings = None, classifier=None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if classifier is None:
            app.state.classifier.load()  # loads the model once at start-up
        yield

    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)
    app.state.settings = settings
    app.state.classifier = classifier or TransformerClassifier(settings.model_dir, settings.class_thresholds)
    app.state.store = Store(settings.db_path, settings.store_events)

    app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-Admin-Key"])

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # Privacy: report which field failed but never echo the submitted text.
        fields = [".".join(str(p) for p in e["loc"] if p != "body") for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": "invalid_request", "fields": fields})

    app.include_router(router)
    return app


app = create_app()
