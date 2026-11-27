"""FastAPI application entrypoint for FinLens."""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.dependencies import get_service
from api.routes import documents, evaluation, health, query
from config.logging_config import get_logger, request_id_var, setup_logging
from config.settings import get_settings

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(level=settings.log_level)
    svc = get_service()
    logger.info(
        "FinLens API initialized (%d documents, %d chunks)",
        len(svc.index_manager.list_documents()),
        len(svc.index_manager.vector_store.chunks),
    )
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="FinLens — Financial Document Intelligence & Analytics",
        description=(
            "Reliability-oriented financial RAG API implementing "
            "Retrieve -> Generate -> Verify -> Decide."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:12]
        token = request_id_var.set(req_id)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Latency-Ms"] = str(elapsed_ms)
            logger.info(
                "%s %s -> %d (%.1f ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
                extra={
                    "endpoint": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": elapsed_ms,
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": str(exc),
                "request_id": request_id_var.get("-"),
            },
        )

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    app.include_router(evaluation.router)
    return app


app = create_app()

