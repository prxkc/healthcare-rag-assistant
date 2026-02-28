import json
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import get_settings
from app.middleware import log_requests, register_exception_handlers
from app.routers import generate, ingest, retrieve
from app.services.embedding import get_embedding_service
from app.services.vector_store import get_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class UnicodeJSONResponse(JSONResponse):
    """JSONResponse that emits real Unicode characters instead of \\uXXXX escapes."""

    def render(self, content: object) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
        ).encode("utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting Healthcare RAG Assistant …")

    embedding_svc = get_embedding_service()
    logger.info("Embedding service ready (dim=%d).", embedding_svc.dimension)

    get_vector_store(dimension=embedding_svc.dimension)
    logger.info("Vector store ready.")

    yield

    logger.info("Shutting down Healthcare RAG Assistant.")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Healthcare Knowledge Assistant",
        description=(
            "A RAG-powered backend for retrieving medical guidelines and research "
            "summaries in English and Japanese."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        default_response_class=UnicodeJSONResponse,
    )

    register_exception_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(BaseHTTPMiddleware, dispatch=log_requests)

    app.include_router(ingest.router)
    app.include_router(retrieve.router)
    app.include_router(generate.router)

    @app.get("/health", tags=["System"], summary="Health check")
    async def health_check() -> dict[str, str]:
        """Unauthenticated liveness probe for Docker / Kubernetes health checks."""
        return {"status": "ok", "service": "healthcare-rag-assistant"}

    return app


app = create_app()
