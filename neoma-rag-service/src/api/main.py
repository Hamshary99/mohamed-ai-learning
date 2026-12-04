"""api/main.py - Step 21 FastAPI application factory and ASGI entrypoint.

Run locally:
  uvicorn api.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    load_dotenv()
    application = FastAPI(
        title="NEOMA Business School RAG API",
        description=(
            "Bilingual (FR + EN) Agentic RAG microservice grounded in official NEOMA pages & PDFs."
        ),
        version="0.1.0",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()
