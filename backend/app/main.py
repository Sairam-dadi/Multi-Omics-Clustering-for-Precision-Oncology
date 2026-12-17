"""FastAPI application entry point for the TCGA-BRCA Multi-Omics Exploratory API."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import APP_TITLE, APP_VERSION, RESEARCH_DISCLAIMER, get_settings
from backend.app.data_loader import ReportDataError
from backend.app.routers import (
    clinical,
    clusters,
    files,
    health,
    markers,
    metadata,
    patient_predictor,
    survival,
    validation,
)


def create_app() -> FastAPI:
    """Create and configure the FastAPI instance."""
    settings = get_settings()

    application = FastAPI(
        title=APP_TITLE,
        version=APP_VERSION,
        description=(
            "Lightweight read-only REST API serving audited Phase 0-3 TCGA-BRCA multi-omics clustering, "
            "Kaplan-Meier/RMST survival, Cox regression, clinical associations, descriptive markers, "
            "and validation artifacts. Exploratory research use only — not for clinical decisions."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(ReportDataError)
    async def report_data_error_handler(_request: Request, exc: ReportDataError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.message,
                "research_status": RESEARCH_DISCLAIMER,
            },
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error while processing precomputed research outputs.",
                "research_status": RESEARCH_DISCLAIMER,
            },
        )

    application.include_router(health.router)
    application.include_router(metadata.router)
    application.include_router(clusters.router)
    application.include_router(survival.router)
    application.include_router(clinical.router)
    application.include_router(markers.router)
    application.include_router(validation.router)
    application.include_router(files.router)
    application.include_router(patient_predictor.router)

    return application


app = create_app()
