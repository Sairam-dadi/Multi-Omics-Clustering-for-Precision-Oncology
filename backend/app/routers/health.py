"""Health check endpoint."""

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_report_service
from backend.app.schemas import HealthResponse
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Backend and artifact availability check")
def read_health(service: ReportService = Depends(get_report_service)) -> HealthResponse:
    return HealthResponse(**service.get_health())
