"""Dataset and cohort metadata endpoint."""

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_report_service
from backend.app.schemas import MetadataResponse
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api", tags=["Metadata"])


@router.get("/metadata", response_model=MetadataResponse, summary="Cohort, omics, and phase completion metadata")
def read_metadata(service: ReportService = Depends(get_report_service)) -> MetadataResponse:
    return MetadataResponse(**service.get_metadata())
