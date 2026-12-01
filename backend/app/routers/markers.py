"""Exploratory candidate molecular markers endpoint."""

from fastapi import APIRouter, Depends, Query

from backend.app.config import PartitionOption
from backend.app.dependencies import get_report_service
from backend.app.schemas import MarkerSummaryResponse
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api/markers", tags=["Candidate Markers"])


@router.get(
    "/summary",
    response_model=MarkerSummaryResponse,
    summary="Descriptive candidate markers by modality and cluster (CNV-weighted stored only)",
)
def read_markers_summary(
    partition: PartitionOption = Query(
        default=PartitionOption.CNV_WEIGHTED,
        description="Partition to query: 'cnv_weighted' (stored) or 'equal_variance' (returns 404).",
    ),
    service: ReportService = Depends(get_report_service),
) -> MarkerSummaryResponse:
    return MarkerSummaryResponse(**service.get_markers_summary(partition))
