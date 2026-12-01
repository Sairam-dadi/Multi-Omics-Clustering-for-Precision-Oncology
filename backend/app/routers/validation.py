"""Research validation, algorithm benchmark, and sensitivity comparison endpoint."""

from fastapi import APIRouter, Depends, Query

from backend.app.config import PartitionOption
from backend.app.dependencies import get_report_service
from backend.app.schemas import ValidationSummaryResponse
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api/validation", tags=["Validation & Benchmarks"])


@router.get(
    "/summary",
    response_model=ValidationSummaryResponse,
    summary="Algorithm comparisons, stability ARI, PAM50-like comparator, and fusion sensitivity",
)
def read_validation_summary(
    partition: PartitionOption = Query(
        default=PartitionOption.CNV_WEIGHTED,
        description="Partition to query: 'cnv_weighted' (primary) or 'equal_variance' (stored partial slice).",
    ),
    service: ReportService = Depends(get_report_service),
) -> ValidationSummaryResponse:
    return ValidationSummaryResponse(**service.get_validation_summary(partition))
