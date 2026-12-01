"""Survival summary (KM, RMST, log-rank) and multivariable Cox endpoints."""

from fastapi import APIRouter, Depends, Query

from backend.app.config import PartitionOption
from backend.app.dependencies import get_report_service
from backend.app.schemas import CoxRegressionResponse, SurvivalSummaryResponse
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api/survival", tags=["Survival & Cox Analysis"])


@router.get(
    "/summary",
    response_model=SurvivalSummaryResponse,
    summary="Kaplan-Meier, 5-year Greenwood RMST, and log-rank test results",
)
def read_survival_summary(
    partition: PartitionOption = Query(
        default=PartitionOption.CNV_WEIGHTED,
        description="Partition to query: 'cnv_weighted' (primary) or 'equal_variance' (sensitivity).",
    ),
    service: ReportService = Depends(get_report_service),
) -> SurvivalSummaryResponse:
    return SurvivalSummaryResponse(**service.get_survival_summary(partition))


@router.get(
    "/cox",
    response_model=CoxRegressionResponse,
    summary="Exploratory Primary Stage I-III and Merged Other/Unknown Cox models",
)
def read_cox_models(
    partition: PartitionOption = Query(
        default=PartitionOption.CNV_WEIGHTED,
        description="Partition to query: 'cnv_weighted' (primary) or 'equal_variance' (sensitivity).",
    ),
    service: ReportService = Depends(get_report_service),
) -> CoxRegressionResponse:
    return CoxRegressionResponse(**service.get_cox_models(partition))
