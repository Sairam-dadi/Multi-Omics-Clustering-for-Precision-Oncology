"""Clinical associations endpoint (Stage, Histology, Age)."""

from fastapi import APIRouter, Depends, Query

from backend.app.config import PartitionOption
from backend.app.dependencies import get_report_service
from backend.app.schemas import ClinicalAssociationsResponse
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api/clinical", tags=["Clinical Associations"])


@router.get(
    "/associations",
    response_model=ClinicalAssociationsResponse,
    summary="Stage, histology, and age associations with Cramér's V and BH-FDR",
)
def read_clinical_associations(
    partition: PartitionOption = Query(
        default=PartitionOption.CNV_WEIGHTED,
        description="Partition to query: 'cnv_weighted' (primary) or 'equal_variance' (sensitivity).",
    ),
    service: ReportService = Depends(get_report_service),
) -> ClinicalAssociationsResponse:
    return ClinicalAssociationsResponse(**service.get_clinical_associations(partition))
