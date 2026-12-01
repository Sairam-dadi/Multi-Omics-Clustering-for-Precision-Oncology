"""Cluster summary and paginated patient assignment endpoints."""

from fastapi import APIRouter, Depends, Query

from backend.app.config import PartitionOption
from backend.app.dependencies import get_cluster_service
from backend.app.schemas import ClusterAssignmentsResponse, ClusterSummaryResponse
from backend.app.services.cluster_service import ClusterService

router = APIRouter(prefix="/api/clusters", tags=["Clustering"])


@router.get(
    "/summary",
    response_model=ClusterSummaryResponse,
    summary="Cluster sizes, internal metrics, and stability summary",
)
def read_cluster_summary(
    partition: PartitionOption = Query(
        default=PartitionOption.CNV_WEIGHTED,
        description="Partition to query: 'cnv_weighted' (primary) or 'equal_variance' (sensitivity).",
    ),
    service: ClusterService = Depends(get_cluster_service),
) -> ClusterSummaryResponse:
    return ClusterSummaryResponse(**service.get_cluster_summary(partition))


@router.get(
    "/assignments",
    response_model=ClusterAssignmentsResponse,
    summary="Paginated patient cluster assignments (CNV-weighted primary only)",
)
def read_cluster_assignments(
    partition: PartitionOption = Query(
        default=PartitionOption.CNV_WEIGHTED,
        description="Partition to query: 'cnv_weighted' (stored) or 'equal_variance' (returns 404).",
    ),
    limit: int = Query(default=50, ge=1, le=200, description="Maximum rows per page (1..200)."),
    offset: int = Query(default=0, ge=0, description="Zero-based row offset for pagination."),
    service: ClusterService = Depends(get_cluster_service),
) -> ClusterAssignmentsResponse:
    return ClusterAssignmentsResponse(**service.get_cluster_assignments(partition, limit=limit, offset=offset))
