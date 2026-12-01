"""Allow-listed downloadable reports and figures endpoints."""

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from backend.app.dependencies import get_report_service
from backend.app.schemas import DownloadableFilesListResponse
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api/files", tags=["Downloadable Files"])


@router.get(
    "",
    response_model=DownloadableFilesListResponse,
    summary="List approved non-raw, non-clinical downloadable reports and figures",
)
def list_files(service: ReportService = Depends(get_report_service)) -> DownloadableFilesListResponse:
    return DownloadableFilesListResponse(**service.list_downloadable_files())


@router.get(
    "/{file_id:path}",
    summary="Download an approved result file by allow-listed file_id",
)
def download_file(
    file_id: str,
    service: ReportService = Depends(get_report_service),
) -> FileResponse:
    spec, resolved_path = service.resolve_download_file(file_id)
    return FileResponse(
        path=resolved_path,
        media_type=spec.media_type,
        filename=spec.filename,
    )
