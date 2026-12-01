"""FastAPI dependency providers for settings, lightweight data loader, and services."""

from __future__ import annotations

from fastapi import Depends

from backend.app.config import Settings, get_settings
from backend.app.data_loader import ReportDataLoader
from backend.app.services.cluster_service import ClusterService
from backend.app.services.report_service import ReportService


def get_data_loader(settings: Settings = Depends(get_settings)) -> ReportDataLoader:
    return ReportDataLoader(settings=settings)


def get_report_service(loader: ReportDataLoader = Depends(get_data_loader)) -> ReportService:
    return ReportService(loader=loader)


def get_cluster_service(loader: ReportDataLoader = Depends(get_data_loader)) -> ClusterService:
    return ClusterService(loader=loader)
