"""Pydantic response schemas for all API endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthFileStatus(BaseModel):
    filename: str
    available: bool
    size_bytes: Optional[int] = None


class HealthResponse(BaseModel):
    status: str
    app_title: str
    app_version: str
    research_notice: str
    all_required_files_available: bool
    required_files: Dict[str, HealthFileStatus]


class ModalityFeatureSummary(BaseModel):
    modality: str
    raw_features: int
    selected_features: int
    preprocessing_notes: str


class MetadataResponse(BaseModel):
    project_name: str
    dataset_name: str
    research_status: str
    omics_modalities: List[str]
    selected_features: List[ModalityFeatureSummary]
    cohort_sizes: Dict[str, int]
    analysis_completion_status: Dict[str, str]
    primary_partition_label: str
    sensitivity_partition_label: str


class ClusterSizeItem(BaseModel):
    cluster_id: str
    cluster_index: int
    size: int
    percentage: float


class ClusterSummaryResponse(BaseModel):
    partition: str
    partition_label: str
    research_status: str
    clustering_method: str
    k: int
    total_patients: int
    cluster_sizes: List[ClusterSizeItem]
    metrics: Dict[str, Optional[float]]
    stability_summary: Dict[str, Any]
    source_files: List[str]
    notes: Optional[str] = None
    limitations: List[str]


class PatientAssignmentItem(BaseModel):
    patient_id: str
    cluster_index: int
    cluster_label: str


class PaginationMetadata(BaseModel):
    limit: int
    offset: int
    total: int
    returned: int
    has_next: bool
    has_previous: bool


class ClusterAssignmentsResponse(BaseModel):
    partition: str
    partition_label: str
    research_status: str
    pagination: PaginationMetadata
    assignments: List[PatientAssignmentItem]
    limitations: List[str]


class SurvivalSummaryResponse(BaseModel):
    partition: str
    partition_label: str
    research_status: str
    n_total_cohort: int
    n_included_analysis: int
    n_excluded_missing: int
    zero_days_patients_count: int
    rmst_horizon_days: float
    rmst_horizon_years: float
    min_at_risk_truncation_threshold: int
    overall_cohort: Dict[str, Any]
    cluster_results: Dict[str, Any]
    logrank_testing: Dict[str, Any]
    zero_day_sensitivity_available: bool
    zero_day_sensitivity_survival: Optional[Dict[str, Any]] = None
    zero_day_sensitivity_logrank: Optional[Dict[str, Any]] = None
    survival_significance_note: str
    limitations: List[str]


class CoxRegressionResponse(BaseModel):
    partition: str
    partition_label: str
    research_status: str
    analysis_status: str
    total_cohort_patients: int
    total_cohort_deaths: int
    sequential_exclusion_flow: List[Dict[str, Any]]
    exclusion_accounting: Dict[str, Any]
    primary_model_stages_I_to_III: Dict[str, Any]
    sensitivity_model_other_unknown_merged: Dict[str, Any]
    sensitivity_model_stages_III_IV_combined: Optional[Dict[str, Any]] = None
    sensitivity_zero_days_plus_0_1: Optional[Dict[str, Any]] = None
    c_index_provenance_note: str
    ph_diagnostic_warning: str
    limitations: List[str]


class ClinicalAssociationsResponse(BaseModel):
    partition: str
    partition_label: str
    research_status: str
    fdr_method: str
    multiple_testing_family: Any
    ajcc_stage_main_I_III: Dict[str, Any]
    ajcc_stage_full: Optional[Dict[str, Any]] = None
    histology_collapsed: Dict[str, Any]
    histology_full: Optional[Dict[str, Any]] = None
    age_at_diagnosis: Dict[str, Any]
    limitations: List[str]


class MarkerSummaryResponse(BaseModel):
    partition: str
    partition_label: str
    research_status: str
    analysis_status: str
    statistical_method: Dict[str, Any]
    circularity_warning: str
    top_n_per_subgroup: int
    fdr_alpha: float
    modalities: Dict[str, Any]
    limitations: List[str]


class ValidationSummaryResponse(BaseModel):
    partition: str
    partition_label: str
    research_status: str
    k_selected: int
    cluster_selection_audit: Dict[str, Any]
    single_vs_multiomics: Dict[str, Any]
    algorithm_comparison_k4: Optional[List[Dict[str, Any]]] = None
    early_fusion_kmeans_k2_to_k8: Optional[List[Dict[str, Any]]] = None
    consensus_comparable_stability_k4: Optional[Dict[str, Any]] = None
    pam50_like_comparison: Dict[str, Any]
    equal_variance_partition_comparison: Dict[str, Any]
    feature_space_disclaimer: str
    unavailable_sections_note: Optional[str] = None
    limitations: List[str]


class DownloadableFileItem(BaseModel):
    file_id: str
    filename: str
    media_type: str
    category: str
    description: str
    available: bool
    size_bytes: Optional[int] = None
    download_url: str


class DownloadableFilesListResponse(BaseModel):
    research_status: str
    total_files: int
    files: List[DownloadableFileItem]
