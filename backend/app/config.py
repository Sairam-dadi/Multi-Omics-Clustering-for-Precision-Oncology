"""Centralized configuration, path resolution, CORS settings, and file allow-lists."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List


class PartitionOption(str, Enum):
    """Supported cluster partitions backed by precomputed Phase 0-3 outputs."""

    CNV_WEIGHTED = "cnv_weighted"
    EQUAL_VARIANCE = "equal_variance"


PRIMARY_PARTITION_LABEL = "CNV-weighted early fusion (61% of joint PCA variance)"
SENSITIVITY_PARTITION_LABEL = "Equal-variance early fusion (sensitivity)"
RESEARCH_DISCLAIMER = (
    "Exploratory research output only; not a validated diagnostic or clinical decision-support recommendation."
)
APP_VERSION = "1.0.0"
APP_TITLE = "TCGA-BRCA Multi-Omics Exploratory Research API"


@dataclass(frozen=True)
class AllowedFileSpec:
    """Metadata describing an approved downloadable result artifact."""

    file_id: str
    filename: str
    relative_path: str
    media_type: str
    category: str
    description: str


def _build_allowed_files() -> Dict[str, AllowedFileSpec]:
    """Return strict allow-list of approved non-raw, non-clinical downloadable artifacts."""
    specs = [
        AllowedFileSpec(
            file_id="data_quality_report",
            filename="data_quality_report.json",
            relative_path="results/reports/data_quality_report.json",
            media_type="application/json",
            category="report_json",
            description="Phase 1 cohort harmonization, variance filtering, and data quality audit JSON.",
        ),
        AllowedFileSpec(
            file_id="phase0_phase1_verification",
            filename="phase0_phase1_verification.json",
            relative_path="results/reports/phase0_phase1_verification.json",
            media_type="application/json",
            category="report_json",
            description="Phase 0/1 raw-to-processed integrity verification report JSON.",
        ),
        AllowedFileSpec(
            file_id="cluster_evaluation_report",
            filename="cluster_evaluation_report.json",
            relative_path="results/reports/cluster_evaluation_report.json",
            media_type="application/json",
            category="report_json",
            description="Phase 2 multi-omics integration and clustering benchmark report JSON.",
        ),
        AllowedFileSpec(
            file_id="survival_analysis_report",
            filename="survival_analysis_report.json",
            relative_path="results/reports/survival_analysis_report.json",
            media_type="application/json",
            category="report_json",
            description="Phase 3 Kaplan-Meier, RMST, clinical association, and Cox regression JSON.",
        ),
        AllowedFileSpec(
            file_id="candidate_markers_report",
            filename="candidate_markers_report.json",
            relative_path="results/reports/candidate_markers_report.json",
            media_type="application/json",
            category="report_json",
            description="Descriptive post-clustering candidate marker counts and statistics JSON.",
        ),
        AllowedFileSpec(
            file_id="validation_report",
            filename="validation_report.json",
            relative_path="results/reports/validation_report.json",
            media_type="application/json",
            category="report_json",
            description="Phase 3 audit, single-vs-multi-omics, and equal-variance sensitivity JSON.",
        ),
        AllowedFileSpec(
            file_id="validation_summary_md",
            filename="validation_summary.md",
            relative_path="results/reports/validation_summary.md",
            media_type="text/markdown",
            category="report_markdown",
            description="Programmatically synchronized research validation summary in Markdown.",
        ),
        AllowedFileSpec(
            file_id="top20_candidate_markers_csv",
            filename="top20_candidate_markers.csv",
            relative_path="results/reports/top20_candidate_markers.csv",
            media_type="text/csv",
            category="report_csv",
            description="Top 20 descriptive candidate molecular features per cluster and modality (aggregate statistics only; no patient records).",
        ),
    ]

    figure_descriptions = {
        "pca_variance_scree": "Modality-specific PCA explained variance scree plot.",
        "early_fusion_pca_2d": "2D projection of CNV-weighted early fusion Joint PCA k=4 clusters.",
        "similarity_fusion_spectral_2d": "2D spectral embedding of Similarity Network Fusion clusters.",
        "clustering_metrics_comparison": "Clustering geometry and stability metrics across k=2..8.",
        "pam50_cross_tabulation": "Cross-tabulation between discovered clusters and exploratory PAM50-like calls.",
        "consensus_clustering_heatmap": "Consensus clustering co-classification matrix for k=4.",
        "km_survival_k4_early_fusion": "Kaplan-Meier overall survival curves with risk table for k=4 CNV-weighted partition.",
        "km_survival_k4_sensitivity": "Kaplan-Meier zero-day +0.1 day sensitivity comparison.",
        "km_survival_comparison_k2_to_k8": "Exploratory Kaplan-Meier survival separation overview for k=2..8.",
        "clinical_stage_by_cluster": "AJCC main stages I-III distribution across discovered k=4 clusters.",
        "clinical_histology_by_cluster": "Collapsed histology distribution across discovered k=4 clusters.",
        "clinical_age_by_cluster": "Age at diagnosis distribution across discovered k=4 clusters.",
        "single_vs_multiomics_comparison": "Single-omics vs multi-omics k=4 clustering quality and stability benchmark.",
        "fusion_sensitivity_km_comparison": "Side-by-side Kaplan-Meier comparison: CNV-weighted vs Hungarian-aligned equal-variance sensitivity.",
    }
    for fig_key, desc in figure_descriptions.items():
        specs.append(
            AllowedFileSpec(
                file_id=f"fig_{fig_key}",
                filename=f"{fig_key}.png",
                relative_path=f"results/figures/{fig_key}.png",
                media_type="image/png",
                category="figure_png",
                description=desc,
            )
        )
    return {spec.file_id: spec for spec in specs}


ALLOWED_FILES: Dict[str, AllowedFileSpec] = _build_allowed_files()


def _default_project_root() -> Path:
    env_root = os.getenv("ONCOLOGY_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def _default_cors_origins() -> List[str]:
    env_origins = os.getenv("ONCOLOGY_CORS_ORIGINS")
    if env_origins:
        origins = [o.strip() for o in env_origins.split(",") if o.strip() and o.strip() != "*"]
        if origins:
            return origins
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


@dataclass(frozen=True)
class Settings:
    """Application settings with configurable paths and strict security boundaries."""

    project_root: Path = field(default_factory=_default_project_root)
    cors_origins: List[str] = field(default_factory=_default_cors_origins)
    reports_rel_dir: str = "results/reports"
    figures_rel_dir: str = "results/figures"
    processed_rel_dir: str = "data/processed"

    @property
    def reports_dir(self) -> Path:
        return (self.project_root / self.reports_rel_dir).resolve()

    @property
    def figures_dir(self) -> Path:
        return (self.project_root / self.figures_rel_dir).resolve()

    @property
    def processed_dir(self) -> Path:
        return (self.project_root / self.processed_rel_dir).resolve()

    def report_path(self, filename: str) -> Path:
        return (self.reports_dir / filename).resolve()

    def processed_path(self, filename: str) -> Path:
        return (self.processed_dir / filename).resolve()

    @property
    def required_report_files(self) -> Dict[str, Path]:
        return {
            "data_quality_report": self.report_path("data_quality_report.json"),
            "phase0_phase1_verification": self.report_path("phase0_phase1_verification.json"),
            "cluster_evaluation_report": self.report_path("cluster_evaluation_report.json"),
            "survival_analysis_report": self.report_path("survival_analysis_report.json"),
            "candidate_markers_report": self.report_path("candidate_markers_report.json"),
            "validation_report": self.report_path("validation_report.json"),
            "cluster_assignments_csv": self.processed_path("cluster_assignments_4omics.csv"),
        }


def get_settings() -> Settings:
    """Dependency provider returning active application Settings."""
    return Settings()
