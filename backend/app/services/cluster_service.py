"""Cluster summary and paginated patient assignment service."""

from __future__ import annotations

from typing import Any, Dict, List

from backend.app.config import (
    PRIMARY_PARTITION_LABEL,
    RESEARCH_DISCLAIMER,
    SENSITIVITY_PARTITION_LABEL,
    PartitionOption,
)
from backend.app.data_loader import ReportDataError, ReportDataLoader


class ClusterService:
    """Reads precomputed clustering summaries and minimal assignment tables."""

    def __init__(self, loader: ReportDataLoader) -> None:
        self.loader = loader

    @staticmethod
    def _build_cluster_sizes(counts_by_idx: Dict[int, int]) -> List[Dict[str, Any]]:
        total = sum(counts_by_idx.values())
        items: List[Dict[str, Any]] = []
        for idx in sorted(counts_by_idx.keys()):
            size = int(counts_by_idx[idx])
            pct = round((size / total) * 100.0, 2) if total > 0 else 0.0
            items.append(
                {
                    "cluster_id": f"Cluster {idx + 1}",
                    "cluster_index": idx,
                    "size": size,
                    "percentage": pct,
                }
            )
        return items

    def get_cluster_summary(self, partition: PartitionOption) -> Dict[str, Any]:
        """Return clustering summary for either supported partition without recomputation."""
        validation_report = self.loader.load_json("validation_report.json")
        svm = validation_report.get("single_vs_multiomics", {})
        comparison_table = svm.get("comparison_table", [])

        if partition == PartitionOption.CNV_WEIGHTED:
            cluster_eval = self.loader.load_json("cluster_evaluation_report.json")
            assignments = self.loader.load_cnv_weighted_assignments()

            counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
            for row in assignments:
                idx = int(row["cluster_index"])
                counts[idx] = counts.get(idx, 0) + 1

            baseline_row = next(
                (
                    item
                    for item in comparison_table
                    if item.get("category") == "Multi-omics Phase 2 Baseline"
                    or "Baseline" in str(item.get("representation", ""))
                ),
                None,
            )
            if baseline_row is None:
                raise ReportDataError(
                    "CNV-weighted baseline summary entry not found in validation_report.json.",
                    status_code=500,
                )

            early_info = cluster_eval.get("integration_summaries", {}).get("early_fusion", {})
            return {
                "partition": partition.value,
                "partition_label": PRIMARY_PARTITION_LABEL,
                "research_status": RESEARCH_DISCLAIMER,
                "clustering_method": "Early Fusion (1/sqrt(d) block scaling + 25 Joint PCs) -> K-Means (k=4, seed=42, n_init=25)",
                "k": 4,
                "total_patients": len(assignments),
                "cluster_sizes": self._build_cluster_sizes(counts),
                "metrics": {
                    "silhouette_score": baseline_row.get("silhouette_score"),
                    "davies_bouldin": baseline_row.get("davies_bouldin"),
                    "calinski_harabasz": baseline_row.get("calinski_harabasz"),
                    "bootstrap_stability_ari": baseline_row.get("stability_ari"),
                    "bootstrap_stability_ari_std": baseline_row.get("stability_ari_std"),
                    "exploratory_pam50_ari": baseline_row.get("pam50_ari_exploratory"),
                    "exploratory_pam50_nmi": baseline_row.get("pam50_nmi_exploratory"),
                    "joint_pca_components": early_info.get("joint_pca_components"),
                    "joint_pca_cumulative_variance": early_info.get("joint_pca_cumulative_variance"),
                },
                "stability_summary": {
                    "kmeans_bootstrap_ari": baseline_row.get("stability_ari"),
                    "consensus_comparable_stability": validation_report.get(
                        "consensus_comparable_stability_k4", {}
                    ).get("Early_Fusion"),
                },
                "source_files": [
                    "cluster_assignments_4omics.csv",
                    "cluster_evaluation_report.json",
                    "validation_report.json",
                ],
                "notes": (
                    "Primary Phase 2 cluster sizes verified verbatim across CSV and JSON reports: "
                    "Cluster 1=101, Cluster 2=243, Cluster 3=138, Cluster 4=130 (N=612)."
                ),
                "limitations": [
                    RESEARCH_DISCLAIMER,
                    "k=4 was selected as an exploratory reference partition with RNA-derived PAM50-like guidance, which is not independent external validation.",
                    "Clusters 3 and 4 exhibit weaker marker separation in the primary partition.",
                    "Cluster membership shows substantial sensitivity to fusion block weighting (Hungarian-aligned ARI = 0.4018 vs. equal-variance sensitivity).",
                ],
            }

        # Equal-variance sensitivity partition
        eq_row = next(
            (
                item
                for item in comparison_table
                if "Equal-Variance" in str(item.get("representation", ""))
            ),
            None,
        )
        eq_analysis = validation_report.get("equal_variance_sensitivity_analysis", {})
        hungarian = eq_analysis.get("hungarian_alignment", {})
        overlap = hungarian.get("overlap_table", {})

        if eq_row is None or not overlap:
            raise ReportDataError(
                "Equal-variance cluster summary results are not available in stored reports.",
                status_code=404,
            )

        # Derive exact N=612 Hungarian-aligned column totals (1..4 -> index 0..3) from stored overlap table
        aligned_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        for row_dict in overlap.values():
            for col_str, val in row_dict.items():
                col_idx = int(col_str) - 1
                aligned_counts[col_idx] = aligned_counts.get(col_idx, 0) + int(val)

        return {
            "partition": partition.value,
            "partition_label": SENSITIVITY_PARTITION_LABEL,
            "research_status": RESEARCH_DISCLAIMER,
            "clustering_method": "Early Fusion (equal block variance weighting + 25 Joint PCs, Hungarian-aligned) -> K-Means (k=4, seed=42, n_init=25)",
            "k": 4,
            "total_patients": sum(aligned_counts.values()),
            "cluster_sizes": self._build_cluster_sizes(aligned_counts),
            "metrics": {
                "silhouette_score": eq_row.get("silhouette_score"),
                "davies_bouldin": eq_row.get("davies_bouldin"),
                "calinski_harabasz": eq_row.get("calinski_harabasz"),
                "bootstrap_stability_ari": eq_row.get("stability_ari"),
                "bootstrap_stability_ari_std": eq_row.get("stability_ari_std"),
                "exploratory_pam50_ari": eq_row.get("pam50_ari_exploratory"),
                "exploratory_pam50_nmi": eq_row.get("pam50_nmi_exploratory"),
                "ari_vs_cnv_weighted_baseline": eq_row.get("ari_vs_phase2_baseline"),
            },
            "stability_summary": {
                "kmeans_bootstrap_ari": eq_row.get("stability_ari"),
                "consensus_comparable_stability": None,
                "note": "Multi-algorithm (Consensus/Spectral/Hierarchical) and k=2..8 sweeps were not computed for equal_variance.",
            },
            "source_files": ["validation_report.json"],
            "notes": (
                f"Cluster 1..4 sizes (111 / 176 / 158 / 167) reflect Hungarian optimal alignment matching "
                f"{hungarian.get('matched_patients')}/612 patients ({hungarian.get('agreement_pct')}%, ARI={hungarian.get('ari')}) "
                f"to the primary CNV-weighted baseline; raw pre-alignment string in validation_report.json: "
                f"{eq_row.get('cluster_sizes_str')}."
            ),
            "limitations": [
                RESEARCH_DISCLAIMER,
                "Sensitivity partition only; patient-level cluster assignments are not stored separately on disk and multi-algorithm sweeps were not computed for this weighting.",
                "Equal-variance fusion lowers geometric separation (Silhouette=0.1123) and bootstrap stability (ARI=0.8386) relative to CNV-weighted early fusion (Silhouette=0.1409, ARI=0.9294).",
                "k=4 remains an exploratory choice guided by RNA-derived PAM50-like concordance, not independent validation.",
            ],
        }

    def get_cluster_assignments(
        self, partition: PartitionOption, limit: int, offset: int
    ) -> Dict[str, Any]:
        """Return paginated patient_id and cluster assignment without clinical columns."""
        if partition == PartitionOption.EQUAL_VARIANCE:
            raise ReportDataError(
                "Patient-level cluster assignments for 'equal_variance' are not stored in precomputed Phase 0-3 outputs; missing partition data is not recomputed.",
                status_code=404,
            )

        records = self.loader.load_cnv_weighted_assignments()
        total = len(records)
        page = records[offset : offset + limit]
        return {
            "partition": partition.value,
            "partition_label": PRIMARY_PARTITION_LABEL,
            "research_status": RESEARCH_DISCLAIMER,
            "pagination": {
                "limit": limit,
                "offset": offset,
                "total": total,
                "returned": len(page),
                "has_next": (offset + len(page)) < total,
                "has_previous": offset > 0,
            },
            "assignments": page,
            "limitations": [
                RESEARCH_DISCLAIMER,
                "Patient-level assignments reflect only the primary CNV-weighted early fusion (61% of joint PCA variance) K-Means k=4 model; no patient-level clinical variables are exposed.",
                "k=4 selection was guided by exploratory RNA-derived PAM50-like concordance and is sensitive to fusion weighting (ARI=0.4018 vs. equal-variance).",
            ],
        }
