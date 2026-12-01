"""Exploratory Candidate Molecular Marker Discovery Module.

Performs memory-efficient one-versus-rest differential analysis across molecular
subgroups using vectorized two-sided Mann-Whitney U tests, rank-biserial
correlation effect sizes, standardized z-score mean differences, and
Benjamini-Hochberg False Discovery Rate (FDR) correction.

RESEARCH SAFEGUARD:
Features discovered by testing on the same cohort and omics features used to
define the molecular subgroups are strictly exploratory candidate molecular
markers (subject to post-clustering selection circularity), NOT validated
clinical biomarkers.
"""

from typing import Dict, List, Any, Sequence
import numpy as np
from scipy.stats import mannwhitneyu

from src.survival.logrank_tests import benjamini_hochberg_fdr


def run_one_vs_rest_marker_discovery(
    modality_data: Dict[str, tuple],
    cluster_labels: np.ndarray,
    top_n: int = 20,
    fdr_alpha: float = 0.05,
) -> Dict[str, Any]:
    """Identify exploratory candidate molecular markers per subgroup and modality.

    Parameters
    ----------
    modality_data : Dict[str, Tuple[np.ndarray, Sequence[str]]]
        Mapping from modality name (e.g., 'RNA', 'miRNA', 'Methylation') to
        (X_matrix [n_patients x n_features], feature_names).
    cluster_labels : np.ndarray
        0-indexed subgroup labels of shape (n_patients,).
    top_n : int
        Number of top candidate markers to return per subgroup per modality.
    fdr_alpha : float
        Benjamini-Hochberg FDR significance threshold.

    Returns
    -------
    dict with statistical methodology, caveats, summary counts, and top_n markers.
    """
    unique_clusters = sorted([int(c) for c in np.unique(cluster_labels)])
    results_by_modality: Dict[str, Any] = {}
    flat_records: List[Dict[str, Any]] = []

    for mod_name, (X, feat_names) in modality_data.items():
        X_arr = np.asarray(X, dtype=np.float32)
        feat_list = [str(f) for f in feat_names]
        n_patients, n_features = X_arr.shape
        if n_features != len(feat_list):
            raise ValueError(f"{mod_name}: feature count mismatch ({n_features} vs {len(feat_list)})")

        mod_clusters: Dict[str, Any] = {}
        for c in unique_clusters:
            in_mask = cluster_labels == c
            out_mask = ~in_mask
            n_in = int(np.sum(in_mask))
            n_out = int(np.sum(out_mask))

            X_in = X_arr[in_mask]
            X_out = X_arr[out_mask]

            # Two-sided Mann-Whitney U along feature axis (invariant to monotone feature z-scaling)
            mw_res = mannwhitneyu(X_in, X_out, axis=0, alternative="two-sided")
            u_stats = np.asarray(mw_res.statistic, dtype=np.float64)
            raw_p = np.asarray(mw_res.pvalue, dtype=np.float64)
            raw_p = np.where(np.isnan(raw_p), 1.0, raw_p)

            # Rank-biserial correlation: 2*U / (n1*n0) - 1 in [-1, 1]
            denom = float(n_in * n_out)
            r_rb = (2.0 * u_stats / denom - 1.0) if denom > 0 else np.zeros_like(u_stats)

            # Standardized shift (group mean - rest mean in cohort SD units) and median shift
            mean_in = np.mean(X_in, axis=0)
            mean_out = np.mean(X_out, axis=0)
            mean_diff_z = mean_in - mean_out
            med_diff_z = np.median(X_in, axis=0) - np.median(X_out, axis=0)

            # Benjamini-Hochberg FDR across all tested features in this modality x subgroup
            fdr_p = np.asarray(benjamini_hochberg_fdr(raw_p.tolist()), dtype=np.float64)

            # Sort by FDR p-value ascending, breaking ties with |rank_biserial| descending
            sort_keys = np.lexsort((-np.abs(r_rb), raw_p, fdr_p))
            top_indices = sort_keys[: min(top_n, n_features)]

            top_markers: List[Dict[str, Any]] = []
            for rank_pos, f_idx in enumerate(top_indices, start=1):
                rb_val = float(r_rb[f_idx])
                m_diff = float(mean_diff_z[f_idx])
                rec = {
                    "rank": int(rank_pos),
                    "modality": mod_name,
                    "subgroup_display": f"Cluster {c+1}",
                    "subgroup_index": int(c),
                    "feature_id": feat_list[f_idx],
                    "direction": "Higher in subgroup" if rb_val >= 0 else "Lower in subgroup",
                    "rank_biserial_corr": round(rb_val, 4),
                    "standardized_mean_diff_z": round(m_diff, 4),
                    "median_diff_z": round(float(med_diff_z[f_idx]), 4),
                    "u_statistic": round(float(u_stats[f_idx]), 1),
                    "raw_p_value": float(raw_p[f_idx]),
                    "fdr_adjusted_p_value": float(fdr_p[f_idx]),
                    "is_fdr_significant": bool(fdr_p[f_idx] < fdr_alpha),
                    "marker_status": "Exploratory candidate molecular marker (unvalidated)",
                }
                top_markers.append(rec)
                flat_records.append(rec)

            n_abs_rb_ge_0_5 = int(np.sum(np.abs(r_rb) >= 0.50))
            n_abs_rb_ge_0_3 = int(np.sum(np.abs(r_rb) >= 0.30))
            mod_clusters[f"Cluster_{c+1}"] = {
                "subgroup_index": int(c),
                "subgroup_display": f"Cluster {c+1}",
                "n_in_subgroup": n_in,
                "n_rest": n_out,
                "n_features_tested": n_features,
                "n_abs_rank_biserial_ge_0_5": n_abs_rb_ge_0_5,
                "n_abs_rank_biserial_ge_0_3": n_abs_rb_ge_0_3,
                "top_markers": top_markers,
            }

        mod_annotation_note = {
            "RNA": "HGNC gene symbols from TCGA HiSeqV2 matrix (annotated directly to gene symbols).",
            "miRNA": "miRBase mature MIMAT accession IDs from TCGA miRNA_HiSeq_gene.gz; no local MIMAT-to-hsa-miR lookup table is available offline, so exact unmatched MIMAT IDs are retained without guessing.",
            "Methylation": "Illumina HumanMethylation450 CpG probe IDs from HumanMethylation450.gz; no local CpG-to-gene manifest is bundled offline, so exact unannotated CpG probe IDs are retained without guessing.",
        }.get(mod_name, "Raw feature identifiers retained.")

        results_by_modality[mod_name] = {
            "n_features_tested": n_features,
            "annotation_provenance": mod_annotation_note,
            "subgroups": mod_clusters,
        }

    return {
        "analysis_status": "Exploratory post-clustering descriptive candidate molecular markers ONLY (NOT independent discoveries; NOT validated biomarkers)",
        "statistical_method": {
            "hypothesis_test": "Two-sided Mann-Whitney U test (one-versus-rest)",
            "multiplicity_correction": f"Benjamini-Hochberg FDR applied descriptively within each modality x subgroup (alpha={fdr_alpha})",
            "effect_size_thresholds_reported": ["|rank_biserial_corr| >= 0.50", "|rank_biserial_corr| >= 0.30"],
            "effect_sizes": [
                "Rank-biserial correlation r_rb = 2*U/(n1*n0) - 1 (scale-invariant, in [-1, +1])",
                "Standardized mean difference in cohort z-score SD units (mean_subgroup - mean_rest)",
                "Median difference in cohort z-score SD units (median_subgroup - median_rest)",
            ],
            "annotation_summary": {
                "RNA": "2,000 high-variance genes annotated with HGNC gene symbols.",
                "miRNA": "500 high-variance mature miRNAs retained as MIMAT identifiers (0 mapped to hsa-miR locally due to no offline miRBase annotation file; unmapped IDs documented rather than guessed).",
                "Methylation": "3,000 high-variance CpG probes retained as Illumina cg probe IDs (0 annotated to genes locally due to no offline 450k manifest; probe IDs retained rather than guessed).",
            },
            "z_score_invariance_note": (
                "Because cohort z-score standardization applies a strictly positive linear scale per feature, "
                "rank ordering, Mann-Whitney U statistics, raw p-values, FDR-adjusted p-values, and "
                "rank-biserial correlations are mathematically identical to unscaled log2/beta inputs."
            ),
            "limitations": [
                "Post-clustering selection circularity (double-dipping): molecular subgroups were partitioned using these same omics features, so differential p-values are inflated and descriptive only, NOT independent statistical discoveries.",
                "Restricted feature universe: analysis covers ONLY the variance-filtered subset (2,000 RNA genes out of 20,530; 500 miRNAs out of 2,238; 3,000 CpG probes out of 485,577) and does NOT cover the entire genome.",
                "Annotation scope: MIMAT miRNA IDs and Illumina CpG probes lack offline mapping tables in the workspace and are retained verbatim without guessing.",
                "No external validation cohort, clinical utility, or treatment response claim is implied.",
            ],
        },
        "top_n_per_subgroup": top_n,
        "fdr_alpha": fdr_alpha,
        "modalities": results_by_modality,
        "flat_top_markers_table": flat_records,
    }
