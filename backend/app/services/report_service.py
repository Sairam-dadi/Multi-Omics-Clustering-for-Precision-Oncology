"""Service layer for metadata, survival, Cox, clinical, markers, validation, and files."""

from __future__ import annotations

from typing import Any, Dict, List

from backend.app.config import (
    ALLOWED_FILES,
    APP_TITLE,
    APP_VERSION,
    PRIMARY_PARTITION_LABEL,
    RESEARCH_DISCLAIMER,
    SENSITIVITY_PARTITION_LABEL,
    AllowedFileSpec,
    PartitionOption,
)
from backend.app.data_loader import ReportDataError, ReportDataLoader


class ReportService:
    """Transforms precomputed Phase 0-3 JSON/CSV outputs into consistent API responses."""

    def __init__(self, loader: ReportDataLoader) -> None:
        self.loader = loader

    def get_health(self) -> Dict[str, Any]:
        """Check availability of required precomputed reports without loading raw matrices."""
        file_checks = self.loader.check_required_files()
        all_ok = all(item["available"] for item in file_checks.values())
        return {
            "status": "healthy" if all_ok else "degraded",
            "app_title": APP_TITLE,
            "app_version": APP_VERSION,
            "research_notice": RESEARCH_DISCLAIMER,
            "all_required_files_available": all_ok,
            "required_files": file_checks,
        }

    def get_metadata(self) -> Dict[str, Any]:
        """Return study metadata, omics feature counts, and verified cohort sizes (612 / 741 / 611)."""
        dq = self.loader.load_json("data_quality_report.json")
        p01 = self.loader.load_json("phase0_phase1_verification.json")
        ce = self.loader.load_json("cluster_evaluation_report.json")
        sr = self.loader.load_json("survival_analysis_report.json")

        mod_sum = dq.get("modality_preprocessing_summary", {})
        raw_ver = p01.get("raw_files_verified", {})
        cohorts = ce.get("cohorts", {})
        surv_over = sr.get("cohort_survival_overview", {})

        selected_features = [
            {
                "modality": "RNA",
                "raw_features": int(raw_ver.get("rna", {}).get("n_features", mod_sum.get("rna", {}).get("input_genes", 20530))),
                "selected_features": int(mod_sum.get("rna", {}).get("selected_genes_count", 2000)),
                "preprocessing_notes": "HiSeqV2 log2(RSEM + 1); top 2,000 most variable expressed genes z-scored.",
            },
            {
                "modality": "miRNA",
                "raw_features": int(raw_ver.get("mirna", {}).get("n_features", mod_sum.get("mirna", {}).get("input_mirnas", 2238))),
                "selected_features": int(mod_sum.get("mirna", {}).get("selected_mirnas_count", 500)),
                "preprocessing_notes": "miRNA_HiSeq_gene; <20% missing filter, median imputation, top 500 most variable miRNAs.",
            },
            {
                "modality": "Methylation",
                "raw_features": int(raw_ver.get("methylation", {}).get("n_features", mod_sum.get("methylation", {}).get("total_probes_screened", 485577))),
                "selected_features": int(mod_sum.get("methylation", {}).get("selected_probes_count", 3000)),
                "preprocessing_notes": "HumanMethylation450; two-pass streaming variance selection of top 3,000 CpG probes.",
            },
            {
                "modality": "CNV",
                "raw_features": int(raw_ver.get("cnv", {}).get("n_features", mod_sum.get("cnv", {}).get("input_genes", 24776))),
                "selected_features": int(mod_sum.get("cnv", {}).get("selected_genes_count", 2000)),
                "preprocessing_notes": "GISTIC2 thresholded copy-number; alteration frequency >= 5% and top 2,000 most variable genes.",
            },
        ]

        return {
            "project_name": "Multi-Omics Clustering for Precision Oncology",
            "dataset_name": "TCGA-BRCA (Breast Invasive Carcinoma)",
            "research_status": RESEARCH_DISCLAIMER,
            "omics_modalities": ["RNA", "miRNA", "Methylation", "CNV"],
            "selected_features": selected_features,
            "cohort_sizes": {
                "four_omics_primary": int(cohorts.get("primary_4omics_count", 612)),
                "three_omics_comparison": int(cohorts.get("comparison_3omics_count", 741)),
                "survival_evaluable": int(surv_over.get("patients_analyzed_with_duration", 611)),
                "survival_missing_excluded": int(surv_over.get("patients_excluded_missing_duration", 1)),
                "zero_day_records_preserved": int(surv_over.get("patients_with_zero_days", 7)),
                "observed_death_events": int(surv_over.get("total_observed_death_events", 79)),
            },
            "analysis_completion_status": {
                "phase0_phase1_verification": str(p01.get("verification_status", "PASSED (100% consistent)")),
                "phase2_clustering": "Completed and preserved (4-omics primary N=612, 3-omics comparison N=741)",
                "phase3_survival_and_clinical": "Completed and audited (KM, 5-yr RMST, Cramér's V, BH-FDR, exploratory Cox)",
                "phase3_research_validation": "Completed (single-vs-multiomics, equal-variance sensitivity, marker audit)",
            },
            "primary_partition_label": PRIMARY_PARTITION_LABEL,
            "sensitivity_partition_label": SENSITIVITY_PARTITION_LABEL,
        }

    def get_survival_summary(self, partition: PartitionOption) -> Dict[str, Any]:
        """Return KM, 5-year RMST, log-rank, and truncation details for requested partition."""
        if partition == PartitionOption.CNV_WEIGHTED:
            sr = self.loader.load_json("survival_analysis_report.json")
            km = sr.get("k4_survival_analysis_primary", {})
            lr = sr.get("k4_logrank_testing_primary", {})
            sens_km = sr.get("k4_survival_analysis_sensitivity")
            sens_lr = sr.get("k4_logrank_testing_sensitivity")
            label = PRIMARY_PARTITION_LABEL
            sig_note = (
                "No statistically significant overall survival separation across CNV-weighted clusters "
                f"(multivariate log-rank Chi2={lr.get('overall_multivariate_test', {}).get('test_statistic_chi2')}, "
                f"p={lr.get('overall_multivariate_test', {}).get('p_value_formatted')}; nonsignificant)."
            )
            limitations = [
                RESEARCH_DISCLAIMER,
                "Only 79 death events occurred among 611 survival-evaluable patients (12.93% event rate, 87.07% censoring), constraining statistical power.",
                "Overall and cluster KM curves are truncated in display where fewer than 10 patients remain at risk (n_risk >= 10 threshold).",
                "Tail-sparse KM median crossings (n_risk <= 9) in Clusters 1, 3, and 4 and overall cohort are flagged unreliable; landmark 1-, 3-, and 5-year survival and 5-year Greenwood RMST (tau=1826.25 days) provide stable summaries.",
                "Overall survival differences across clusters are nonsignificant (p=0.3169) and do not support clinical prognostic stratification.",
            ]
        else:
            vr = self.loader.load_json("validation_report.json")
            eq = vr.get("equal_variance_sensitivity_analysis", {})
            km = eq.get("km_survival")
            lr = eq.get("logrank_testing")
            if not km or not lr:
                raise ReportDataError(
                    "Equal-variance survival summary results are not stored.",
                    status_code=404,
                )
            sens_km = None
            sens_lr = None
            label = SENSITIVITY_PARTITION_LABEL
            sig_note = (
                "No statistically significant overall survival separation across Hungarian-aligned equal-variance clusters "
                f"(multivariate log-rank Chi2={lr.get('overall_multivariate_test', {}).get('test_statistic_chi2')}, "
                f"p={lr.get('overall_multivariate_test', {}).get('p_value_formatted')}; all pairwise BH-FDR p >= 0.0624)."
            )
            limitations = [
                RESEARCH_DISCLAIMER,
                "Only 79 death events occurred among 611 survival-evaluable patients (12.93% event rate), constraining statistical power.",
                "KM curves are truncated where n_risk < 10; Cluster 1 (n_risk=2) and Cluster 2 (n_risk=1) median crossings are flagged unreliable while Clusters 3 and 4 have median Not Reached.",
                "Overall log-rank test remains nonsignificant (p=0.0717, BH-FDR p=0.0717); separate +0.1-day zero-day KM sensitivity was not stored for equal_variance.",
            ]

        overall = km.get("overall_cohort", {})
        rmst_meta = overall.get("rmst_5year", {})
        trunc_meta = overall.get("truncation_at_risk_lt_10", {})
        return {
            "partition": partition.value,
            "partition_label": label,
            "research_status": RESEARCH_DISCLAIMER,
            "n_total_cohort": int(km.get("n_total_cohort", 612)),
            "n_included_analysis": int(km.get("n_included_analysis", 611)),
            "n_excluded_missing": int(km.get("n_excluded_missing", 1)),
            "zero_days_patients_count": int(km.get("zero_days_patients_count", 7)),
            "rmst_horizon_days": float(rmst_meta.get("horizon_days", 1826.25)),
            "rmst_horizon_years": float(rmst_meta.get("horizon_years", 5.0)),
            "min_at_risk_truncation_threshold": int(trunc_meta.get("min_at_risk_threshold", 10)),
            "overall_cohort": overall,
            "cluster_results": km.get("cluster_results", {}),
            "logrank_testing": lr,
            "zero_day_sensitivity_available": sens_km is not None,
            "zero_day_sensitivity_survival": sens_km,
            "zero_day_sensitivity_logrank": sens_lr,
            "survival_significance_note": sig_note,
            "limitations": limitations,
        }

    def get_cox_models(self, partition: PartitionOption) -> Dict[str, Any]:
        """Return precomputed Primary Stage I-III and Merged Other/Unknown Cox models per partition."""
        if partition == PartitionOption.CNV_WEIGHTED:
            sr = self.loader.load_json("survival_analysis_report.json")
            cox = sr.get("cox_regression_exploratory", {})
            label = PRIMARY_PARTITION_LABEL
            c_note = (
                "Partition-specific Cox Harrell C-index values preserved verbatim: "
                "Primary Stages I-III C-index = 0.7436 (N=532, 50 events); "
                "Merged Stage Other/Unknown sensitivity C-index = 0.7734 (N=582, 76 events, EPV=10.86)."
            )
            ph_warning = (
                "WARNING: Proportional hazards assumption is violated for age_at_diagnosis_years in the CNV-weighted "
                "Primary Stages I-III model (rank time-transform PH p = 0.0452). Age HR (1.056) reflects a time-averaged "
                "effect and requires cautious interpretation."
            )
            limitations = [
                RESEARCH_DISCLAIMER,
                "Primary Stages I-III model has only 50 death events across 6 fitted coefficients (EPV = 8.33), limiting statistical power and creating overfitting risk.",
                "Proportional hazards assumption is violated for age_at_diagnosis_years (PH p = 0.0452) in the primary CNV-weighted model.",
                "Excluding Stage Unknown removes 42 patients and 21 deaths; merging Stage IV, Stage 0/X, and Stage Unknown recovers 26 deaths (EPV = 10.86) but combines heterogeneous missingness mechanisms.",
                "Only 79 total deaths exist in the 612-patient cohort; no external validation cohort is available.",
            ]
        else:
            vr = self.loader.load_json("validation_report.json")
            cox = vr.get("equal_variance_sensitivity_analysis", {}).get("cox_regression", {})
            if not cox:
                raise ReportDataError(
                    "Equal-variance Cox regression results are not stored.",
                    status_code=404,
                )
            label = SENSITIVITY_PARTITION_LABEL
            c_note = (
                "Partition-specific Cox Harrell C-index values preserved verbatim for equal_variance sensitivity: "
                "Primary Stages I-III C-index = 0.7658 (N=532, 50 events); "
                "Merged Stage Other/Unknown sensitivity C-index = 0.7928 (N=582, 76 events, EPV=10.86). "
                "Note: 0.7734 vs 0.7928 reflect CNV-weighted vs equal-variance partitions respectively."
            )
            ph_warning = (
                "All covariates satisfy the proportional hazards check (rank time-transform p >= 0.05) in both the "
                "equal-variance Primary Stages I-III model (minimum PH p = 0.0838 for age) and Merged Other/Unknown model (minimum PH p = 0.2709)."
            )
            limitations = [
                RESEARCH_DISCLAIMER,
                "Primary Stages I-III equal-variance model has 50 death events across 6 fitted coefficients (EPV = 8.33), limiting statistical power.",
                "Sensitivity partition only; borderline Cluster_2 HR (0.4995, p=0.0468, 95% CI 0.2520-0.9903) appears only in the merged Other/Unknown model and is nonsignificant in Stages I-III (p=0.5528).",
                "No external validation cohort is available; results are exploratory only.",
            ]

        return {
            "partition": partition.value,
            "partition_label": label,
            "research_status": RESEARCH_DISCLAIMER,
            "analysis_status": str(cox.get("analysis_status", "Exploratory multivariable Cox analysis")),
            "total_cohort_patients": int(cox.get("total_cohort_patients", 612)),
            "total_cohort_deaths": int(cox.get("total_cohort_deaths", 79)),
            "sequential_exclusion_flow": cox.get("sequential_exclusion_flow", []),
            "exclusion_accounting": cox.get("exclusion_accounting", {}),
            "primary_model_stages_I_to_III": cox.get("primary_model_stages_I_to_III", {}),
            "sensitivity_model_other_unknown_merged": cox.get("sensitivity_model_other_unknown_merged", {}),
            "sensitivity_model_stages_III_IV_combined": cox.get("sensitivity_model_stages_III_IV_combined"),
            "sensitivity_zero_days_plus_0_1": cox.get("sensitivity_zero_days_plus_0_1"),
            "c_index_provenance_note": c_note,
            "ph_diagnostic_warning": ph_warning,
            "limitations": limitations,
        }

    def get_clinical_associations(self, partition: PartitionOption) -> Dict[str, Any]:
        """Return Stage, Histology, and Age associations with FDR corrections per partition."""
        if partition == PartitionOption.CNV_WEIGHTED:
            sr = self.loader.load_json("survival_analysis_report.json")
            clin = sr.get("clinical_associations_k4", {})
            return {
                "partition": partition.value,
                "partition_label": PRIMARY_PARTITION_LABEL,
                "research_status": RESEARCH_DISCLAIMER,
                "fdr_method": clin.get("multiple_testing_correction", {}).get(
                    "method", "Benjamini-Hochberg Step-Up FDR"
                ),
                "multiple_testing_family": clin.get("multiple_testing_correction", {}),
                "ajcc_stage_main_I_III": clin.get("ajcc_pathologic_stage_main_I_III", {}),
                "ajcc_stage_full": clin.get("ajcc_pathologic_stage_full"),
                "histology_collapsed": clin.get("histology_collapsed_ductal_lobular_other", {}),
                "histology_full": clin.get("histology_primary_diagnosis_full"),
                "age_at_diagnosis": clin.get("age_at_diagnosis", {}),
                "limitations": [
                    RESEARCH_DISCLAIMER,
                    "Non-significant age Kruskal-Wallis test (p=0.3921) does not rule out age-related confounding.",
                    "Complete-case counts vary due to missing clinical records (AJCC main stage I-III N=547, collapsed histology N=600, age N=583).",
                    "Clinical association patterns depend substantially on fusion weighting (Hungarian-aligned ARI=0.4018; age becomes significant under equal-variance weighting).",
                ],
            }

        vr = self.loader.load_json("validation_report.json")
        clin = vr.get("equal_variance_sensitivity_analysis", {}).get("clinical_associations", {})
        if not clin:
            raise ReportDataError(
                "Equal-variance clinical association results are not stored.",
                status_code=404,
            )
        return {
            "partition": partition.value,
            "partition_label": SENSITIVITY_PARTITION_LABEL,
            "research_status": RESEARCH_DISCLAIMER,
            "fdr_method": "Benjamini-Hochberg Step-Up FDR (4-test family)",
            "multiple_testing_family": clin.get("fdr_4test_family", {}),
            "ajcc_stage_main_I_III": clin.get("stage_main", {}),
            "ajcc_stage_full": None,
            "histology_collapsed": clin.get("histology_collapsed", {}),
            "histology_full": None,
            "age_at_diagnosis": clin.get("age", {}),
            "limitations": [
                RESEARCH_DISCLAIMER,
                "Equal-variance sensitivity partition shows significant age differences across clusters (Kruskal-Wallis H=14.6534, BH-FDR p=0.0043, epsilon^2=0.0252); statistical significance does not imply biological superiority of fusion weighting.",
                "Full uncollapsed stage and full primary diagnosis sub-tables were stored only for the primary CNV-weighted partition.",
                "No external validation cohort is available.",
            ],
        }

    def get_markers_summary(self, partition: PartitionOption) -> Dict[str, Any]:
        """Return candidate marker summary for CNV-weighted; 404 for uncomputed equal-variance."""
        if partition == PartitionOption.EQUAL_VARIANCE:
            raise ReportDataError(
                "Candidate molecular marker testing was not computed or stored for 'equal_variance'; missing partition results are not recomputed.",
                status_code=404,
            )

        cm = self.loader.load_json("candidate_markers_report.json")
        return {
            "partition": partition.value,
            "partition_label": PRIMARY_PARTITION_LABEL,
            "research_status": RESEARCH_DISCLAIMER,
            "analysis_status": str(cm.get("analysis_status", "")),
            "statistical_method": cm.get("statistical_method", {}),
            "circularity_warning": (
                "IMPORTANT: Post-clustering selection circularity (double-dipping). Clusters were discovered using "
                "these same variance-selected omics features; p-values and effect sizes are descriptive context only "
                "and must NOT be interpreted as independent biomarker discovery or clinical validity."
            ),
            "top_n_per_subgroup": int(cm.get("top_n_per_subgroup", 20)),
            "fdr_alpha": float(cm.get("fdr_alpha", 0.05)),
            "modalities": cm.get("modalities", {}),
            "limitations": [
                RESEARCH_DISCLAIMER,
                "Post-clustering circularity: feature selection and clustering were performed on the same dataset.",
                "Restricted scope: tests only variance-filtered subsets (2,000 RNA / 500 miRNA / 3,000 CpG probes), not the full genome.",
                "Incomplete annotation coverage: 2,000/2,000 RNA HGNC symbols mapped, while 0/500 miRNA MIMAT IDs and 0/3,000 CpG cg probe IDs have local offline gene-symbol tables.",
                "Clusters 3 and 4 have weak separation in the primary partition (0 features with |r_rb| >= 0.50 in RNA/miRNA; only 2 in Methylation Cluster 3 and 0 in Cluster 4).",
            ],
        }

    def get_validation_summary(self, partition: PartitionOption) -> Dict[str, Any]:
        """Return clustering benchmarks, algorithm comparison, PAM50-like provenance, and sensitivity."""
        vr = self.loader.load_json("validation_report.json")
        svm = vr.get("single_vs_multiomics", {})
        audit = vr.get("clustering_algorithm_and_selection_audit", {})
        pam50 = vr.get("pam50_provenance", {})
        eq_full = vr.get("equal_variance_sensitivity_analysis", {})
        hungarian = eq_full.get("hungarian_alignment", {})

        feature_disclaimer = (
            "Internal geometric indices (Silhouette, Davies-Bouldin, Calinski-Harabasz) depend on embedding "
            "dimensionality and distance scale (12-30 single-omics PCs vs. 25 Joint PCs vs. 20 SNF spectral eigenvectors) "
            "and are NOT directly comparable across different feature spaces."
        )

        pam50_block = {
            "provenance": pam50,
            "important_notice": (
                "PAM50-like labels were computed internally from TCGA HiSeqV2 RNA expression via cohort median centering "
                "and Spearman correlation to Parker et al. (2009) centroids. Official PAM50 calls are absent from GDC clinical.tsv; "
                "therefore PAM50-like concordance is NOT independent external validation."
            ),
        }

        if partition == PartitionOption.CNV_WEIGHTED:
            return {
                "partition": partition.value,
                "partition_label": PRIMARY_PARTITION_LABEL,
                "research_status": RESEARCH_DISCLAIMER,
                "k_selected": 4,
                "cluster_selection_audit": audit.get("cluster_selection_documentation", {}),
                "single_vs_multiomics": {
                    "early_fusion_weighting_audit": svm.get("early_fusion_weighting_audit", {}),
                    "modality_pca_preprocessing": svm.get("modality_pca_preprocessing", {}),
                    "comparison_table": svm.get("comparison_table", []),
                },
                "algorithm_comparison_k4": audit.get("method_comparison_table_k4", []),
                "early_fusion_kmeans_k2_to_k8": audit.get("early_fusion_kmeans_k2_to_k8", []),
                "consensus_comparable_stability_k4": vr.get("consensus_comparable_stability_k4", {}),
                "pam50_like_comparison": pam50_block,
                "equal_variance_partition_comparison": {
                    "hungarian_alignment": hungarian,
                    "equal_variance_row": next(
                        (
                            r
                            for r in svm.get("comparison_table", [])
                            if "Equal-Variance" in str(r.get("representation", ""))
                        ),
                        None,
                    ),
                },
                "feature_space_disclaimer": feature_disclaimer,
                "unavailable_sections_note": None,
                "limitations": [
                    RESEARCH_DISCLAIMER,
                    "k=4 was selected with exploratory RNA-derived PAM50-like guidance despite higher Silhouette/stability at k=2 and k=3, and is NOT independent validation.",
                    "Cluster assignments are sensitive to fusion block weighting (Hungarian-aligned ARI=0.4018 between CNV-weighted and equal-variance partitions).",
                    "Internal cluster metrics are not directly comparable across differing PCA/SNF embedding spaces.",
                    "No external validation cohort is available in this study.",
                ],
            }

        # Equal-variance sensitivity partition: return stored slice + nulls for uncomputed algorithm/k-sweep comparisons
        eq_row = next(
            (
                r
                for r in svm.get("comparison_table", [])
                if "Equal-Variance" in str(r.get("representation", ""))
            ),
            None,
        )
        baseline_row = next(
            (
                r
                for r in svm.get("comparison_table", [])
                if "Baseline" in str(r.get("representation", ""))
            ),
            None,
        )
        if eq_row is None:
            raise ReportDataError(
                "Equal-variance validation summary row is not stored.",
                status_code=404,
            )

        return {
            "partition": partition.value,
            "partition_label": SENSITIVITY_PARTITION_LABEL,
            "research_status": RESEARCH_DISCLAIMER,
            "k_selected": 4,
            "cluster_selection_audit": audit.get("cluster_selection_documentation", {}),
            "single_vs_multiomics": {
                "early_fusion_weighting_audit": svm.get("early_fusion_weighting_audit", {}),
                "equal_variance_k4_metrics": eq_row,
                "comparison_table": [r for r in (eq_row, baseline_row) if r is not None],
            },
            "algorithm_comparison_k4": None,
            "early_fusion_kmeans_k2_to_k8": None,
            "consensus_comparable_stability_k4": None,
            "pam50_like_comparison": pam50_block,
            "equal_variance_partition_comparison": {
                "hungarian_alignment": hungarian,
                "cnv_weighted_baseline_label": PRIMARY_PARTITION_LABEL,
            },
            "feature_space_disclaimer": feature_disclaimer,
            "unavailable_sections_note": (
                "Multi-algorithm comparisons (Hierarchical, Spectral, Consensus), Consensus CDF AUC/bootstrap stability, "
                "and k=2..8 parameter sweeps were executed only for the primary CNV-weighted partition and are returned as null "
                "here without recomputation."
            ),
            "limitations": [
                RESEARCH_DISCLAIMER,
                "Multi-algorithm (Hierarchical/Spectral/Consensus) and k=2..8 comparisons are unavailable (null) for equal_variance because only K-Means k=4 sensitivity was computed.",
                "Equal-variance early fusion yields lower Silhouette (0.1123 vs 0.1409) and bootstrap stability (ARI 0.8386 vs 0.9294) than CNV-weighted fusion.",
                "k=4 selection relied on exploratory RNA-derived PAM50-like guidance rather than independent validation.",
                "No external validation cohort is available.",
            ],
        }

    def list_downloadable_files(self) -> Dict[str, Any]:
        """List approved downloadable artifacts from the explicit allow-list (never exposing paths)."""
        items: List[Dict[str, Any]] = []
        root = self.loader.settings.project_root.resolve()
        for spec in ALLOWED_FILES.values():
            target = (root / spec.relative_path).resolve()
            is_safe = target.is_relative_to(root) and target.is_file()
            size_bytes = target.stat().st_size if is_safe else None
            items.append(
                {
                    "file_id": spec.file_id,
                    "filename": spec.filename,
                    "media_type": spec.media_type,
                    "category": spec.category,
                    "description": spec.description,
                    "available": is_safe,
                    "size_bytes": size_bytes,
                    "download_url": f"/api/files/{spec.file_id}",
                }
            )
        return {
            "research_status": RESEARCH_DISCLAIMER,
            "total_files": len(items),
            "files": items,
        }

    def resolve_download_file(self, file_id: str) -> tuple[AllowedFileSpec, Any]:
        """Strictly validate file_id against allow-list and guard against traversal/unsafe paths."""
        if any(tok in file_id for tok in ("..", "/", "\\", "\x00")):
            raise ReportDataError("Forbidden file identifier.", status_code=403)

        spec = ALLOWED_FILES.get(file_id)
        if spec is None:
            raise ReportDataError(f"Unknown downloadable file_id '{file_id}'.", status_code=404)

        root = self.loader.settings.project_root.resolve()
        candidate = (root / spec.relative_path).resolve()
        if not (
            candidate.is_relative_to(self.loader.settings.reports_dir)
            or candidate.is_relative_to(self.loader.settings.figures_dir)
        ):
            raise ReportDataError("Access denied outside approved report/figure directories.", status_code=403)

        if not candidate.is_file():
            raise ReportDataError(f"Approved artifact '{spec.filename}' is not currently present.", status_code=404)

        return spec, candidate
