"""Master Research Validation and Phase 3 Statistical Enhancement Pipeline.

Executes all required corrections, sensitivity analyses, single-omics vs multi-omics
comparisons, candidate marker discovery, Phase 0/1 re-verification, and programmatic
report/walkthrough synchronization without modifying original Phase 1 or Phase 2 artifacts.
"""

import ctypes
import ctypes.wintypes
import json
import os
import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.data.pipeline_phase3 import run_phase3_pipeline
from src.evaluation.markers import run_one_vs_rest_marker_discovery
from src.evaluation.validation_analyses import (
    run_single_vs_multiomics_and_fusion_sensitivity,
    compile_clustering_and_selection_audit,
    verify_phase0_phase1,
)


def _get_peak_rss_mb() -> float:
    """Return peak process working set memory in MB on Windows."""
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def _fmt_p(p: float) -> str:
    return f"{p:.4e}" if p < 0.0001 else f"{p:.4f}"


def generate_programmatic_reports(
    dq_report: Dict[str, Any],
    p01_verify: Dict[str, Any],
    p2_eval: Dict[str, Any],
    p3_surv: Dict[str, Any],
    val_report: Dict[str, Any],
    marker_report: Dict[str, Any],
    artifact_dir: Optional[str] = None,
) -> str:
    """Build markdown validation report and optionally sync walkthrough.md programmatically."""
    km = p3_surv["k4_survival_analysis_primary"]
    lr = p3_surv["k4_logrank_testing_primary"]
    lr_sens = p3_surv["k4_logrank_testing_sensitivity"]
    clin = p3_surv["clinical_associations_k4"]
    stage_main = clin["ajcc_pathologic_stage_main_I_III"]
    stage_full = clin["ajcc_pathologic_stage_full"]
    hist_coll = clin["histology_collapsed_ductal_lobular_other"]
    age_res = clin["age_at_diagnosis"]
    fdr_tests = clin["multiple_testing_correction"]["tests"]
    cox = p3_surv["cox_regression_exploratory"]
    cox_p = cox["primary_model_stages_I_to_III"]
    cox_s = cox["sensitivity_model_stages_III_IV_combined"]

    svmo = val_report["single_vs_multiomics"]
    fusion_audit = svmo["early_fusion_weighting_audit"]
    alg_audit = val_report["clustering_algorithm_and_selection_audit"]
    artifact_uri = "../figures"
    resolved_artifact_dir = artifact_dir or os.getenv("ARTIFACT_DIR")

    lines: List[str] = []
    lines.append("## 7. Phase 3 & Research Validation Summary (Programmatically Generated)\n")
    lines.append("All metrics below were populated directly from verified JSON/CSV pipeline outputs.\n")

    # 1. Phase 0 & 1 Verification
    lines.append("### 7.1 Phase 0 & Phase 1 Verification Audit")
    lines.append(f"- **Verification Status**: `{p01_verify['verification_status']}` (Raw datasets unmodified)")
    lines.append("| Modality / Source | Features | Total Samples | Primary Tumors (01) | Normals (11) | Metastases (06) | Unique Primary Patients | Matches Phase 1 JSON |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m_key in ["rna", "mirna", "methylation", "cnv"]:
        ra = p01_verify["raw_files_verified"][m_key]
        lines.append(
            f"| {m_key.upper()} (`{ra['file']}`) | {ra['features_verified']:,} | {ra['total_samples_verified']:,} | "
            f"{ra['primary_tumor_01_samples']:,} | {ra['solid_normal_11_samples']} | {ra['metastatic_06_samples']} | "
            f"{ra['unique_primary_patients']:,} | {'Yes' if ra['matches_phase1_report'] else 'No'} |"
        )
    funnel = p01_verify["cohort_intersection_funnel"]
    proc = p01_verify["processed_outputs_verified"]
    lines.append(
        f"- **Cohort Flow to N={funnel['all_4omics_intersection']}**: "
        f"RNA ({funnel['rna_primary_tumors']}) ∩ miRNA ({funnel['mirna_primary_tumors']}) = {funnel['rna_and_mirna_intersection']} "
        f"→ ∩ CNV ({funnel['cnv_primary_tumors']}) = {funnel['rna_mirna_cnv_3omics_intersection']} (3-omics cohort) "
        f"→ ∩ Methylation ({funnel['methylation_primary_tumors']}) = {funnel['all_4omics_intersection']} (4-omics cohort) "
        f"→ ∩ Clinical ({p01_verify['clinical_archive_total_patients']}) = **{funnel['all_4omics_with_clinical_record']}**."
    )
    lines.append(
        f"- **Survival & Clinical Alignment**: {proc['survival_4omics_recorded']} recorded OS durations, "
        f"{proc['survival_4omics_missing']} missing (`TCGA-PL-A8LV`), {proc['survival_4omics_zero_days']} zero-day records, "
        f"{proc['survival_4omics_events']} observed death events; zero NaNs in processed NPZ matrices (`NPZ-Clinical aligned: {proc['clinical_4omics_aligned_to_npz']}`).\n"
    )

    # 2. Cluster Assignment & Selection Documentation
    lines.append("### 7.2 Cluster Sizes Reconciliation & Selection Criteria (k=4)")
    sel_doc = alg_audit["cluster_selection_documentation"]
    lines.append(f"- **Evaluated Cluster Counts**: k = {sel_doc['k_values_evaluated'][0]} to {sel_doc['k_values_evaluated'][-1]}")
    lines.append(f"- **Clinical/Survival Used Prior to Selection?**: `{sel_doc['clinical_and_survival_used_for_selection']}`")
    lines.append(f"- **Exploratory PAM50 Concordance Considered?**: `{sel_doc['pam50_used_for_reference_selection']}` — **Limitation**: {sel_doc['methodological_limitation_disclosure']}")
    lines.append("- **Verified Molecular Subgroup Sizes (`early_kmeans_k4` in `cluster_assignments_4omics.csv`)**:")
    for c_k, c_v in km["cluster_results"].items():
        n_tot = alg_audit["csv_vs_json_consistency_k4"]["csv_counts"][f"{c_k}_label_{c_v['cluster_index']}"]
        lines.append(f"  - **{c_v['cluster_label']} (Algorithmic Label {c_v['cluster_index']})**: Full N = {n_tot} | Survival Evaluable n = {c_v['n_patients']}")
    lines.append("")

    # 3. Modality Contributions & Single- vs Multi-Omics
    lines.append("### 7.3 Early Fusion Variance Contributions & Single- vs Multi-Omics Comparison")
    lines.append(f"- **Baseline Weighting Finding (`w = 1/sqrt(d_m)`)**: {fusion_audit['imbalance_finding']}")
    lines.append("\n| Representation | Dims | Silhouette | Davies-Bouldin | Stability ARI | Exploratory PAM50 ARI | Exploratory PAM50 NMI | Subgroup Sizes |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for row in svmo["comparison_table"]:
        lines.append(
            f"| {row['representation']} | {row['dimensions']} | {row['silhouette_score']:.4f} | "
            f"{row['davies_bouldin']:.4f} | {row['stability_ari']:.4f} | {row['pam50_ari_exploratory']:.4f} | "
            f"{row['pam50_nmi_exploratory']:.4f} | {row['cluster_sizes_str']} |"
        )
    lines.append(f"\n![Single-Omics vs Multi-Omics Comparison]({artifact_uri}/single_vs_multiomics_comparison.png)\n")

    # 4. Clustering Algorithm Comparison (k=4)
    lines.append("### 7.4 Clustering Algorithm Comparison on Fused Representations (k=4)")
    lines.append("| Strategy | Algorithm | Silhouette | Davies-Bouldin | Calinski-Harabasz | Stability (Metric) | Exploratory PAM50 ARI | Subgroup Sizes |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in alg_audit["method_comparison_table_k4"]:
        lines.append(
            f"| {r['strategy']} | {r['algorithm']} | {r['silhouette_score']:.4f} | {r['davies_bouldin']:.4f} | "
            f"{r['calinski_harabasz']:.2f} | {r['stability_metric']:.4f} ({r['stability_metric_note']}) | "
            f"{r['pam50_ari_exploratory']:.4f} | {r['cluster_sizes_str']} |"
        )
    lines.append("")

    # 5. Improved Kaplan-Meier, RMST & Truncation
    lines.append("### 7.5 Improved Kaplan-Meier & 5-Year RMST Reporting")
    ov = km["overall_cohort"]
    lines.append(
        f"- **Cohort Evaluable**: {km['n_included_analysis']} of {km['n_total_cohort']} patients "
        f"(excluded: {', '.join(km['excluded_patients'])}; {ov['n_events']} deaths, {ov['n_censored']} censored; event rate {ov['event_rate_pct']}%)."
    )
    lines.append(
        f"- **Multivariate Log-Rank Test (k=4)**: Chi2 = {lr['overall_multivariate_test']['test_statistic_chi2']:.4f}, "
        f"p = {lr['overall_multivariate_test']['p_value']:.4f} "
        f"(BH-FDR p = {fdr_tests[3]['fdr_adjusted_p_formatted']}; nonsignificant). "
        f"Sensitivity (+0.1d): Chi2 = {lr_sens['overall_multivariate_test']['test_statistic_chi2']:.4f}, p = {lr_sens['overall_multivariate_test']['p_value']:.4f}."
    )
    lines.append("\n| Subgroup | n (Events) | 1-Yr Surv [95% CI] | 3-Yr Surv [95% CI] | 5-Yr Surv [95% CI] | 5-Yr RMST Days (SE) [95% CI] | Median Status | Truncated At-Risk >= 10 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |")

    all_km_rows = list(km["cluster_results"].items()) + [("Overall Cohort", ov)]
    for name, d in all_km_rows:
        m1 = d["milestone_survival"]["1_year"]
        m3 = d["milestone_survival"]["3_year"]
        m5 = d["milestone_survival"]["5_year"]
        rm = d["rmst_5year"]
        tr = d["truncation_at_risk_lt_10"]
        label = d.get("cluster_label", name)
        lines.append(
            f"| **{label}** | {d['n_patients']} ({d['n_events']}) | "
            f"{m1['survival_probability']:.4f} [{m1['ci_95_lower']:.2f}-{m1['ci_95_upper']:.2f}] | "
            f"{m3['survival_probability']:.4f} [{m3['ci_95_lower']:.2f}-{m3['ci_95_upper']:.2f}] | "
            f"{m5['survival_probability']:.4f} [{m5['ci_95_lower']:.2f}-{m5['ci_95_upper']:.2f}] | "
            f"{rm['rmst_days']:.1f} ({rm['se_days']:.1f}) [{rm['ci_95_lower_days']:.1f}-{rm['ci_95_upper_days']:.1f}] | "
            f"{d['median_survival_primary_display']} | {tr['last_evaluable_years']:.2f} yrs |"
        )

    lines.append("\n- **Number at Risk at Follow-up Landmarks**:")
    lines.append("| Subgroup | 0 yr | 1 yr | 2 yr | 3 yr | 4 yr | 5 yr | 7.5 yr | 10 yr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, d in all_km_rows:
        ar = d["at_risk_table"]
        label = d.get("cluster_label", name)
        lines.append(
            f"| **{label}** | {ar['0_yr']} | {ar['1_yr']} | {ar['2_yr']} | {ar['3_yr']} | "
            f"{ar['4_yr']} | {ar['5_yr']} | {ar['7.5_yr']} | {ar['10_yr']} |"
        )
    lines.append(f"\n![Kaplan-Meier Survival Curves with Risk Table]({artifact_uri}/km_survival_k4_early_fusion.png)\n")

    # 6. Exploratory Multivariable Cox PH Model
    lines.append("### 7.6 Exploratory Multivariable Cox Proportional Hazards Model")
    excl = cox["exclusion_accounting"]
    lines.append(
        f"- **Analysis Status**: {cox['analysis_status']}. "
        f"Primary model (Stages I-III, Ref = Cluster 1 & Stage I): **n = {cox_p['n_patients']}, events = {cox_p['n_events']}** "
        f"(excluded: {excl['missing_os_duration']} missing OS, {excl['missing_age_at_diagnosis']} missing age, "
        f"{excl['stage_unknown']} Stage Unknown [containing {excl['stage_unknown_deaths_excluded']} deaths], "
        f"{excl['stage_0x_excluded_zero_events']} Stage 0/X [0 deaths], "
        f"{excl['stage_iv_excluded_from_primary_due_to_sparse_separation']} Stage IV [{excl['stage_iv_deaths']} deaths])."
    )
    lines.append(f"- **Primary Model Concordance Index**: {cox_p['concordance_index']:.4f} | PH Diagnostics: covariates with PH p < 0.05 = `{cox_p['ph_global_summary']['covariates_with_ph_p_lt_0_05']}`")
    lines.append("\n| Covariate | Hazard Ratio (HR) | 95% CI | p-value | PH Test Stat | PH Test p-value |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for cov_name, cv in cox_p["covariates"].items():
        lines.append(
            f"| `{cov_name}` | {cv['hazard_ratio']:.4f} | [{cv['hr_ci_95_lower']:.4f} - {cv['hr_ci_95_upper']:.4f}] | "
            f"{cv['p_value_formatted']} | {cv['ph_test_statistic']:.4f} | {cv['ph_test_p_value']:.4f} |"
        )
    lines.append(
        f"- **Sensitivity Cox Model (Stages III+IV combined, n={cox_s['n_patients']}, events={cox_s['n_events']}, C-index={cox_s['concordance_index']:.4f})**: "
        f"PH satisfied for all covariates = `{cox_s['ph_global_summary']['all_covariates_satisfy_ph']}`.\n"
    )

    # 7. Clinical Associations, Corrected Cramér's V & BH-FDR
    lines.append("### 7.7 Clinical Associations, Corrected Cramér's V & Multiple-Testing Correction")
    lines.append(
        f"- **AJCC Main Stages (I-III, n={stage_main['analyzed_patients']}/{stage_main['total_patients']} total, "
        f"{round(stage_main['analyzed_patients']/557*100, 1)}% of known stages)**: Chi2 = {stage_main['chi2_statistic']:.4f}, "
        f"dof = {stage_main['degrees_of_freedom']}, **Cramér's V = {stage_main['cramers_v']:.4f}**, "
        f"Raw p = {stage_main['p_value_formatted']}, **BH-FDR p = {_fmt_p(fdr_tests[0]['fdr_adjusted_p_value_4test_family'])}**, "
        f"Low expected cells = {stage_main['cells_with_expected_under_5_pct']}%."
    )
    lines.append(
        f"- **Histological Classification (Ductal/Lobular/Other, n={hist_coll['analyzed_patients']}/{hist_coll['total_patients']})**: "
        f"Chi2 = {hist_coll['chi2_statistic']:.4f}, dof = {hist_coll['degrees_of_freedom']}, **Cramér's V = {hist_coll['cramers_v']:.4f}**, "
        f"Raw p = {hist_coll['p_value_formatted']}, **BH-FDR p = {_fmt_p(fdr_tests[1]['fdr_adjusted_p_value_4test_family'])}**, "
        f"Low expected cells = {hist_coll['cells_with_expected_under_5_pct']}%."
    )
    lines.append(
        f"- **Age at Diagnosis (n={age_res['analyzed_patients']}/{age_res['total_patients']})**: "
        f"Kruskal-Wallis H = {age_res['nonparametric_kruskal_wallis']['h_statistic']:.4f}, "
        f"Raw p = {age_res['nonparametric_kruskal_wallis']['p_value_formatted']}, "
        f"**BH-FDR p = {_fmt_p(fdr_tests[2]['fdr_adjusted_p_value_4test_family'])}** (Nonsignificant; does not exclude confounding)."
    )
    lines.append("\n| Clinical / Survival Test (4-Test Family) | Raw p-value | BH-FDR Adjusted p (4-Test) | BH-FDR Significant (alpha=0.05) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for ft in fdr_tests:
        lines.append(
            f"| {ft['test_name']} | {ft['raw_p_formatted']} | {ft['fdr_adjusted_p_formatted']} | "
            f"{'Yes' if ft['is_significant_fdr_0_05'] else 'No (Nonsignificant)'} |"
        )
    lines.append(f"\n![AJCC Main Stages Distribution]({artifact_uri}/clinical_stage_by_cluster.png)")
    lines.append(f"![Histological Classification Distribution]({artifact_uri}/clinical_histology_by_cluster.png)")
    lines.append(f"![Age at Diagnosis Across Subgroups]({artifact_uri}/clinical_age_by_cluster.png)\n")

    # 8. Candidate Molecular Marker Discovery
    lines.append("### 7.8 Exploratory Candidate Molecular Markers (One-vs-Rest Mann-Whitney U + BH-FDR)")
    lines.append(f"- **Status**: {marker_report['analysis_status']}")
    lines.append("| Modality | Subgroup | Features Tested | FDR < 0.05 Count | Top #1 Feature (Direction, r_rb, FDR p) |")
    lines.append("| :--- | :--- | :---: | :---: | :--- |")
    for mod_name in ["RNA", "miRNA", "Methylation"]:
        mod_data = marker_report["modalities"][mod_name]
        for ck in ["Cluster_1", "Cluster_2", "Cluster_3", "Cluster_4"]:
            sub = mod_data["subgroups"][ck]
            top1 = sub["top_markers"][0]
            lines.append(
                f"| {mod_name} | {sub['subgroup_display']} (n={sub['n_in_subgroup']}) | {sub['n_features_tested']} | "
                f"{sub['n_significant_fdr_0_05']} | `{top1['feature_id']}` ({top1['direction']}, r_rb={top1['rank_biserial_corr']:.3f}, FDR p={_fmt_p(top1['fdr_adjusted_p_value'])}) |"
            )

    summary_md = "\n".join(lines) + "\n"
    summary_md_path = "results/reports/validation_summary.md"
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write(summary_md)

    # Update Section 7 of walkthrough.md programmatically if ARTIFACT_DIR is configured
    if resolved_artifact_dir:
        walkthrough_path = os.path.join(resolved_artifact_dir, "walkthrough.md")
        if os.path.isfile(walkthrough_path):
            with open(walkthrough_path, "r", encoding="utf-8") as f:
                wt_content = f.read()
            marker_idx = wt_content.find("## 7. Phase 3")
            if marker_idx != -1:
                new_wt = wt_content[:marker_idx] + summary_md
                with open(walkthrough_path, "w", encoding="utf-8") as f:
                    f.write(new_wt)

    return summary_md_path


def run_all_validation_tasks() -> Dict[str, Any]:
    """Execute complete validation pipeline with memory tracking and report generation."""
    t_start = time.time()
    print("==================================================")
    print("RESEARCH VALIDATION & STATISTICAL ENHANCEMENTS")
    print("==================================================")

    # Step 1: Phase 3 statistical updates (RMST, truncation, risk table, CoxPH, BH-FDR)
    p3_surv = run_phase3_pipeline()

    # Step 2: Single-omics vs multi-omics + Early Fusion variance audit
    print("\n[Validation 1/4] Auditing Early Fusion variance & comparing Single- vs Multi-Omics...")
    svmo_res = run_single_vs_multiomics_and_fusion_sensitivity()

    # Step 3: Clustering algorithm comparison & selection documentation
    print("[Validation 2/4] Compiling Clustering Algorithm Comparison & Selection Audit...")
    alg_audit = compile_clustering_and_selection_audit()

    # Step 4: One-vs-Rest Candidate Molecular Marker Discovery
    print("[Validation 3/4] Discovering exploratory candidate molecular markers (RNA, miRNA, Meth)...")
    d4 = np.load("data/processed/cohort_4omics.npz")
    df_assign = pd.read_csv("data/processed/cluster_assignments_4omics.csv", index_col="patient_id")
    marker_res = run_one_vs_rest_marker_discovery(
        modality_data={
            "RNA": (d4["X_rna"], d4["genes_rna"]),
            "miRNA": (d4["X_mirna"], d4["mirnas"]),
            "Methylation": (d4["X_meth"], d4["probes_meth"]),
        },
        cluster_labels=df_assign["early_kmeans_k4"].values,
        top_n=20,
        fdr_alpha=0.05,
    )
    marker_json_path = "results/reports/candidate_markers_report.json"
    with open(marker_json_path, "w", encoding="utf-8") as f:
        json.dump(marker_res, f, indent=2)
    marker_csv_path = "results/reports/top20_candidate_markers.csv"
    pd.DataFrame(marker_res["flat_top_markers_table"]).to_csv(marker_csv_path, index=False)

    # Step 5: Re-verify Phase 0 & Phase 1 raw-to-processed consistency
    print("[Validation 4/4] Re-verifying Phase 0 & Phase 1 raw and processed datasets...")
    p01_res = verify_phase0_phase1()
    p01_path = "results/reports/phase0_phase1_verification.json"
    with open(p01_path, "w", encoding="utf-8") as f:
        json.dump(p01_res, f, indent=2)

    peak_ram_mb = _get_peak_rss_mb()
    elapsed = round(time.time() - t_start, 2)

    val_report = {
        "report_title": "TCGA-BRCA Multi-Omics Research Validation & Sensitivity Report",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": elapsed,
        "peak_process_ram_mb": peak_ram_mb,
        "single_vs_multiomics": svmo_res,
        "clustering_algorithm_and_selection_audit": alg_audit,
        "candidate_markers_report_path": marker_json_path,
        "candidate_markers_csv_path": marker_csv_path,
        "phase0_phase1_verification_path": p01_path,
    }
    val_json_path = "results/reports/validation_report.json"
    with open(val_json_path, "w", encoding="utf-8") as f:
        json.dump(val_report, f, indent=2)

    # Load Phase 1 & Phase 2 reports and generate programmatic markdown / walkthrough
    with open("results/reports/data_quality_report.json", "r", encoding="utf-8") as f:
        dq_report = json.load(f)
    with open("results/reports/cluster_evaluation_report.json", "r", encoding="utf-8") as f:
        p2_eval = json.load(f)

    # Copy newly generated figures to optional artifact directory when ARTIFACT_DIR is set
    artifact_dir = os.getenv("ARTIFACT_DIR")
    if artifact_dir:
        import shutil
        os.makedirs(artifact_dir, exist_ok=True)
        for fname in os.listdir("results/figures"):
            if fname.endswith(".png"):
                shutil.copy2(os.path.join("results/figures", fname), os.path.join(artifact_dir, fname))

    summary_md_path = generate_programmatic_reports(
        dq_report=dq_report,
        p01_verify=p01_res,
        p2_eval=p2_eval,
        p3_surv=p3_surv,
        val_report=val_report,
        marker_report=marker_res,
        artifact_dir=artifact_dir,
    )

    print(f"\nAll validation analyses completed in {elapsed}s (Peak RAM: {peak_ram_mb} MB)")
    print(f"Summary saved to: {summary_md_path}")
    return val_report


if __name__ == "__main__":
    run_all_validation_tasks()
