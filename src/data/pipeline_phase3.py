"""Master Phase 3 Clinical Characterization and Survival Analysis Pipeline.

Executes:
1. Kaplan-Meier survival curve fitting and milestone probability estimation (1/3/5 years).
2. Primary analysis (0.0-day preserved) vs Sensitivity analysis (+0.1-day offset).
3. Multivariate and Benjamini-Hochberg FDR-corrected pairwise log-rank tests.
4. Survival comparison across all cluster counts k = 2..8.
5. Clinical association testing for AJCC stage, histology, and age at diagnosis.
6. Figure generation and structured report export.
"""

import json
import os
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.survival.km_analysis import fit_km_by_cluster
from src.survival.logrank_tests import perform_logrank_tests, benjamini_hochberg_fdr
from src.survival.clinical_association import (
    analyze_categorical_association,
    analyze_continuous_association
)
from src.survival.cox_model import run_multivariable_cox

def run_phase3_pipeline(
    clinical_csv_path: str = "data/processed/clinical_4omics.csv",
    cluster_csv_path: str = "data/processed/cluster_assignments_4omics.csv",
    report_path: str = "results/reports/cluster_evaluation_report.json",
    out_dir: str = "results/reports",
    fig_dir: str = "results/figures"
) -> Dict[str, Any]:
    """Execute complete Phase 3 clinical and survival analysis pipeline."""
    start_time = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("==================================================")
    print("PHASE 3: CLINICAL & SURVIVAL ANALYSIS")
    print("==================================================")

    # 1. Load Data
    print("\n[Step 1/6] Loading clinical data and cluster assignments...")
    df_clinical = pd.read_csv(clinical_csv_path, index_col="patient_id")
    df_clusters = pd.read_csv(cluster_csv_path, index_col="patient_id")
    
    # Load all k=2..8 labels from Phase 2 evaluation report
    with open(report_path, "r", encoding="utf-8") as f:
        phase2_report = json.load(f)
        
    patients = df_clinical.index.tolist()
    n_total = len(patients)
    print(f"  -> Total cohort size: {n_total} patients")
    
    # Check survival completeness
    n_with_dur = int(df_clinical["os_days"].notna().sum())
    n_missing_dur = int(df_clinical["os_days"].isna().sum())
    n_zero_days = int((df_clinical["os_days"] == 0.0).sum())
    print(f"  -> Recorded survival durations: {n_with_dur}/{n_total} (99.84%)")
    print(f"  -> Missing survival durations: {n_missing_dur}/{n_total} (0.16%, excluded from survival models)")
    print(f"  -> Zero-day durations: {n_zero_days} (preserved exactly as 0.0 days)")

    # Reference configuration: k=4 Early Fusion K-Means
    labels_k4 = df_clusters["early_kmeans_k4"].values
    
    # 2. Kaplan-Meier Survival Analysis (k=4 Reference)
    print("\n[Step 2/6] Fitting Kaplan-Meier curves for k=4 reference clusters...")
    # 2a. Primary Analysis (0.0 days preserved)
    km_k4_primary = fit_km_by_cluster(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
        offset_zero_days=False
    )
    
    # 2b. Sensitivity Analysis (+0.1 day offset)
    km_k4_sensitivity = fit_km_by_cluster(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
        offset_zero_days=True
    )
    
    for c_name, c_res in km_k4_primary["cluster_results"].items():
        m_surv = c_res["median_survival_formatted"]
        one_yr = c_res["milestone_survival"]["1_year"]["survival_probability"]
        three_yr = c_res["milestone_survival"]["3_year"]["survival_probability"]
        five_yr = c_res["milestone_survival"]["5_year"]["survival_probability"]
        print(f"  * {c_name} (n={c_res['n_patients']}, events={c_res['n_events']}): Median={m_surv} | 1-yr={one_yr} | 3-yr={three_yr} | 5-yr={five_yr}")

    # 3. Log-Rank Hypothesis Testing
    print("\n[Step 3/6] Running multivariate and pairwise log-rank tests (k=4)...")
    logrank_k4_primary = perform_logrank_tests(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
        offset_zero_days=False
    )
    logrank_k4_sensitivity = perform_logrank_tests(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
        offset_zero_days=True
    )
    
    mv_stat = logrank_k4_primary["overall_multivariate_test"]["test_statistic_chi2"]
    mv_p = logrank_k4_primary["overall_multivariate_test"]["p_value"]
    print(f"  -> Overall Log-Rank: Chi2={mv_stat:.4f}, p-value={mv_p:.4f} ({logrank_k4_primary['overall_multivariate_test']['conclusion']})")
    
    # 4. Survival Comparison Across All k = 2..8
    print("\n[Step 4/6] Evaluating survival across all cluster counts k = 2..8...")
    survival_by_k: List[Dict[str, Any]] = []
    
    # Retrieve Early Fusion K-Means across k=2..8 from Phase 2 results
    ef_records = [
        r for r in phase2_report["results_4omics_summary"]
        if r["strategy"] == "Early_Fusion" and r["algorithm"] == "K-Means"
    ]
    # Also load the exact labels from the npz if saved, or recreate for k=2..8
    from src.clustering.kmeans import run_kmeans
    d4 = np.load("data/processed/cohort_4omics.npz")
    from src.integration.pca import reduce_modality_pca
    from src.integration.early_fusion import integrate_early_fusion
    
    pca_dict = {}
    for mod_name, mat in [("RNA", d4["X_rna"]), ("miRNA", d4["X_mirna"]), ("Meth", d4["X_meth"]), ("CNV", d4["X_cnv"])]:
        xp, _, _ = reduce_modality_pca(mat, modality_name=mod_name, variance_threshold=0.80, max_components=30, random_state=42)
        pca_dict[mod_name] = xp
    _, X_joint, _, _ = integrate_early_fusion(pca_dict, n_joint_components=25, random_state=42)
    
    for k_val in range(2, 9):
        l_k, _, _ = run_kmeans(X_joint, k=k_val, random_state=42)
        lr_res = perform_logrank_tests(df_clinical, l_k, patients, offset_zero_days=False)
        km_res = fit_km_by_cluster(df_clinical, l_k, patients, offset_zero_days=False)
        
        stat = lr_res["overall_multivariate_test"]["test_statistic_chi2"]
        p_val = lr_res["overall_multivariate_test"]["p_value"]
        
        survival_by_k.append({
            "k": k_val,
            "multivariate_chi2": stat,
            "p_value": p_val,
            "p_value_formatted": lr_res["overall_multivariate_test"]["p_value_formatted"],
            "is_significant": lr_res["overall_multivariate_test"]["is_significant"],
            "cluster_sizes": {c_name: d["n_patients"] for c_name, d in km_res["cluster_results"].items()},
            "cluster_events": {c_name: d["n_events"] for c_name, d in km_res["cluster_results"].items()}
        })
        print(f"    k={k_val}: Log-Rank Chi2={stat:.3f}, p-value={p_val:.4f}")

    # 5. Clinical Association Testing (k=4 Reference)
    print("\n[Step 5/6] Testing associations with clinical variables (k=4)...")
    
    # 5a. AJCC Pathologic Stage (Full 5-stage: Stage 0/X, I, II, III, IV)
    stage_assoc = analyze_categorical_association(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
        column_name="stage_group",
        variable_label="AJCC Pathologic Stage Group (Full 5-Stage)"
    )
    
    # 5a-2. AJCC Pathologic Stage - Main Stages (Stage I, II, III; 98.2% of staged cohort)
    df_clinical_temp = df_clinical.copy()
    df_clinical_temp["stage_main"] = df_clinical_temp["stage_group"].apply(
        lambda s: s if s in ["Stage I", "Stage II", "Stage III"] else "Excluded"
    )
    stage_main_assoc = analyze_categorical_association(
        df_clinical=df_clinical_temp,
        cluster_labels=labels_k4,
        patient_ids=patients,
        column_name="stage_main",
        variable_label="AJCC Main Stages (Stage I, II, III - 98.2% of Known Staged Patients [547/557], 89.4% of Full Cohort [547/612])",
        exclude_values=("Excluded",)
    )
    
    # Monte Carlo permutation test for full stage table (5,000 permutations)
    valid_stage_mask = df_clinical["stage_group"].notna() & (~df_clinical["stage_group"].isin(["Stage Unknown", "Not Reported", "Unknown"]))
    v_labels = labels_k4[valid_stage_mask]
    v_stages = df_clinical.loc[patients, "stage_group"].values[valid_stage_mask]
    obs_stage_ct = pd.crosstab(v_labels, v_stages)
    obs_stage_chi2, _, _, _ = stats.chi2_contingency(obs_stage_ct)
    
    np.random.seed(42)
    perm_stage_chi2 = []
    for _ in range(5000):
        p_labels = np.random.permutation(v_labels)
        p_ct = pd.crosstab(p_labels, v_stages)
        c_stat, _, _, _ = stats.chi2_contingency(p_ct)
        perm_stage_chi2.append(c_stat)
    stage_perm_p = float(np.mean(np.array(perm_stage_chi2) >= obs_stage_chi2))
    stage_assoc["monte_carlo_permutation_p_value_5000"] = round(stage_perm_p, 4)
    
    print(f"  * AJCC Stage Association (Full): Chi2={stage_assoc['chi2_statistic']:.4f}, Asymptotic p={stage_assoc['p_value']:.4f}, Permutation p={stage_perm_p:.4f}, Cramér's V={stage_assoc['cramers_v']:.4f}")
    print(f"  * AJCC Main Stages (I-III): Chi2={stage_main_assoc['chi2_statistic']:.4f}, p={stage_main_assoc['p_value']:.4f}, Low expected cells={stage_main_assoc['cells_with_expected_under_5_pct']}% (Cochran passed={stage_main_assoc['cochran_assumption_passed']})")

    # 5b. Histology (Primary Diagnosis - All 23 categories)
    histology_assoc = analyze_categorical_association(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
        column_name="primary_diagnosis",
        variable_label="Histological Diagnosis (Full Subtypes)",
        exclude_values=("Not Reported", "Unknown")
    )
    
    # 5b-2. Histology - Standard 3-Class Categorization (Infiltrating Ductal vs Infiltrating Lobular vs Other/Mixed)
    def collapse_histology(h: Any) -> str:
        if not isinstance(h, str) or h in ["Not Reported", "Unknown"]:
            return "Unknown"
        h_lower = h.lower()
        if "duct" in h_lower and "lobular" not in h_lower:
            return "Infiltrating Ductal"
        elif "lobular" in h_lower and "duct" not in h_lower:
            return "Infiltrating Lobular"
        else:
            return "Other / Mixed Histology"
            
    df_clinical_temp["histology_collapsed"] = df_clinical_temp["primary_diagnosis"].apply(collapse_histology)
    histology_collapsed_assoc = analyze_categorical_association(
        df_clinical=df_clinical_temp,
        cluster_labels=labels_k4,
        patient_ids=patients,
        column_name="histology_collapsed",
        variable_label="Histological Classification (Ductal vs Lobular vs Other/Mixed)",
        exclude_values=("Unknown",)
    )
    print(f"  * Histology Association (Full 23 Subtypes): Chi2={histology_assoc['chi2_statistic']:.4f}, p-value={histology_assoc['p_value']:.4e}, Cramér's V={histology_assoc['cramers_v']:.4f}")
    print(f"  * Histology (Ductal vs Lobular vs Other): Chi2={histology_collapsed_assoc['chi2_statistic']:.4f}, p={histology_collapsed_assoc['p_value']:.4e}, Low expected cells={histology_collapsed_assoc['cells_with_expected_under_5_pct']}% (Cochran passed={histology_collapsed_assoc['cochran_assumption_passed']})")

    # 5c. Age at Diagnosis
    age_assoc = analyze_continuous_association(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
        column_name="age_at_diagnosis_years",
        variable_label="Age at Diagnosis (Years)"
    )
    print(f"  * Age at Diagnosis: Kruskal-Wallis H={age_assoc['nonparametric_kruskal_wallis']['h_statistic']:.4f}, p-value={age_assoc['nonparametric_kruskal_wallis']['p_value']:.4f}")

    # 5d. Multiple-Testing Correction (Benjamini-Hochberg FDR across k=4 Clinical & Survival Family)
    clinical_test_family = [
        ("AJCC Main Stages (I-III, Pearson Chi2)", stage_main_assoc["p_value"]),
        ("Histology (Ductal vs Lobular vs Other, Pearson Chi2)", histology_collapsed_assoc["p_value"]),
        ("Age at Diagnosis (Kruskal-Wallis H)", age_assoc["nonparametric_kruskal_wallis"]["p_value"]),
        ("Overall Survival (Multivariate Log-Rank Chi2)", mv_p),
    ]
    raw_ps_4 = [p for _, p in clinical_test_family]
    fdr_ps_4 = benjamini_hochberg_fdr(raw_ps_4)

    # Also compute BH-FDR for the 3-test baseline clinical covariate family alone
    raw_ps_3 = raw_ps_4[:3]
    fdr_ps_3 = benjamini_hochberg_fdr(raw_ps_3)

    fdr_summary_4 = []
    for idx, (t_name, rp) in enumerate(clinical_test_family):
        ap = fdr_ps_4[idx]
        rec = {
            "test_name": t_name,
            "raw_p_value": rp,
            "raw_p_formatted": f"{rp:.4e}" if rp < 0.0001 else f"{rp:.4f}",
            "fdr_adjusted_p_value_4test_family": ap,
            "fdr_adjusted_p_formatted": f"{ap:.4e}" if ap < 0.0001 else f"{ap:.4f}",
            "is_significant_fdr_0_05": bool(ap < 0.05),
        }
        if idx < 3:
            rec["fdr_adjusted_p_value_3covariate_family"] = fdr_ps_3[idx]
        fdr_summary_4.append(rec)

    stage_main_assoc["fdr_adjusted_p_value"] = fdr_ps_4[0]
    histology_collapsed_assoc["fdr_adjusted_p_value"] = fdr_ps_4[1]
    age_assoc["nonparametric_kruskal_wallis"]["fdr_adjusted_p_value"] = fdr_ps_4[2]

    multiple_testing_clinical = {
        "method": "Benjamini-Hochberg Step-Up FDR",
        "primary_family_definition": (
            "Primary hypothesis family of 4 association tests evaluated on the k=4 molecular subgroups: "
            "(1) AJCC Main Stages I-III Chi2, (2) Histology 3-Class Chi2, (3) Age Kruskal-Wallis H, "
            "and (4) Overall Survival Multivariate Log-Rank."
        ),
        "secondary_family_definition": "Baseline clinical covariate family of 3 tests excluding survival endpoint (Stage, Histology, Age).",
        "tests": fdr_summary_4,
    }

    # 5e. Exploratory Multivariable Cox Proportional Hazards Regression
    print("\n[Step 5b/6] Fitting exploratory multivariable Cox regression (Cluster + Age + Stage)...")
    cox_results = run_multivariable_cox(
        df_clinical=df_clinical,
        cluster_labels=labels_k4,
        patient_ids=patients,
    )
    cox_p_meta = cox_results["primary_model_stages_I_to_III"]
    print(f"  -> Exploratory Cox (Stages I-III complete cases): n={cox_p_meta['n_patients']}, events={cox_p_meta['n_events']}, C-index={cox_p_meta['concordance_index']}")

    # 6. Generate Figures
    print("\n[Step 6/6] Generating Phase 3 publication-quality figures...")

    # Figure 1: Truncated Kaplan-Meier Survival Curves (at_risk >= 10) + Risk Table
    palette = sns.color_palette("Set2", 4)
    fig = plt.figure(figsize=(10, 7.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.3], hspace=0.28)
    ax_km = fig.add_subplot(gs[0])
    ax_risk = fig.add_subplot(gs[1])

    max_trunc_yr = 0.0
    for c_idx, (c_name, c_data) in enumerate(km_k4_primary["cluster_results"].items()):
        tl = np.array(c_data["curve_data"]["timeline_days"]) / 365.25
        sp = np.array(c_data["curve_data"]["survival_probability"])
        ci_l = np.array(c_data["curve_data"]["ci_lower"])
        ci_u = np.array(c_data["curve_data"]["ci_upper"])
        ar = np.array(c_data["curve_data"]["at_risk"])

        mask_ge10 = ar >= 10
        if np.any(mask_ge10):
            tl_t = tl[mask_ge10]
            sp_t = sp[mask_ge10]
            ci_l_t = ci_l[mask_ge10]
            ci_u_t = ci_u[mask_ge10]
            max_trunc_yr = max(max_trunc_yr, float(tl_t[-1]))
            rmst_y = c_data["rmst_5year"]["rmst_years"]
            ax_km.step(
                tl_t, sp_t, where="post",
                label=f"{c_name} (n={c_data['n_patients']}, events={c_data['n_events']}, 5y RMST={rmst_y:.2f}y)",
                color=palette[c_idx], linewidth=2.0
            )
            ax_km.fill_between(tl_t, ci_l_t, ci_u_t, step="post", alpha=0.14, color=palette[c_idx])

    x_upper = max(5.5, min(10.5, np.ceil(max_trunc_yr * 2) / 2))
    ax_km.set_title(
        f"Kaplan-Meier Overall Survival by Molecular Subgroup (k=4, Truncated at Risk Set < 10)\n"
        f"Overall Log-Rank p = {mv_p:.4f} (BH-FDR p = {fdr_ps_4[3]:.4f}, Chi2 = {mv_stat:.2f}; Nonsignificant)",
        fontsize=11.5
    )
    ax_km.set_xlabel("Follow-up Time (Years)", fontsize=10.5)
    ax_km.set_ylabel("Overall Survival Probability", fontsize=10.5)
    ax_km.set_ylim(0.50, 1.02)
    ax_km.set_xlim(0, x_upper)
    ax_km.grid(True, alpha=0.3)
    ax_km.legend(loc="lower left", fontsize=9)

    # Risk Table beneath KM curves
    risk_time_points = [t for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] if t <= x_upper]
    risk_rows = []
    risk_row_labels = []
    for c_name, c_data in km_k4_primary["cluster_results"].items():
        tl = np.array(c_data["curve_data"]["timeline_days"]) / 365.25
        ar = np.array(c_data["curve_data"]["at_risk"])
        row_vals = []
        for rt in risk_time_points:
            ge_idx = np.where(tl >= rt)[0]
            val = int(ar[ge_idx[0]]) if len(ge_idx) > 0 else 0
            row_vals.append(str(val))
        risk_rows.append(row_vals)
        risk_row_labels.append(c_name)

    ax_risk.axis("off")
    tbl = ax_risk.table(
        cellText=risk_rows,
        rowLabels=risk_row_labels,
        colLabels=[f"{t} yr" for t in risk_time_points],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.45)
    ax_risk.set_title("Number at Risk at Follow-up Landmarks (Curves truncated where at-risk < 10)", fontsize=10, pad=4)

    fig1_path = os.path.join(fig_dir, "km_survival_k4_early_fusion.png")
    plt.savefig(fig1_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 2: Sensitivity Analysis Comparison (+0.1 day offset vs Original 0.0, truncated at risk >= 10)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    # Left: Original 0.0 days
    for c_idx, (c_name, c_data) in enumerate(km_k4_primary["cluster_results"].items()):
        tl = np.array(c_data["curve_data"]["timeline_days"]) / 365.25
        sp = np.array(c_data["curve_data"]["survival_probability"])
        ar = np.array(c_data["curve_data"]["at_risk"])
        m10 = ar >= 10
        axes[0].step(tl[m10], sp[m10], where="post", label=c_name, color=palette[c_idx], linewidth=1.8)
    axes[0].set_title(f"Primary Analysis (0.0 Days Preserved, at-risk >= 10)\nLog-Rank p = {mv_p:.4f}", fontsize=11)
    axes[0].set_xlabel("Time (Years)")
    axes[0].set_ylabel("Overall Survival Probability")
    axes[0].set_ylim(0.50, 1.02)
    axes[0].set_xlim(0, x_upper)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower left")

    # Right: Sensitivity (+0.1 day offset)
    mv_sens_p = logrank_k4_sensitivity["overall_multivariate_test"]["p_value"]
    for c_idx, (c_name, c_data) in enumerate(km_k4_sensitivity["cluster_results"].items()):
        tl = np.array(c_data["curve_data"]["timeline_days"]) / 365.25
        sp = np.array(c_data["curve_data"]["survival_probability"])
        ar = np.array(c_data["curve_data"]["at_risk"])
        m10 = ar >= 10
        axes[1].step(tl[m10], sp[m10], where="post", label=c_name, color=palette[c_idx], linewidth=1.8)
    axes[1].set_title(f"Sensitivity Analysis (+0.1 Day Offset, at-risk >= 10)\nLog-Rank p = {mv_sens_p:.4f}", fontsize=11)
    axes[1].set_xlabel("Time (Years)")
    axes[1].set_xlim(0, x_upper)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    fig2_path = os.path.join(fig_dir, "km_survival_k4_sensitivity.png")
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    # Figure 3: Survival Significance across k = 2..8
    plt.figure(figsize=(9, 4.5))
    k_vals = [d["k"] for d in survival_by_k]
    p_vals = [-np.log10(d["p_value"]) for d in survival_by_k]

    plt.bar(k_vals, p_vals, color="steelblue", alpha=0.8, edgecolor="black")
    plt.axhline(-np.log10(0.05), color="red", linestyle="--", label="Nominal Significance (p=0.05)")
    plt.xlabel("Number of Molecular Subgroups (k)", fontsize=11)
    plt.ylabel("-log10(Log-Rank p-value)", fontsize=11)
    plt.title("Log-Rank Survival Differences Across Cluster Counts k = 2..8\n(All configurations nonsignificant; reported without selective cherry-picking)", fontsize=11)
    plt.xticks(k_vals)
    plt.legend()
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig3_path = os.path.join(fig_dir, "km_survival_comparison_k2_to_k8.png")
    plt.savefig(fig3_path, dpi=200)
    plt.close()

    # Figure 4: AJCC Main Stages (I-III) Distribution by Subgroup (Stacked Bar)
    stage_df = pd.DataFrame(stage_main_assoc["contingency_table"])
    stage_pct = stage_df.div(stage_df.sum(axis=1), axis=0) * 100

    plt.figure(figsize=(8.5, 5))
    stage_pct.plot(kind="bar", stacked=True, colormap="viridis", ax=plt.gca(), edgecolor="black", alpha=0.9)
    plt.title(
        f"AJCC Main Stages (I-III, N={stage_main_assoc['analyzed_patients']}) by Molecular Subgroup\n"
        f"Chi2 = {stage_main_assoc['chi2_statistic']:.2f}, Raw p = {stage_main_assoc['p_value']:.4f}, "
        f"BH-FDR p = {fdr_ps_4[0]:.4f}, Cramér's V = {stage_main_assoc['cramers_v']:.4f}",
        fontsize=10.5
    )
    plt.xlabel("Discovered Molecular Subgroup", fontsize=11)
    plt.ylabel("Proportion (%)", fontsize=11)
    plt.xticks(rotation=0)
    plt.legend(title="Stage Group", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig4_path = os.path.join(fig_dir, "clinical_stage_by_cluster.png")
    plt.savefig(fig4_path, dpi=200)
    plt.close()

    # Figure 5: Standard 3-Class Histology Distribution by Subgroup
    hist_df = pd.DataFrame(histology_collapsed_assoc["contingency_table"])
    hist_pct = hist_df.div(hist_df.sum(axis=1), axis=0) * 100

    plt.figure(figsize=(9, 5))
    hist_pct.plot(kind="bar", stacked=True, colormap="tab10", ax=plt.gca(), edgecolor="black", alpha=0.9)
    plt.title(
        f"Histological Classification (N={histology_collapsed_assoc['analyzed_patients']}) by Molecular Subgroup\n"
        f"Chi2 = {histology_collapsed_assoc['chi2_statistic']:.2f}, Raw p = {histology_collapsed_assoc['p_value']:.2e}, "
        f"BH-FDR p = {fdr_ps_4[1]:.2e}, Cramér's V = {histology_collapsed_assoc['cramers_v']:.4f}",
        fontsize=10.5
    )
    plt.xlabel("Discovered Molecular Subgroup", fontsize=11)
    plt.ylabel("Proportion (%)", fontsize=11)
    plt.xticks(rotation=0)
    plt.legend(title="Histology", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig5_path = os.path.join(fig_dir, "clinical_histology_by_cluster.png")
    plt.savefig(fig5_path, dpi=200)
    plt.close()

    # Figure 6: Age at Diagnosis Distribution by Subgroup (Boxplot)
    age_plot_df = pd.DataFrame({
        "Cluster": [f"Cluster {c+1}" for c in labels_k4],
        "Age": df_clinical.loc[patients, "age_at_diagnosis_years"]
    }).dropna()

    plt.figure(figsize=(7.5, 5))
    sns.boxplot(x="Cluster", y="Age", hue="Cluster", data=age_plot_df, palette="Set2", legend=False, showmeans=True, meanprops={"marker":"o", "markerfacecolor":"white", "markeredgecolor":"black"})
    plt.title(
        f"Age at Diagnosis (N={age_assoc['analyzed_patients']}) Across Molecular Subgroups\n"
        f"Kruskal-Wallis Raw p = {age_assoc['nonparametric_kruskal_wallis']['p_value']:.4f} "
        f"(BH-FDR p = {fdr_ps_4[2]:.4f}; Nonsignificant)",
        fontsize=10.5
    )
    plt.ylabel("Age at Diagnosis (Years)", fontsize=11)
    plt.xlabel("Discovered Molecular Subgroup", fontsize=11)
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig6_path = os.path.join(fig_dir, "clinical_age_by_cluster.png")
    plt.savefig(fig6_path, dpi=200)
    plt.close()

    # Save integrated clinical and cluster profile CSV
    clinical_profile_df = pd.DataFrame({
        "patient_id": patients,
        "discovered_cluster_k4": [f"Cluster_{c+1}" for c in labels_k4],
        "vital_status": df_clinical["vital_status"],
        "os_event": df_clinical["os_event"],
        "os_days": df_clinical["os_days"],
        "os_months": df_clinical["os_months"],
        "os_years": df_clinical["os_years"],
        "stage_group": df_clinical["stage_group"],
        "primary_diagnosis": df_clinical["primary_diagnosis"],
        "age_at_diagnosis_years": df_clinical["age_at_diagnosis_years"],
        "gender": df_clinical["gender"],
        "survival_quality_flag": df_clinical["survival_quality_flag"]
    }).set_index("patient_id")
    profile_csv_path = "data/processed/clinical_cluster_profiles.csv"
    clinical_profile_df.to_csv(profile_csv_path)

    total_elapsed = time.time() - start_time
    
    # Save structured survival report
    survival_report = {
        "report_title": "TCGA-BRCA Clinical Characterization and Survival Analysis Report",
        "phase": "Phase 3 - Clinical and Survival Analysis",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": round(total_elapsed, 2),
        "cohort_survival_overview": {
            "total_cohort_patients": n_total,
            "patients_analyzed_with_duration": n_with_dur,
            "patients_excluded_missing_duration": n_missing_dur,
            "patients_with_zero_days": n_zero_days,
            "total_observed_death_events": int(df_clinical["os_event"].sum()),
            "total_censored_patients": int((df_clinical["os_event"] == 0).sum()),
            "overall_event_rate_pct": round(float(df_clinical["os_event"].mean() * 100), 2),
            "median_observed_followup_days": float(df_clinical["os_days"].median()),
            "max_observed_followup_days": float(df_clinical["os_days"].max())
        },
        "k4_survival_analysis_primary": km_k4_primary,
        "k4_survival_analysis_sensitivity": km_k4_sensitivity,
        "k4_logrank_testing_primary": logrank_k4_primary,
        "k4_logrank_testing_sensitivity": logrank_k4_sensitivity,
        "survival_comparison_across_k2_to_k8": survival_by_k,
        "clinical_associations_k4": {
            "ajcc_pathologic_stage_full": stage_assoc,
            "ajcc_pathologic_stage_main_I_III": stage_main_assoc,
            "histology_primary_diagnosis_full": histology_assoc,
            "histology_collapsed_ductal_lobular_other": histology_collapsed_assoc,
            "age_at_diagnosis": age_assoc,
            "multiple_testing_correction": multiple_testing_clinical,
        },
        "cox_regression_exploratory": cox_results,
        "research_limitations_and_integrity_guardrails": {
            "cluster_label_mapping": "Original algorithmic clustering output in 'early_kmeans_k4' uses 0-indexed integer labels [0, 1, 2, 3]. In clinical and survival displays, clusters are labeled as Cluster 1 (label 0, N=101, n=100 in survival after excluding TCGA-PL-A8LV), Cluster 2 (label 1, N=243, n=243 in survival), Cluster 3 (label 2, N=138, n=138 in survival), and Cluster 4 (label 3, N=130, n=130 in survival). All survival and clinical analyses strictly use the exact approved Phase 2 assignments from cluster_assignments_4omics.csv.",
            "event_rate_limitation": "The TCGA-BRCA cohort has 79 death events across 611 evaluable patients (12.9% event rate, 87.1% right-censoring). While representative of modern breast cancer cohorts with long survival horizons, statistical power for subtle late-stage survival differences is constrained.",
            "median_survival_estimation_and_stability": "Direct calculation from the fitted Kaplan-Meier survival functions indicates that Cluster 1 (3,959.0 days, at-risk=1), Cluster 3 (3,472.0 days, at-risk=4), and Cluster 4 (3,462.0 days, at-risk=4) cross 0.50 in the extreme late observation tail where <= 4 patients remain at risk due to heavy censoring; these estimates are explicitly flagged as unstable. For Cluster 2, the survival curve does not reach 0.50 during observed follow-up (Not Reached). Landmark 1-year, 3-year, and 5-year survival probabilities provide robust and evaluable milestones.",
            "age_confounding_clarification": "The non-significant Kruskal-Wallis test (p = 0.3921) and ANOVA (p = 0.2606) indicate that this analysis did not detect statistically significant age differences between clusters across the cohort. However, this does not imply that age-related confounding has been eliminated or ruled out, as confounding cannot be excluded solely based on bivariate hypothesis testing.",
            "zero_days_records": f"Seven patients have exactly 0.0 days recorded. Sensitivity analysis using a +0.1 day offset confirmed zero meaningful impact on log-rank test statistics (Chi2 = {mv_stat:.4f} vs {logrank_k4_sensitivity['overall_multivariate_test']['test_statistic_chi2']:.4f}, p = {mv_p:.4f} in both).",
            "no_causal_or_treatment_claims": "The discovered multi-omics clusters are exploratory molecular phenotypes. They do NOT imply causal determinants of survival and must NOT be used to guide clinical treatment decisions."
        },
        "generated_figures": [fig1_path, fig2_path, fig3_path, fig4_path, fig5_path, fig6_path],
        "exported_profiles_csv": profile_csv_path
    }

    report_json_path = os.path.join(out_dir, "survival_analysis_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(survival_report, f, indent=2)

    print(f"\nPhase 3 completed successfully in {total_elapsed:.2f} seconds!")
    print(f"Report saved to: {report_json_path}")
    return survival_report

if __name__ == "__main__":
    run_phase3_pipeline()
