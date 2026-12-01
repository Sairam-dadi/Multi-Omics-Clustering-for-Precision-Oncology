"""Unit tests for research validation modules, statistical enhancements, and report consistency."""

import json
import os
import pytest
import numpy as np
import pandas as pd

from src.integration.early_fusion import integrate_early_fusion
from src.survival.km_analysis import fit_km_by_cluster, FIVE_YEAR_DAYS
from src.survival.clinical_association import analyze_categorical_association
from src.survival.cox_model import run_multivariable_cox
from src.survival.logrank_tests import benjamini_hochberg_fdr
from src.evaluation.markers import run_one_vs_rest_marker_discovery


def test_rmst_greenwood_analytical_exact():
    """Verify compute_rmst_greenwood step integral and variance on exact analytical values."""
    from lifelines import KaplanMeierFitter
    from src.survival.km_analysis import compute_rmst_greenwood

    # 4 patients: death at t=1.0, censored at t=2.0, death at t=3.0, alive at t=5.0
    durations = np.array([1.0, 2.0, 3.0, 5.0])
    events = np.array([1, 0, 1, 0])
    kmf = KaplanMeierFitter().fit(durations, events)
    rmst = compute_rmst_greenwood(kmf, tau=4.0)

    # Analytical S(t): 1.0 on [0,1), 0.75 on [1,3), 0.375 on [3,4]
    # Area = 1*1.0 + 2*0.75 + 1*0.375 = 2.875 -> rounded to 2 decimals (2.88)
    assert abs(rmst["rmst_days"] - round(2.875, 2)) < 1e-4
    # Tail integrals: after t=1 -> 2*0.75 + 1*0.375 = 1.875; var1 = (1.875^2)*(1/(4*3)) = 0.29296875
    # after t=3 -> 1*0.375 = 0.375; var2 = (0.375^2)*(1/(2*1)) = 0.0703125
    expected_se = np.sqrt(0.29296875 + 0.0703125)
    assert abs(rmst["se_days"] - round(expected_se, 2)) <= 0.01


def test_cramers_v_formula_exact():
    """Verify V = sqrt(chi2 / (n * min(r-1, c-1)))."""
    df_clin = pd.read_csv("data/processed/clinical_4omics.csv", index_col="patient_id")
    df_clust = pd.read_csv("data/processed/cluster_assignments_4omics.csv", index_col="patient_id")
    patients = df_clin.index.tolist()
    labels = df_clust["early_kmeans_k4"].values

    df_tmp = df_clin.copy()
    df_tmp["stage_main"] = df_tmp["stage_group"].apply(
        lambda s: s if s in ["Stage I", "Stage II", "Stage III"] else "Excluded"
    )
    res_stage = analyze_categorical_association(
        df_tmp, labels, patients, "stage_main", exclude_values=("Excluded",)
    )
    expected_v = np.sqrt(res_stage["chi2_statistic"] / (res_stage["analyzed_patients"] * 2))
    assert abs(res_stage["cramers_v"] - expected_v) < 1e-3
    assert res_stage["analyzed_patients"] == 547
    assert abs(res_stage["cramers_v"] - 0.1418) < 0.001


def test_rmst_and_km_risk_truncation():
    """Verify 5-year RMST with Greenwood SE/CI, risk table, and truncation tracking."""
    np.random.seed(42)
    n = 80
    patient_ids = [f"PT_{i:03d}" for i in range(n)]
    clusters = np.array([0] * 40 + [1] * 40)
    durations = np.random.exponential(scale=1800, size=n)
    events = np.random.binomial(1, 0.25, size=n)

    df_clin = pd.DataFrame({
        "patient_id": patient_ids,
        "os_days": durations,
        "os_event": events,
        "survival_quality_flag": ["Valid"] * n,
    }).set_index("patient_id")

    res = fit_km_by_cluster(df_clin, clusters, patient_ids)
    assert "overall_cohort" in res
    c1 = res["cluster_results"]["Cluster_1"]
    rmst = c1["rmst_5year"]
    assert 0.0 < rmst["rmst_days"] <= FIVE_YEAR_DAYS
    assert rmst["se_days"] >= 0.0
    assert rmst["ci_95_lower_days"] <= rmst["rmst_days"] <= rmst["ci_95_upper_days"]
    assert "at_risk_table" in c1
    assert c1["at_risk_table"]["0_yr"] == 40
    assert c1["truncation_at_risk_lt_10"]["min_at_risk_threshold"] == 10
    assert len(c1["curve_data"]["at_risk"]) == len(c1["curve_data"]["timeline_days"])


def test_cox_model_outputs_and_ph_diagnostics():
    """Verify Cox regression HRs, CIs, p-values, and proportional hazards diagnostics."""
    np.random.seed(42)
    n = 120
    patient_ids = [f"PT_{i:03d}" for i in range(n)]
    clusters = np.array([0, 1, 2, 3] * 30)
    stages = np.random.choice(
        ["Stage I", "Stage II", "Stage III", "Stage Unknown"],
        size=n,
        p=[0.22, 0.45, 0.23, 0.10],
    )
    ages = np.random.normal(58, 10, size=n)
    ages[0] = np.nan  # test complete-case exclusion
    durations = np.random.exponential(scale=1500, size=n)
    events = np.random.binomial(1, 0.40, size=n)

    df_clin = pd.DataFrame({
        "patient_id": patient_ids,
        "os_days": durations,
        "os_event": events,
        "age_at_diagnosis_years": ages,
        "stage_group": stages,
    }).set_index("patient_id")

    res = run_multivariable_cox(df_clin, clusters, patient_ids)
    assert sum(s["patients_excluded"] for s in res["sequential_exclusion_flow"]) == res["exclusion_accounting"]["primary_model_total_excluded"]
    pm = res["primary_model_stages_I_to_III"]
    assert pm["n_fitted_coefficients"] == 6
    assert abs(pm["events_per_variable_epv"] - (pm["n_events"] / 6.0)) < 0.02
    assert "Cluster_2" in pm["covariates"]
    assert "Stage_II" in pm["covariates"]
    assert "age_at_diagnosis_years" in pm["covariates"]
    unk_m = res["sensitivity_model_other_unknown_merged"]
    assert unk_m["n_patients"] == 119
    assert "Stage_Other_Unknown" in unk_m["covariates"]
    for cov in pm["covariates"].values():
        assert cov["hazard_ratio"] > 0
        assert cov["hr_ci_95_lower"] <= cov["hazard_ratio"] <= cov["hr_ci_95_upper"]
        assert 0.0 <= cov["ph_test_p_value"] <= 1.0


def test_equal_variance_early_fusion_weighting():
    """Verify equal_variance mode equalizes total variance contribution per modality."""
    np.random.seed(42)
    X1 = (np.random.randn(100, 30) * 5.0).astype(np.float32)
    X2 = (np.random.randn(100, 10) * 0.5).astype(np.float32)
    mods = {"BigMod": X1, "SmallMod": X2}

    _, _, _, summ_sqrt = integrate_early_fusion(mods, n_joint_components=15, weighting_mode="sqrt_dim")
    _, _, _, summ_eq = integrate_early_fusion(mods, n_joint_components=15, weighting_mode="equal_variance")

    # sqrt_dim should be heavily imbalanced toward BigMod
    assert summ_sqrt["modality_variance_contributions"]["BigMod"]["weighted_concat_variance_pct"] > 90.0
    # equal_variance must yield exact 50% / 50%
    np.testing.assert_allclose(
        summ_eq["modality_variance_contributions"]["BigMod"]["weighted_concat_variance_pct"],
        50.0,
        atol=0.1,
    )
    np.testing.assert_allclose(
        summ_eq["modality_variance_contributions"]["SmallMod"]["weighted_concat_variance_pct"],
        50.0,
        atol=0.1,
    )


def test_multiple_testing_family_fdr():
    """Verify BH-FDR monotonicity on clinical association family."""
    raw = [0.0012, 1.30e-17, 0.3921, 0.3169]
    adj = benjamini_hochberg_fdr(raw)
    assert adj[1] < adj[0] < 0.05
    assert adj[2] > 0.05 and adj[3] > 0.05


def test_differential_marker_discovery():
    """Verify one-vs-rest Mann-Whitney U effect sizes, FDR, and top ranking."""
    np.random.seed(42)
    n_pts = 80
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20 + [3] * 20)
    X_rna = np.random.randn(n_pts, 30).astype(np.float32)
    # Inject strong biomarker in subgroup 0 at gene 0
    X_rna[:20, 0] += 4.0
    genes = [f"GENE_{i}" for i in range(30)]

    res = run_one_vs_rest_marker_discovery(
        modality_data={"RNA": (X_rna, genes)},
        cluster_labels=labels,
        top_n=10,
    )
    top1 = res["modalities"]["RNA"]["subgroups"]["Cluster_1"]["top_markers"][0]
    assert top1["feature_id"] == "GENE_0"
    assert abs(top1["rank_biserial_corr"]) >= 0.80
    assert res["modalities"]["RNA"]["subgroups"]["Cluster_1"]["n_abs_rank_biserial_ge_0_5"] >= 1
    assert res["modalities"]["RNA"]["subgroups"]["Cluster_1"]["n_abs_rank_biserial_ge_0_3"] >= 1
    assert top1["is_fdr_significant"] is True


def test_generated_reports_consistency_with_source_csv():
    """Verify generated JSON reports match actual source CSVs and NPZ matrices."""
    required_files = [
        "results/reports/data_quality_report.json",
        "results/reports/cluster_evaluation_report.json",
        "results/reports/survival_analysis_report.json",
        "results/reports/validation_report.json",
        "results/reports/candidate_markers_report.json",
        "results/reports/phase0_phase1_verification.json",
    ]
    for p in required_files:
        assert os.path.isfile(p), f"Missing generated report: {p}"

    df_assign = pd.read_csv("data/processed/cluster_assignments_4omics.csv", index_col="patient_id")
    df_clin = pd.read_csv("data/processed/clinical_4omics.csv", index_col="patient_id")
    surv_rep = json.load(open("results/reports/survival_analysis_report.json"))
    val_rep = json.load(open("results/reports/validation_report.json"))
    p01_rep = json.load(open("results/reports/phase0_phase1_verification.json"))

    # Verify Phase 0/1 status
    assert p01_rep["discrepancies"] == []

    # Verify Phase 2 baseline exact sizes 101 / 243 / 138 / 130
    csv_counts = df_assign["early_kmeans_k4"].value_counts().sort_index().to_dict()
    assert csv_counts == {0: 101, 1: 243, 2: 138, 3: 130}
    assert val_rep["single_vs_multiomics"]["phase2_baseline_exact_reproduction"]["exact_array_equal"] is True

    # Verify Survival analyzed counts (excluding 1 missing OS patient in Cluster 0)
    km_res = surv_rep["k4_survival_analysis_primary"]["cluster_results"]
    assert km_res["Cluster_1"]["n_patients"] == 100
    assert km_res["Cluster_2"]["n_patients"] == 243
    assert km_res["Cluster_3"]["n_patients"] == 138
    assert km_res["Cluster_4"]["n_patients"] == 130
    assert surv_rep["k4_survival_analysis_primary"]["n_included_analysis"] == int(df_clin["os_days"].notna().sum())

    # Verify Stage I-III N=547 and Cramér's V ~ 0.1418
    stage_main = surv_rep["clinical_associations_k4"]["ajcc_pathologic_stage_main_I_III"]
    assert stage_main["analyzed_patients"] == 547
    assert abs(stage_main["cramers_v"] - 0.1418) < 0.001

    # Verify single-omics vs multi-omics table completeness (4 single + 2 multi = 6)
    comp_table = val_rep["single_vs_multiomics"]["comparison_table"]
    assert len(comp_table) == 6
    names = [r["representation"] for r in comp_table]
    assert any("RNA only" in n for n in names)
    assert any("miRNA only" in n for n in names)
    assert any("Methylation only" in n for n in names)
    assert any("CNV only" in n for n in names)
    assert any("Equal-Variance" in n for n in names)

    # Verify mutually exclusive Cox exclusions reconcile 612->532 and 79->50, EPV=8.33
    cox = surv_rep["cox_regression_exploratory"]
    flow = cox["sequential_exclusion_flow"]
    assert sum(s["patients_excluded"] for s in flow) == 80
    assert sum(s["deaths_lost"] for s in flow) == 29
    assert flow[-1]["patients_remaining"] == 532
    assert flow[-1]["deaths_remaining"] == 50
    pm = cox["primary_model_stages_I_to_III"]
    assert pm["n_fitted_coefficients"] == 6
    assert abs(pm["events_per_variable_epv"] - 8.33) < 0.01
    assert pm["covariates"]["age_at_diagnosis_years"]["ph_assumption_violated"] is True
    unk_m = cox["sensitivity_model_other_unknown_merged"]
    assert unk_m["n_patients"] == 582 and unk_m["n_events"] == 76 and unk_m["n_fitted_coefficients"] == 7

    # Verify consensus comparable stability & equal-variance sensitivity alignment
    assert "consensus_comparable_stability_k4" in val_rep
    assert "equal_variance_sensitivity_analysis" in val_rep
    assert val_rep["equal_variance_sensitivity_analysis"]["hungarian_alignment"]["matched_patients"] == 389

    # Verify marker discovery effect-size counts and annotation metadata
    m_rep = json.load(open("results/reports/candidate_markers_report.json"))
    sub1_rna = m_rep["modalities"]["RNA"]["subgroups"]["Cluster_1"]
    assert "n_abs_rank_biserial_ge_0_5" in sub1_rna and "n_abs_rank_biserial_ge_0_3" in sub1_rna
    assert sub1_rna["n_abs_rank_biserial_ge_0_5"] <= sub1_rna["n_abs_rank_biserial_ge_0_3"]


def test_single_vs_multiomics_function_execution(tmp_path):
    """Verify single-omics and multi-omics comparison pipeline runs cleanly into tmp_path."""
    from src.evaluation.validation_analyses import run_single_vs_multiomics_and_fusion_sensitivity
    res = run_single_vs_multiomics_and_fusion_sensitivity(fig_dir=str(tmp_path))
    assert (tmp_path / "single_vs_multiomics_comparison.png").is_file()
    assert res["n_patients"] == 612
    assert res["phase2_baseline_exact_reproduction"]["exact_array_equal"] is True
    assert len(res["comparison_table"]) == 6
    eq_contrib = res["early_fusion_weighting_audit"]["sensitivity_equal_variance_summary"]["modality_variance_contributions"]
    for mod in ["RNA", "miRNA", "Methylation", "CNV"]:
        assert abs(eq_contrib[mod]["weighted_concat_variance_pct"] - 25.0) < 0.05
