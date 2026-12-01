"""Unit tests for Phase 3 clinical characterization and survival analysis."""

import pytest
import numpy as np
import pandas as pd

from src.survival.km_analysis import fit_km_by_cluster
from src.survival.logrank_tests import benjamini_hochberg_fdr, perform_logrank_tests
from src.survival.clinical_association import (
    analyze_categorical_association,
    analyze_continuous_association
)

def test_km_fitting_and_zero_days():
    np.random.seed(42)
    n = 60
    patient_ids = [f"PT_{i:03d}" for i in range(n)]
    
    # 2 clusters, with cluster 0 having longer survival
    clusters = np.array([0] * 30 + [1] * 30)
    durations = np.random.exponential(scale=1000, size=n)
    # Inject 3 zero-day records and 1 missing record
    durations[0] = 0.0
    durations[1] = 0.0
    durations[2] = 0.0
    durations[3] = np.nan
    events = np.random.binomial(1, 0.3, size=n)
    
    df_clin = pd.DataFrame({
        "patient_id": patient_ids,
        "os_days": durations,
        "os_event": events,
        "survival_quality_flag": ["Valid"] * n
    }).set_index("patient_id")
    
    # Primary analysis
    res_primary = fit_km_by_cluster(df_clin, clusters, patient_ids, offset_zero_days=False)
    assert res_primary["n_total_cohort"] == 60
    assert res_primary["n_included_analysis"] == 59
    assert res_primary["n_excluded_missing"] == 1
    assert res_primary["zero_days_patients_count"] == 3
    assert "Cluster_1" in res_primary["cluster_results"]
    assert "Cluster_2" in res_primary["cluster_results"]
    
    # Milestone checks
    m1 = res_primary["cluster_results"]["Cluster_1"]["milestone_survival"]["1_year"]
    assert 0.0 <= m1["survival_probability"] <= 1.0

    # Sensitivity analysis
    res_sens = fit_km_by_cluster(df_clin, clusters, patient_ids, offset_zero_days=True)
    assert res_sens["n_included_analysis"] == 59


def test_benjamini_hochberg_fdr():
    p_vals = [0.001, 0.01, 0.04, 0.20, 0.50]
    adj_p = benjamini_hochberg_fdr(p_vals)
    
    assert len(adj_p) == len(p_vals)
    # Monotonicity with original order ranks
    for p, ap in zip(p_vals, adj_p):
        assert ap >= p
        assert ap <= 1.0
    # First p-value should remain significant
    assert adj_p[0] < 0.05


def test_logrank_testing():
    np.random.seed(42)
    n = 80
    patient_ids = [f"PT_{i:03d}" for i in range(n)]
    clusters = np.array([0] * 40 + [1] * 40)
    
    # Significant difference
    durations = np.concatenate([
        np.random.exponential(scale=2000, size=40),
        np.random.exponential(scale=500, size=40)
    ])
    events = np.ones(n, dtype=int)
    
    df_clin = pd.DataFrame({
        "patient_id": patient_ids,
        "os_days": durations,
        "os_event": events
    }).set_index("patient_id")
    
    res = perform_logrank_tests(df_clin, clusters, patient_ids)
    assert "overall_multivariate_test" in res
    assert "pairwise_tests" in res
    assert res["overall_multivariate_test"]["p_value"] < 0.05
    assert len(res["pairwise_tests"]) == 1


def test_categorical_association():
    np.random.seed(42)
    n = 60
    patient_ids = [f"PT_{i:03d}" for i in range(n)]
    clusters = np.array([0] * 30 + [1] * 30)
    stages = (["Stage I"] * 25 + ["Stage II"] * 5) + (["Stage I"] * 5 + ["Stage II"] * 25)
    
    df_clin = pd.DataFrame({
        "patient_id": patient_ids,
        "stage_group": stages
    }).set_index("patient_id")
    
    res = analyze_categorical_association(
        df_clinical=df_clin,
        cluster_labels=clusters,
        patient_ids=patient_ids,
        column_name="stage_group"
    )
    assert res["chi2_statistic"] > 0
    assert 0.0 <= res["cramers_v"] <= 1.0
    assert res["is_significant"] is True


def test_continuous_association():
    np.random.seed(42)
    n = 60
    patient_ids = [f"PT_{i:03d}" for i in range(n)]
    clusters = np.array([0] * 30 + [1] * 30)
    ages = np.concatenate([np.random.normal(45, 5, 30), np.random.normal(65, 5, 30)])
    
    df_clin = pd.DataFrame({
        "patient_id": patient_ids,
        "age_at_diagnosis_years": ages
    }).set_index("patient_id")
    
    res = analyze_continuous_association(
        df_clinical=df_clin,
        cluster_labels=clusters,
        patient_ids=patient_ids,
        column_name="age_at_diagnosis_years"
    )
    assert res["parametric_anova"]["p_value"] < 0.001
    assert res["nonparametric_kruskal_wallis"]["p_value"] < 0.001
    assert "group_statistics" in res
    assert "Cluster_1" in res["group_statistics"]
    assert "Cluster_2" in res["group_statistics"]
