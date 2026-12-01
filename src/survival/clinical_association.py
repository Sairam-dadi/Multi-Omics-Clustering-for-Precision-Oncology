"""Clinical Variable Association Testing module.

Performs rigorous statistical testing between discovered molecular clusters
and clinical covariates:
- Categorical variables (Pathologic Stage, Histology): Chi-square test,
  Cochran's assumption checks, and Cramér's V effect size.
- Continuous variables (Age at Diagnosis): Normality/homoscedasticity checks,
  One-way ANOVA (parametric), Kruskal-Wallis (non-parametric), and effect sizes.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from scipy import stats

def analyze_categorical_association(
    df_clinical: pd.DataFrame,
    cluster_labels: np.ndarray,
    patient_ids: List[str],
    column_name: str,
    variable_label: str = "Clinical Feature",
    exclude_values: Tuple[str, ...] = ("Stage Unknown", "Not Reported", "Unknown")
) -> Dict[str, Any]:
    """Test association between discovered clusters and a categorical clinical variable.
    
    Parameters
    ----------
    df_clinical : pd.DataFrame
        Clinical dataframe with column_name.
    cluster_labels : np.ndarray
        Cluster labels of shape (n_patients,).
    patient_ids : List[str]
        Patient identifiers.
    column_name : str
        Target column in df_clinical (e.g. 'stage_group', 'primary_diagnosis').
    variable_label : str
        Human-readable title.
    exclude_values : tuple
        Category labels treated as uninformative missingness to exclude from testing.
        
    Returns
    -------
    dict with:
        - contingency_table: pd.DataFrame cross-tabulation
        - chi2_statistic: float
        - p_value: float
        - degrees_of_freedom: int
        - cramers_v: float
        - assumption_passed: bool (expected freq >= 5 in >= 80% cells)
        - low_expected_cell_pct: float
        - sample_counts: dict
    """
    if "patient_id" in df_clinical.columns:
        df_aligned = df_clinical.set_index("patient_id").loc[patient_ids].copy()
    else:
        df_aligned = df_clinical.loc[patient_ids].copy()
        
    df_aligned["cluster"] = [f"Cluster_{c+1}" for c in cluster_labels]
    
    total_patients = len(df_aligned)
    raw_counts = df_aligned[column_name].value_counts().to_dict()
    
    # Filter valid informative categories
    valid_mask = (
        df_aligned[column_name].notna() &
        (~df_aligned[column_name].isin(exclude_values))
    )
    analysis_df = df_aligned[valid_mask].copy()
    n_analyzed = len(analysis_df)
    n_excluded = total_patients - n_analyzed
    
    ct = pd.crosstab(analysis_df["cluster"], analysis_df[column_name])
    
    # Chi-square contingency test
    chi2, p_val, dof, expected = stats.chi2_contingency(ct)
    
    # Check Cochran's rule: expected count < 5 in at most 20% of cells
    low_expected_count = int(np.sum(expected < 5.0))
    total_cells = int(expected.size)
    low_expected_pct = round(low_expected_count / total_cells * 100, 2)
    assumption_passed = bool(low_expected_pct <= 20.0)
    
    # Cramér's V effect size: sqrt(chi2 / (n * min(r-1, c-1)))
    r, c = ct.shape
    min_dim = min(r - 1, c - 1)
    cramers_v = float(np.sqrt(chi2 / (n_analyzed * min_dim))) if min_dim > 0 and n_analyzed > 0 else 0.0
    
    # Interpretation of Cramér's V
    if cramers_v < 0.10:
        effect_label = "Negligible association"
    elif cramers_v < 0.30:
        effect_label = "Moderate association"
    else:
        effect_label = "Strong association"
        
    # Row percentages (% within each cluster)
    row_pct = (ct.div(ct.sum(axis=1), axis=0) * 100).round(2)
    # Column totals (category totals)
    col_totals = {str(k): int(v) for k, v in ct.sum(axis=0).items()}
    # Row totals (analyzed counts per cluster)
    row_totals = {str(k): int(v) for k, v in ct.sum(axis=1).items()}
    # Total counts per cluster in full cohort
    cluster_totals_all = {str(k): int(v) for k, v in df_aligned["cluster"].value_counts().items()}
    
    # Excluded breakdown
    excluded_df = df_aligned[~valid_mask]
    excluded_by_cluster = {str(k): int(v) for k, v in excluded_df["cluster"].value_counts().items()}
    excluded_by_cat_raw = excluded_df[column_name].value_counts(dropna=False).to_dict()
    excluded_by_cat = {str(k) if pd.notna(k) else "Missing (NaN)": int(v) for k, v in excluded_by_cat_raw.items()}

    return {
        "variable_name": column_name,
        "variable_label": variable_label,
        "total_patients": total_patients,
        "analyzed_patients": n_analyzed,
        "excluded_patients_missing_or_unknown": n_excluded,
        "cluster_sample_sizes_total": cluster_totals_all,
        "cluster_sample_sizes_analyzed": row_totals,
        "category_totals": col_totals,
        "raw_category_distribution": {str(k): int(v) for k, v in raw_counts.items()},
        "contingency_table": ct.to_dict(),
        "percentages_within_cluster": row_pct.to_dict(),
        "excluded_breakdown_by_cluster": excluded_by_cluster,
        "excluded_breakdown_by_category": excluded_by_cat,
        "chi2_statistic": round(float(chi2), 4),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_val),
        "p_value_formatted": f"{p_val:.4e}" if p_val < 0.0001 else f"{p_val:.4f}",
        "is_significant": bool(p_val < 0.05),
        "cramers_v": round(cramers_v, 4),
        "effect_size_interpretation": effect_label,
        "cochran_assumption_passed": assumption_passed,
        "cells_with_expected_under_5_pct": low_expected_pct,
        "test_used": (
            "Pearson's Chi-Square Test of Independence"
            if assumption_passed
            else "Pearson's Chi-Square Test (Caution: >20% cells have expected count < 5; interpret with effect size)"
        )
    }


def analyze_continuous_association(
    df_clinical: pd.DataFrame,
    cluster_labels: np.ndarray,
    patient_ids: List[str],
    column_name: str = "age_at_diagnosis_years",
    variable_label: str = "Age at Diagnosis (Years)"
) -> Dict[str, Any]:
    """Test association between discovered clusters and a continuous clinical variable.
    
    Parameters
    ----------
    df_clinical : pd.DataFrame
        Clinical dataframe with column_name.
    cluster_labels : np.ndarray
        Cluster labels of shape (n_patients,).
    patient_ids : List[str]
        Patient identifiers.
    column_name : str
        Target continuous column.
    variable_label : str
        Human-readable title.
        
    Returns
    -------
    dict with ANOVA and Kruskal-Wallis results, assumption tests, and group stats.
    """
    if "patient_id" in df_clinical.columns:
        df_aligned = df_clinical.set_index("patient_id").loc[patient_ids].copy()
    else:
        df_aligned = df_clinical.loc[patient_ids].copy()
        
    df_aligned["cluster"] = cluster_labels
    
    valid_mask = df_aligned[column_name].notna()
    analysis_df = df_aligned[valid_mask].copy()
    
    total_pts = len(df_aligned)
    n_analyzed = len(analysis_df)
    n_missing = total_pts - n_analyzed
    
    unique_clusters = sorted(list(np.unique(analysis_df["cluster"])))
    group_data = [analysis_df[analysis_df["cluster"] == c][column_name].values for c in unique_clusters]
    
    # Per-group summary statistics
    group_stats: Dict[str, Any] = {}
    for c, data in zip(unique_clusters, group_data):
        group_stats[f"Cluster_{c+1}"] = {
            "n": len(data),
            "mean": round(float(np.mean(data)), 2),
            "std": round(float(np.std(data, ddof=1)), 2),
            "median": round(float(np.median(data)), 2),
            "iqr": round(float(np.percentile(data, 75) - np.percentile(data, 25)), 2),
            "min": round(float(np.min(data)), 2),
            "max": round(float(np.max(data)), 2)
        }
        
    # Assumption Checks:
    # 1. Normality across residuals / groups
    shapiro_p_values = [stats.shapiro(d).pvalue for d in group_data if len(d) >= 3]
    normality_passed = all(p >= 0.05 for p in shapiro_p_values)
    
    # 2. Homoscedasticity (Levene's test)
    levene_stat, levene_p = stats.levene(*group_data)
    homoscedasticity_passed = bool(levene_p >= 0.05)
    
    # 1. Parametric One-Way ANOVA
    f_stat, anova_p = stats.f_oneway(*group_data)
    # Effect size eta-squared: SS_between / SS_total
    all_vals = np.concatenate(group_data)
    grand_mean = np.mean(all_vals)
    ss_total = np.sum((all_vals - grand_mean) ** 2)
    ss_between = np.sum([len(d) * (np.mean(d) - grand_mean) ** 2 for d in group_data])
    eta_squared = float(ss_between / ss_total) if ss_total > 0 else 0.0
    
    # 2. Non-parametric Kruskal-Wallis H-test
    h_stat, kruskal_p = stats.kruskal(*group_data)
    # Effect size epsilon-squared: (H - k + 1) / (n - k) or H / (n - 1)
    k_groups = len(unique_clusters)
    epsilon_squared = float(h_stat / (n_analyzed - 1)) if n_analyzed > 1 else 0.0
    
    # Recommended test based on assumptions
    recommended_test = (
        "One-Way ANOVA"
        if normality_passed and homoscedasticity_passed
        else "Kruskal-Wallis H-Test (Non-parametric recommended due to violation of normality/homoscedasticity)"
    )
    final_p = anova_p if (normality_passed and homoscedasticity_passed) else kruskal_p
    
    return {
        "variable_name": column_name,
        "variable_label": variable_label,
        "total_patients": total_pts,
        "analyzed_patients": n_analyzed,
        "missing_patients": n_missing,
        "group_statistics": group_stats,
        "assumption_checks": {
            "normality_shapiro_passed": normality_passed,
            "shapiro_p_values": [round(float(p), 4) for p in shapiro_p_values],
            "homoscedasticity_levene_stat": round(float(levene_stat), 4),
            "homoscedasticity_levene_p": round(float(levene_p), 4),
            "homoscedasticity_passed": homoscedasticity_passed
        },
        "parametric_anova": {
            "f_statistic": round(float(f_stat), 4),
            "p_value": float(anova_p),
            "p_value_formatted": f"{anova_p:.4e}" if anova_p < 0.0001 else f"{anova_p:.4f}",
            "eta_squared": round(eta_squared, 4),
            "is_significant": bool(anova_p < 0.05)
        },
        "nonparametric_kruskal_wallis": {
            "h_statistic": round(float(h_stat), 4),
            "p_value": float(kruskal_p),
            "p_value_formatted": f"{kruskal_p:.4e}" if kruskal_p < 0.0001 else f"{kruskal_p:.4f}",
            "epsilon_squared": round(epsilon_squared, 4),
            "is_significant": bool(kruskal_p < 0.05)
        },
        "recommended_test": recommended_test,
        "recommended_p_value": float(final_p),
        "is_significant_recommended": bool(final_p < 0.05),
        "interpretation_note": (
            "A non-significant test result (p >= 0.05) indicates that this analysis did not detect "
            "statistically significant age differences between clusters across the cohort. "
            "However, this does not imply that confounding has been eliminated or ruled out, "
            "as confounding cannot be excluded solely based on a non-significant bivariate hypothesis test."
        )
    }
