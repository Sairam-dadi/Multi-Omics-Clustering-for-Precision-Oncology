"""Log-rank hypothesis testing module for cluster survival comparison.

Computes:
1. Overall multivariate log-rank test across all clusters.
2. Pairwise log-rank tests between each cluster pair.
3. Benjamini-Hochberg False Discovery Rate (FDR) multiplicity correction.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from lifelines.statistics import multivariate_logrank_test, logrank_test

def benjamini_hochberg_fdr(p_values: List[float]) -> List[float]:
    """Compute Benjamini-Hochberg False Discovery Rate (FDR) adjusted p-values.
    
    Standard step-up multiplicity adjustment:
    adj_p_(i) = min(1.0, min_{j >= i} (p_(j) * n / j))
    """
    n = len(p_values)
    if n == 0:
        return []
    p_arr = np.asarray(p_values, dtype=float)
    sorted_idx = np.argsort(p_arr)
    sorted_p = p_arr[sorted_idx]
    
    adj_p = np.empty(n, dtype=float)
    cum_min = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = (sorted_p[i] * n) / rank
        cum_min = min(cum_min, val)
        adj_p[i] = min(cum_min, 1.0)
        
    out = np.empty(n, dtype=float)
    out[sorted_idx] = adj_p
    return [float(x) for x in out]


def perform_logrank_tests(
    df_clinical: pd.DataFrame,
    cluster_labels: np.ndarray,
    patient_ids: List[str],
    offset_zero_days: bool = False,
    significance_threshold: float = 0.05
) -> Dict[str, Any]:
    """Execute overall multivariate and FDR-adjusted pairwise log-rank tests.
    
    Parameters
    ----------
    df_clinical : pd.DataFrame
        Clinical dataframe containing 'os_days' and 'os_event'.
    cluster_labels : np.ndarray
        Cluster labels of shape (n_patients,).
    patient_ids : List[str]
        Patient identifiers.
    offset_zero_days : bool
        If True, applies +0.1 day offset for zero-day records in sensitivity analysis.
    significance_threshold : float
        Nominal significance level (default 0.05).
        
    Returns
    -------
    dict with:
        - overall_test: test_statistic, p_value, degrees_of_freedom, is_significant
        - pairwise_tests: list of dicts for each pair with raw p, FDR adj_p, is_significant
    """
    if "patient_id" in df_clinical.columns:
        df_aligned = df_clinical.set_index("patient_id").loc[patient_ids].copy()
    else:
        df_aligned = df_clinical.loc[patient_ids].copy()
        
    df_aligned["cluster"] = cluster_labels
    
    # Exclude missing duration
    analysis_df = df_aligned[df_aligned["os_days"].notna()].copy()
    durations = analysis_df["os_days"].values.astype(np.float64)
    if offset_zero_days:
        durations[durations == 0.0] += 0.1
    events = analysis_df["os_event"].values.astype(int)
    clusters = analysis_df["cluster"].values
    
    unique_clusters = sorted(list(np.unique(clusters)))
    k = len(unique_clusters)
    
    # 1. Overall Multivariate Log-Rank Test
    mv_res = multivariate_logrank_test(
        event_durations=durations,
        groups=clusters,
        event_observed=events
    )
    
    overall_stat = float(mv_res.test_statistic)
    overall_p = float(mv_res.p_value)
    overall_dof = int(mv_res.degrees_of_freedom) if hasattr(mv_res, "degrees_of_freedom") else (k - 1)
    
    overall_summary = {
        "test_name": "Multivariate Log-Rank Test",
        "test_statistic_chi2": round(overall_stat, 4),
        "degrees_of_freedom": overall_dof,
        "p_value": overall_p,
        "p_value_formatted": f"{overall_p:.4e}" if overall_p < 0.0001 else f"{overall_p:.4f}",
        "is_significant": bool(overall_p < significance_threshold),
        "significance_threshold": significance_threshold,
        "null_hypothesis": "All clusters have identical survival distribution functions across time",
        "conclusion": (
            "Statistically significant difference in survival among clusters (p < 0.05)"
            if overall_p < significance_threshold
            else "No statistically significant survival difference observed among clusters (p >= 0.05)"
        )
    }
    
    # 2. Pairwise Log-Rank Tests with Benjamini-Hochberg FDR
    pairwise_records: List[Dict[str, Any]] = []
    pair_p_values: List[float] = []
    
    for i in range(k):
        c1 = unique_clusters[i]
        mask1 = clusters == c1
        d1 = durations[mask1]
        e1 = events[mask1]
        
        for j in range(i + 1, k):
            c2 = unique_clusters[j]
            mask2 = clusters == c2
            d2 = durations[mask2]
            e2 = events[mask2]
            
            pair_res = logrank_test(
                durations_A=d1,
                durations_B=d2,
                event_observed_A=e1,
                event_observed_B=e2
            )
            
            p_val = float(pair_res.p_value)
            t_stat = float(pair_res.test_statistic)
            
            pairwise_records.append({
                "cluster_A": f"Cluster {c1+1}",
                "cluster_B": f"Cluster {c2+1}",
                "n_A": int(np.sum(mask1)),
                "events_A": int(np.sum(e1)),
                "n_B": int(np.sum(mask2)),
                "events_B": int(np.sum(e2)),
                "test_statistic_chi2": round(t_stat, 4),
                "raw_p_value": p_val
            })
            pair_p_values.append(p_val)
            
    # Apply Benjamini-Hochberg correction
    adj_p_values = benjamini_hochberg_fdr(pair_p_values)
    
    for idx, rec in enumerate(pairwise_records):
        adj_p = adj_p_values[idx]
        rec["fdr_adjusted_p_value"] = round(adj_p, 4)
        rec["is_significant_fdr"] = bool(adj_p < significance_threshold)
        rec["is_significant_unadjusted"] = bool(rec["raw_p_value"] < significance_threshold)
        rec["raw_p_value"] = round(rec["raw_p_value"], 4)
        
    return {
        "overall_multivariate_test": overall_summary,
        "pairwise_tests": pairwise_records,
        "fdr_method": "Benjamini-Hochberg (BH step-up procedure)",
        "nominal_alpha": significance_threshold
    }
