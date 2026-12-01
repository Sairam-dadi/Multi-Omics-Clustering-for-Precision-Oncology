"""Kaplan-Meier Overall Survival Analysis module.

Computes Kaplan-Meier survival curves, 1/3/5-year survival probabilities with
95% confidence intervals, and sensitivity analysis for zero-day observations.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import median_survival_times

# Standard interval definitions (in days)
ONE_YEAR_DAYS = 365.25
THREE_YEAR_DAYS = 365.25 * 3
FIVE_YEAR_DAYS = 365.25 * 5


def compute_rmst_greenwood(
    kmf: KaplanMeierFitter,
    tau: float = FIVE_YEAR_DAYS
) -> Dict[str, Any]:
    """Compute Restricted Mean Survival Time (RMST) up to horizon tau with Greenwood SE and 95% CI."""
    tl = kmf.timeline
    sf = kmf.survival_function_.iloc[:, 0].values
    et = kmf.event_table

    mask = tl <= tau
    t_pts = list(tl[mask])
    s_pts = list(sf[mask])
    if len(t_pts) == 0 or t_pts[-1] < tau:
        t_pts.append(tau)
        s_pts.append(s_pts[-1] if s_pts else 1.0)
    t_arr = np.array(t_pts, dtype=np.float64)
    s_arr = np.array(s_pts, dtype=np.float64)

    dt = np.diff(t_arr)
    area_intervals = dt * s_arr[:-1]
    rmst_days = float(np.sum(area_intervals))

    var_sum = 0.0
    for idx in range(len(t_arr) - 1):
        tk = t_arr[idx]
        if tk in et.index:
            d_k = float(et.loc[tk, "observed"])
            y_k = float(et.loc[tk, "at_risk"])
            if d_k > 0 and y_k > d_k:
                tail_area = float(np.sum(area_intervals[idx:]))
                var_sum += (tail_area ** 2) * (d_k / (y_k * (y_k - d_k)))

    se_days = float(np.sqrt(max(0.0, var_sum)))
    ci_lower_days = max(0.0, rmst_days - 1.96 * se_days)
    ci_upper_days = min(tau, rmst_days + 1.96 * se_days)
    max_obs = float(np.max(tl)) if len(tl) > 0 else 0.0

    return {
        "horizon_days": float(tau),
        "horizon_years": round(float(tau / 365.25), 2),
        "rmst_days": round(rmst_days, 2),
        "rmst_years": round(rmst_days / 365.25, 4),
        "se_days": round(se_days, 2),
        "se_years": round(se_days / 365.25, 4),
        "ci_95_lower_days": round(ci_lower_days, 2),
        "ci_95_upper_days": round(ci_upper_days, 2),
        "ci_95_lower_years": round(ci_lower_days / 365.25, 4),
        "ci_95_upper_years": round(ci_upper_days / 365.25, 4),
        "evaluable_to_horizon": bool(max_obs >= tau),
    }


def _extract_km_group_summary(
    c_durations: np.ndarray,
    c_events: np.ndarray,
    label: str,
    alpha: float = 0.05,
    rmst_horizon_days: float = FIVE_YEAR_DAYS,
    min_risk_display: int = 10
) -> Dict[str, Any]:
    """Fit KM curve for one group and extract median, milestones, RMST, risk counts, and truncation."""
    n_c = int(len(c_durations))
    n_events = int(np.sum(c_events))
    n_censored = n_c - n_events

    kmf = KaplanMeierFitter(alpha=alpha)
    kmf.fit(durations=c_durations, event_observed=c_events, label=label)
    et = kmf.event_table

    # Median survival directly from fitted KM curve
    raw_med = kmf.median_survival_time_
    curve_crosses_50 = bool(raw_med is not None and not np.isinf(raw_med) and not np.isnan(raw_med))

    if curve_crosses_50:
        med_surv = float(raw_med)
        valid_rows = et[et.index <= raw_med]
        at_risk_at_crossing = int(valid_rows.iloc[-1]["at_risk"]) if len(valid_rows) > 0 else 0

        try:
            med_ci_df = median_survival_times(kmf.confidence_interval_)
            ci_l_val = med_ci_df.iloc[0, 0]
            ci_u_val = med_ci_df.iloc[0, 1]
            med_ci_lower = float(ci_l_val) if (ci_l_val is not None and not np.isinf(ci_l_val) and not np.isnan(ci_l_val)) else None
            med_ci_upper = float(ci_u_val) if (ci_u_val is not None and not np.isinf(ci_u_val) and not np.isnan(ci_u_val)) else None
        except Exception:
            med_ci_lower, med_ci_upper = None, None

        is_unstable = bool(at_risk_at_crossing <= 5 or (at_risk_at_crossing / max(1, n_c) < 0.05))
        ci_str = f" [95% CI: {f'{med_ci_lower:.1f}' if med_ci_lower is not None else 'NE'} - {f'{med_ci_upper:.1f}' if med_ci_upper is not None else 'NE'} days]"
        if is_unstable:
            med_surv_str = f"{med_surv:.1f} days ({med_surv/365.25:.2f} years){ci_str} (UNRELIABLE: sparse tail, only {at_risk_at_crossing} patient(s) at risk at crossing)"
            primary_display = f"Unreliable (tail crossing at {med_surv/365.25:.2f} yrs, n_risk={at_risk_at_crossing})"
        else:
            med_surv_str = f"{med_surv:.1f} days ({med_surv/365.25:.2f} years){ci_str}"
            primary_display = f"{med_surv:.1f} days ({med_surv/365.25:.2f} yrs)"
    else:
        med_surv = None
        at_risk_at_crossing = None
        med_ci_lower = None
        med_ci_upper = None
        is_unstable = False
        med_surv_str = "Not Reached (survival curve does not reach 0.50 during observed follow-up)"
        primary_display = "Not Reached"

    # Landmark probabilities (1, 3, 5 years) and at-risk counts at relevant time points
    milestones = [
        ("1_year", ONE_YEAR_DAYS),
        ("3_year", THREE_YEAR_DAYS),
        ("5_year", FIVE_YEAR_DAYS)
    ]
    milestone_stats: Dict[str, Any] = {}
    max_dur = float(np.max(c_durations)) if len(c_durations) > 0 else 0.0
    ci_df = kmf.confidence_interval_survival_function_

    for m_name, m_days in milestones:
        ge_rows = et[et.index >= m_days]
        n_at_risk_m = int(ge_rows.iloc[0]["at_risk"]) if len(ge_rows) > 0 else 0
        if m_days <= max_dur:
            prob = float(kmf.predict(m_days))
            valid_times = ci_df.index[ci_df.index <= m_days]
            if len(valid_times) > 0:
                t_eval = valid_times[-1]
                ci_lower = float(ci_df.loc[t_eval].iloc[0])
                ci_upper = float(ci_df.loc[t_eval].iloc[1])
            else:
                ci_lower, ci_upper = prob, prob

            milestone_stats[m_name] = {
                "days": m_days,
                "survival_probability": round(prob, 4),
                "ci_95_lower": round(ci_lower, 4),
                "ci_95_upper": round(ci_upper, 4),
                "n_at_risk": n_at_risk_m,
                "evaluable": True
            }
        else:
            milestone_stats[m_name] = {
                "days": m_days,
                "survival_probability": None,
                "ci_95_lower": None,
                "ci_95_upper": None,
                "n_at_risk": n_at_risk_m,
                "evaluable": False,
                "note": f"Follow-up horizon ({max_dur:.1f} days) is shorter than milestone"
            }

    # Risk table counts at standard intervals (years: 0, 1, 2, 3, 4, 5, 7.5, 10)
    risk_years = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]
    risk_table_counts: Dict[str, int] = {}
    for ry in risk_years:
        td = ry * 365.25
        ge_rows = et[et.index >= td]
        risk_table_counts[f"{ry:g}_yr"] = int(ge_rows.iloc[0]["at_risk"]) if len(ge_rows) > 0 else 0

    # 5-Year RMST (Greenwood variance)
    rmst_5yr = compute_rmst_greenwood(kmf, tau=rmst_horizon_days)

    # Curve points & risk set tracking for truncation at n_at_risk >= 10
    timeline_pts = [float(t) for t in kmf.timeline]
    surv_pts = [float(s) for s in kmf.survival_function_[label]]
    ci_lower_pts = [float(x) for x in kmf.confidence_interval_.iloc[:, 0]]
    ci_upper_pts = [float(x) for x in kmf.confidence_interval_.iloc[:, 1]]
    at_risk_pts = [int(et.loc[t, "at_risk"]) for t in kmf.timeline]

    # Truncation point where risk set stays >= min_risk_display
    valid_risk_indices = [i for i, r in enumerate(at_risk_pts) if r >= min_risk_display]
    if valid_risk_indices:
        last_valid_idx = valid_risk_indices[-1]
        trunc_days = float(timeline_pts[last_valid_idx])
    else:
        last_valid_idx = -1
        trunc_days = 0.0

    return {
        "n_patients": n_c,
        "n_events": n_events,
        "n_censored": n_censored,
        "event_rate_pct": round(n_events / n_c * 100, 2) if n_c > 0 else 0.0,
        "median_survival_days": med_surv,
        "median_survival_years": round(med_surv / 365.25, 2) if med_surv is not None else None,
        "median_survival_ci_95_lower": med_ci_lower,
        "median_survival_ci_95_upper": med_ci_upper,
        "at_risk_at_median_crossing": at_risk_at_crossing,
        "is_median_unstable": is_unstable,
        "median_survival_primary_display": primary_display,
        "median_survival_formatted": med_surv_str,
        "rmst_5year": rmst_5yr,
        "milestone_survival": milestone_stats,
        "at_risk_table": risk_table_counts,
        "truncation_at_risk_lt_10": {
            "min_at_risk_threshold": min_risk_display,
            "last_evaluable_days": round(trunc_days, 1),
            "last_evaluable_years": round(trunc_days / 365.25, 2),
        },
        "curve_data": {
            "timeline_days": timeline_pts,
            "survival_probability": surv_pts,
            "ci_lower": ci_lower_pts,
            "ci_upper": ci_upper_pts,
            "at_risk": at_risk_pts,
        },
    }

def fit_km_by_cluster(
    df_clinical: pd.DataFrame,
    cluster_labels: np.ndarray,
    patient_ids: List[str],
    offset_zero_days: bool = False,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """Fit Kaplan-Meier survival estimators for each discovered cluster.
    
    Parameters
    ----------
    df_clinical : pd.DataFrame
        Clinical dataframe containing 'os_days', 'os_event', and 'survival_quality_flag'.
        Index or column must match patient_ids.
    cluster_labels : np.ndarray
        Cluster assignments corresponding to patient_ids.
    patient_ids : List[str]
        Ordered list of patient identifiers.
    offset_zero_days : bool
        If True, applies a +0.1 day offset to zero-day records for sensitivity analysis.
        If False, preserves 0.0 days exactly as recorded.
    alpha : float
        Significance level for confidence intervals (0.05 corresponds to 95% CI).
        
    Returns
    -------
    dict containing:
        - cluster_curves: detailed KM timeline and survival function per cluster
        - cluster_metrics: 1-yr, 3-yr, 5-yr survival probabilities with 95% CIs
        - exclusion_summary: documented patient exclusion details
        - sensitivity_note: flag and description of whether +0.1 offset was used
    """
    # Align clinical data to patient order
    if "patient_id" in df_clinical.columns:
        df_aligned = df_clinical.set_index("patient_id").loc[patient_ids].copy()
    else:
        df_aligned = df_clinical.loc[patient_ids].copy()
        
    df_aligned["cluster"] = cluster_labels
    
    # 1. Document exclusions: exclude missing duration
    missing_mask = df_aligned["os_days"].isna()
    excluded_patients = df_aligned[missing_mask].index.tolist()
    
    analysis_df = df_aligned[~missing_mask].copy()
    n_analyzed = len(analysis_df)
    
    # 2. Handle zero days
    zero_mask = analysis_df["os_days"] == 0.0
    zero_patients_count = int(np.sum(zero_mask))
    
    durations = analysis_df["os_days"].values.astype(np.float64)
    if offset_zero_days:
        durations[zero_mask] += 0.1
        sensitivity_label = "Sensitivity Analysis (+0.1 day offset applied to zero-day records)"
    else:
        sensitivity_label = "Primary Analysis (0.0 days preserved exactly without alteration)"
        
    events = analysis_df["os_event"].values.astype(int)
    clusters = analysis_df["cluster"].values
    
    unique_clusters = np.unique(clusters)
    cluster_results: Dict[str, Any] = {}

    for c in unique_clusters:
        c_mask = clusters == c
        group_summary = _extract_km_group_summary(
            c_durations=durations[c_mask],
            c_events=events[c_mask],
            label=f"Cluster {c+1}",
            alpha=alpha,
        )
        cluster_results[f"Cluster_{c+1}"] = {
            "cluster_index": int(c),
            "cluster_label": f"Cluster {c+1}",
            **group_summary,
        }

    overall_summary = _extract_km_group_summary(
        c_durations=durations,
        c_events=events,
        label="Overall Cohort",
        alpha=alpha,
    )

    return {
        "analysis_type": sensitivity_label,
        "n_total_cohort": len(df_aligned),
        "n_included_analysis": n_analyzed,
        "n_excluded_missing": len(excluded_patients),
        "excluded_patients": excluded_patients,
        "zero_days_patients_count": zero_patients_count,
        "overall_cohort": overall_summary,
        "cluster_results": cluster_results
    }
