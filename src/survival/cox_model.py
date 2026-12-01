"""Exploratory Multivariable Cox Proportional Hazards Regression Module.

Evaluates adjusted hazard ratios for discovered molecular subgroups alongside
clinical covariates (age at diagnosis, AJCC pathologic stage) using complete cases,
full exclusion accounting, and proportional hazards diagnostics.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


def _fit_single_cox_model(
    df_sub: pd.DataFrame,
    stage_mode: str = "stages_I_III",
    offset_zero_days: bool = False,
    penalizer: float = 0.0,
) -> Dict[str, Any]:
    """Fit multivariable Cox model and run PH diagnostics on a prepared complete-case subset."""
    durations = df_sub["os_days"].values.astype(np.float64)
    if offset_zero_days:
        durations[durations == 0.0] += 0.1

    data_cols: Dict[str, Any] = {
        "duration": durations,
        "event": df_sub["os_event"].astype(int).values,
        "Cluster_2": (df_sub["cluster"] == 1).astype(int).values,
        "Cluster_3": (df_sub["cluster"] == 2).astype(int).values,
        "Cluster_4": (df_sub["cluster"] == 3).astype(int).values,
        "age_at_diagnosis_years": df_sub["age_at_diagnosis_years"].astype(float).values,
        "Stage_II": (df_sub["stage_group"] == "Stage II").astype(int).values,
    }
    if stage_mode == "stages_I_III":
        data_cols["Stage_III"] = (df_sub["stage_group"] == "Stage III").astype(int).values
    elif stage_mode == "stages_III_IV_combined":
        data_cols["Stage_III_IV"] = df_sub["stage_group"].isin(["Stage III", "Stage IV"]).astype(int).values
    elif stage_mode == "other_unknown_merged":
        data_cols["Stage_III"] = (df_sub["stage_group"] == "Stage III").astype(int).values
        other_unk_mask = df_sub["stage_group"].isin(["Stage IV", "Stage 0/X", "Stage Unknown"])
        if 0 < int(other_unk_mask.sum()) < len(df_sub):
            data_cols["Stage_Other_Unknown"] = other_unk_mask.astype(int).values
    else:
        raise ValueError(f"Unsupported stage_mode: {stage_mode}")

    df_model = pd.DataFrame(data_cols, index=df_sub.index)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df_model, duration_col="duration", event_col="event")

    ph_res = proportional_hazard_test(cph, df_model, time_transform="rank")
    ph_df = ph_res.summary

    covariate_results: Dict[str, Any] = {}
    violated_covariates: List[str] = []
    for cov in cph.summary.index:
        row = cph.summary.loc[cov]
        ph_stat = float(ph_df.loc[cov, "test_statistic"]) if cov in ph_df.index else None
        ph_p = float(ph_df.loc[cov, "p"]) if cov in ph_df.index else None
        violated = bool(ph_p is not None and ph_p < 0.05)
        if violated:
            violated_covariates.append(str(cov))

        covariate_results[str(cov)] = {
            "coef": round(float(row["coef"]), 4),
            "hazard_ratio": round(float(row["exp(coef)"]), 4),
            "se_coef": round(float(row["se(coef)"]), 4),
            "hr_ci_95_lower": round(float(row["exp(coef) lower 95%"]), 4),
            "hr_ci_95_upper": round(float(row["exp(coef) upper 95%"]), 4),
            "z": round(float(row["z"]), 4),
            "p_value": float(row["p"]),
            "p_value_formatted": f"{row['p']:.4e}" if row["p"] < 0.0001 else f"{row['p']:.4f}",
            "is_significant": bool(row["p"] < 0.05),
            "ph_test_statistic": round(ph_stat, 4) if ph_stat is not None else None,
            "ph_test_p_value": round(ph_p, 4) if ph_p is not None else None,
            "ph_assumption_violated": violated,
        }

    n_events = int(df_model["event"].sum())
    n_coeffs = int(len(cph.params_))
    epv = round(n_events / n_coeffs, 2) if n_coeffs > 0 else 0.0

    llr = cph.log_likelihood_ratio_test()
    return {
        "n_patients": int(len(df_model)),
        "n_events": n_events,
        "n_censored": int((df_model["event"] == 0).sum()),
        "event_rate_pct": round(float(df_model["event"].mean() * 100), 2),
        "n_fitted_coefficients": n_coeffs,
        "events_per_variable_epv": epv,
        "epv_and_power_note": (
            f"Exploratory model with {n_events} events across {n_coeffs} fitted coefficients (EPV = {epv}); "
            "statistical power is limited and coefficient estimates carry potential overfitting risk. "
            "EPV is reported as descriptive context rather than a rigid pass/fail cutoff."
        ),
        "penalizer": float(penalizer),
        "reference_categories": {
            "molecular_subgroup": "Cluster 1 (algorithmic label 0)",
            "ajcc_stage": "Stage I",
        },
        "concordance_index": round(float(cph.concordance_index_), 4),
        "log_likelihood_partial": round(float(cph.log_likelihood_), 4),
        "log_likelihood_ratio_stat": round(float(llr.test_statistic), 4),
        "log_likelihood_ratio_df": int(llr.degrees_freedom),
        "log_likelihood_ratio_p": float(llr.p_value),
        "covariates": covariate_results,
        "ph_global_summary": {
            "time_transform": "rank",
            "covariates_with_ph_p_lt_0_05": violated_covariates,
            "all_covariates_satisfy_ph": len(violated_covariates) == 0,
            "ph_caution_note": (
                f"Proportional hazards assumption is violated for {', '.join(violated_covariates)} "
                "(rank time-transform p < 0.05); corresponding hazard ratios reflect time-averaged effects "
                "and require cautious interpretation."
                if violated_covariates
                else "All covariates satisfy the proportional hazards check (p >= 0.05)."
            ),
        },
    }


def run_multivariable_cox(
    df_clinical: pd.DataFrame,
    cluster_labels: np.ndarray,
    patient_ids: List[str],
) -> Dict[str, Any]:
    """Run exploratory multivariable Cox proportional hazards regression.

    Evaluates molecular subgroup membership (Cluster 1 reference), age at diagnosis,
    and harmonized AJCC stage (Stage I reference) with mutually exclusive exclusion accounting
    and unknown-stage sensitivity modeling.
    """
    if "patient_id" in df_clinical.columns:
        df_aligned = df_clinical.set_index("patient_id").loc[patient_ids].copy()
    else:
        df_aligned = df_clinical.loc[patient_ids].copy()

    df_aligned["cluster"] = np.asarray(cluster_labels, dtype=int)
    n_total = len(df_aligned)
    d_total = int(df_aligned["os_event"].fillna(0).sum())

    # Sequential mutually exclusive exclusion flow (reconciling N=612 -> 532 and 79 -> 50 deaths)
    m_os = df_aligned["os_days"].isna()
    rem1 = df_aligned[~m_os]

    m_age = rem1["age_at_diagnosis_years"].isna()
    rem2 = rem1[~m_age]  # Sensitivity complete cases retaining all stages (N=582, 76 deaths)

    m_unk = rem2["stage_group"].isin(["Stage Unknown", "Not Reported", "Unknown"]) | rem2["stage_group"].isna()
    rem3 = rem2[~m_unk]

    m_0x = rem3["stage_group"] == "Stage 0/X"
    rem4 = rem3[~m_0x]

    m_iv = rem4["stage_group"] == "Stage IV"
    rem5 = rem4[~m_iv]  # Primary Stages I-III complete cases (N=532, 50 deaths)

    sequential_flow = [
        {"step": "Initial matched 4-omics cohort", "patients_excluded": 0, "deaths_lost": 0, "patients_remaining": int(n_total), "deaths_remaining": int(d_total)},
        {"step": "1. Exclude missing OS duration", "patients_excluded": int(m_os.sum()), "deaths_lost": int(df_aligned.loc[m_os, "os_event"].fillna(0).sum()), "patients_remaining": int(len(rem1)), "deaths_remaining": int(rem1["os_event"].sum())},
        {"step": "2. Exclude missing age (among valid OS)", "patients_excluded": int(m_age.sum()), "deaths_lost": int(rem1.loc[m_age, "os_event"].sum()), "patients_remaining": int(len(rem2)), "deaths_remaining": int(rem2["os_event"].sum())},
        {"step": "3. Exclude Stage Unknown (among valid OS & age)", "patients_excluded": int(m_unk.sum()), "deaths_lost": int(rem2.loc[m_unk, "os_event"].sum()), "patients_remaining": int(len(rem3)), "deaths_remaining": int(rem3["os_event"].sum())},
        {"step": "4. Exclude Stage 0/X (0 events; sparse separation)", "patients_excluded": int(m_0x.sum()), "deaths_lost": int(rem3.loc[m_0x, "os_event"].sum()), "patients_remaining": int(len(rem4)), "deaths_remaining": int(rem4["os_event"].sum())},
        {"step": "5. Exclude Stage IV (sparse category causing separation)", "patients_excluded": int(m_iv.sum()), "deaths_lost": int(rem4.loc[m_iv, "os_event"].sum()), "patients_remaining": int(len(rem5)), "deaths_remaining": int(rem5["os_event"].sum())},
    ]

    primary_model = _fit_single_cox_model(rem5.copy(), stage_mode="stages_I_III", offset_zero_days=False)
    sensitivity_stage_iv = _fit_single_cox_model(rem4.copy(), stage_mode="stages_III_IV_combined", offset_zero_days=False)
    sensitivity_other_unknown = _fit_single_cox_model(rem2.copy(), stage_mode="other_unknown_merged", offset_zero_days=False)
    sensitivity_zero_offset = _fit_single_cox_model(rem5.copy(), stage_mode="stages_I_III", offset_zero_days=True)

    return {
        "analysis_status": "Exploratory multivariable survival analysis (low event count limits statistical power; avoid overinterpretation)",
        "total_cohort_patients": int(n_total),
        "total_cohort_deaths": int(d_total),
        "sequential_exclusion_flow": sequential_flow,
        "exclusion_accounting": {
            "primary_model_total_excluded": int(n_total - len(rem5)),
            "primary_model_deaths_lost": int(d_total - rem5["os_event"].sum()),
            "primary_model_complete_cases": int(len(rem5)),
            "primary_model_events": int(rem5["os_event"].sum()),
            "unknown_stage_model_total_excluded": int(n_total - len(rem2)),
            "unknown_stage_model_deaths_lost": int(d_total - rem2["os_event"].sum()),
            "unknown_stage_model_complete_cases": int(len(rem2)),
            "unknown_stage_model_events": int(rem2["os_event"].sum()),
            "sensitivity_stage3_4_combined_complete_cases": int(len(rem4)),
            "stage_0x_and_iv_design_note": (
                "Retaining Stage 0/X (n=2, 0 deaths) and Stage IV (n=6, 5 deaths) as separate indicator categories "
                "causes complete separation / Newton-Raphson non-convergence even under a small penalizer=0.01. "
                "Therefore, the sensitivity model retains all N=582 complete-case patients by merging Stage IV, "
                "Stage 0/X, and Stage Unknown into a combined Stage_Other_Unknown category (converging unpenalized). "
                "Retaining Unknown/Other patients recovers 26 deaths lost in Stage Unknown/IV exclusions but does "
                "NOT eliminate selection or misclassification bias because missing pathologic stage reflects mixed etiologies."
            ),
        },
        "primary_model_stages_I_to_III": primary_model,
        "sensitivity_model_other_unknown_merged": sensitivity_other_unknown,
        "sensitivity_model_stages_III_IV_combined": sensitivity_stage_iv,
        "sensitivity_zero_days_plus_0_1": sensitivity_zero_offset,
    }
