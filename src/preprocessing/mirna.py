"""miRNA expression preprocessing module.

Handles:
1. High-missingness filtering (dropping unreliably measured miRNAs).
2. Domain-informed imputation for non-detected microRNAs (imputing zeros).
3. Variance-based feature selection across the analysis cohort.
4. Feature standardization (z-score scaling per miRNA).
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_mirna(
    data_matrix: np.ndarray,
    mirna_names: List[str],
    top_n_mirnas: int = 500,
    max_missing_fraction: float = 0.80,
    impute_value: float = 0.0
) -> Tuple[np.ndarray, List[str], StandardScaler, Dict[str, Any]]:
    """Preprocess miRNA log2(RPM + 1) expression data.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_patients, n_mirnas), dtype float32, may contain NaNs.
    mirna_names : List[str]
        MIMAT identifiers matching columns.
    top_n_mirnas : int
        Number of top variable miRNAs to retain.
    max_missing_fraction : float
        Maximum allowed proportion of missing values before a feature is dropped.
    impute_value : float
        Value to impute for missing entries (0.0 represents unexpressed).
        
    Returns
    -------
    X_scaled : np.ndarray
        Standardized matrix of shape (n_patients, top_n_mirnas).
    selected_mirnas : List[str]
        List of selected miRNA identifiers.
    scaler : StandardScaler
        Fitted scaler object.
    stats : dict
        Preprocessing audit statistics.
    """
    n_patients, n_mirnas = data_matrix.shape
    if n_mirnas != len(mirna_names):
        raise ValueError(f"Matrix cols ({n_mirnas}) != mirna_names length ({len(mirna_names)})")

    # 1. Missingness assessment & filtering
    nan_mask = np.isnan(data_matrix)
    missing_fraction = np.mean(nan_mask, axis=0)
    retained_mask = missing_fraction <= max_missing_fraction
    
    filtered_matrix = data_matrix[:, retained_mask].copy()
    filtered_mirnas = [m for m, r in zip(mirna_names, retained_mask) if r]
    
    # 2. Imputation of remaining missing entries
    filtered_matrix[np.isnan(filtered_matrix)] = impute_value
    
    # 3. Variance calculation & feature selection
    mirna_variances = np.var(filtered_matrix, axis=0)
    
    actual_top_n = min(top_n_mirnas, len(filtered_mirnas))
    top_indices = np.argsort(mirna_variances)[-actual_top_n:][::-1]
    
    X_selected = filtered_matrix[:, top_indices]
    selected_mirnas = [filtered_mirnas[i] for i in top_indices]
    selected_variances = mirna_variances[top_indices]
    
    # 4. Standardization
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X_selected).astype(np.float32)
    
    stats = {
        "modality": "miRNA",
        "input_mirnas": n_mirnas,
        "mirnas_passing_missing_filter": len(filtered_mirnas),
        "selected_mirnas_count": actual_top_n,
        "imputed_entries_count": int(np.sum(nan_mask[:, retained_mask])),
        "variance_min_retained": float(selected_variances[-1]) if len(selected_variances) > 0 else 0.0,
        "variance_max_retained": float(selected_variances[0]) if len(selected_variances) > 0 else 0.0,
        "mean_after_scaling": float(np.mean(X_scaled)),
        "std_after_scaling": float(np.mean(np.std(X_scaled, axis=0)))
    }
    
    return X_scaled, selected_mirnas, scaler, stats
