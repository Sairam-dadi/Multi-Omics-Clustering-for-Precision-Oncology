"""Copy Number Variation (GISTIC2) preprocessing module.

Handles:
1. Identification of focal and broad chromosomal alterations (-2, -1, 0, 1, 2).
2. Frequency-based and variance-based alteration filtering.
3. Feature selection for high-frequency recurrently altered genes.
4. Standardization for multi-omics integration.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_cnv(
    data_matrix: np.ndarray,
    gene_names: List[str],
    top_n_genes: int = 2000,
    min_alteration_frequency: float = 0.05
) -> Tuple[np.ndarray, List[str], StandardScaler, Dict[str, Any]]:
    """Preprocess discrete thresholded GISTIC2 CNV data.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_patients, n_genes), values in {-2, -1, 0, 1, 2}.
    gene_names : List[str]
        Gene symbols corresponding to matrix columns.
    top_n_genes : int
        Number of most recurrently altered / variable genes to retain.
    min_alteration_frequency : float
        Minimum fraction of samples with non-zero alteration call (|call| > 0).
        
    Returns
    -------
    X_scaled : np.ndarray
        Standardized matrix of shape (n_patients, top_n_genes).
    selected_genes : List[str]
        List of selected gene symbols.
    scaler : StandardScaler
        Fitted scaler.
    stats : dict
        Preprocessing audit statistics.
    """
    n_patients, n_genes = data_matrix.shape
    if n_genes != len(gene_names):
        raise ValueError(f"Matrix cols ({n_genes}) != gene_names length ({len(gene_names)})")

    # 1. Recurrent alteration frequency (|val| >= 1)
    altered_mask = np.abs(data_matrix) >= 1
    alteration_freq = np.mean(altered_mask, axis=0)
    
    freq_pass_mask = alteration_freq >= min_alteration_frequency
    filtered_matrix = data_matrix[:, freq_pass_mask]
    filtered_genes = [g for g, m in zip(gene_names, freq_pass_mask) if m]
    
    # 2. Variance calculation among recurrently altered genes
    cnv_variances = np.var(filtered_matrix, axis=0)
    
    actual_top_n = min(top_n_genes, len(filtered_genes))
    top_indices = np.argsort(cnv_variances)[-actual_top_n:][::-1]
    
    X_selected = filtered_matrix[:, top_indices]
    selected_genes = [filtered_genes[i] for i in top_indices]
    selected_variances = cnv_variances[top_indices]
    
    # 3. Standardization
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X_selected).astype(np.float32)
    
    stats = {
        "modality": "CNV (GISTIC2)",
        "input_genes": n_genes,
        "genes_passing_frequency_filter": len(filtered_genes),
        "selected_genes_count": actual_top_n,
        "alteration_frequency_min": float(min_alteration_frequency),
        "variance_min_retained": float(selected_variances[-1]) if len(selected_variances) > 0 else 0.0,
        "variance_max_retained": float(selected_variances[0]) if len(selected_variances) > 0 else 0.0,
        "mean_after_scaling": float(np.mean(X_scaled)),
        "std_after_scaling": float(np.mean(np.std(X_scaled, axis=0)))
    }
    
    return X_scaled, selected_genes, scaler, stats
