"""RNA-seq gene expression preprocessing module.

Handles:
1. Low-expression filtering (dropping unexpressed genes).
2. Unsupervised feature selection based on variance across the analysis cohort.
3. Feature standardization (z-score scaling per gene).
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_rna(
    data_matrix: np.ndarray,
    gene_names: List[str],
    top_n_genes: int = 2000,
    min_expressed_fraction: float = 0.20,
    min_expression_val: float = 0.0
) -> Tuple[np.ndarray, List[str], StandardScaler, Dict[str, Any]]:
    """Preprocess RNA-seq log2(RSEM + 1) gene expression data.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_patients, n_genes), dtype float32.
    gene_names : List[str]
        Gene symbols matching matrix columns.
    top_n_genes : int
        Number of top variable genes to retain.
    min_expressed_fraction : float
        Minimum fraction of samples that must have expression > min_expression_val.
    min_expression_val : float
        Expression threshold to consider a gene expressed.
        
    Returns
    -------
    X_scaled : np.ndarray
        Standardized matrix of shape (n_patients, top_n_genes).
    selected_genes : List[str]
        List of selected gene symbols.
    scaler : StandardScaler
        Fitted scaler object.
    stats : dict
        Preprocessing audit statistics.
    """
    n_patients, n_genes = data_matrix.shape
    if n_genes != len(gene_names):
        raise ValueError(f"Matrix cols ({n_genes}) != gene_names length ({len(gene_names)})")

    # 1. Low-expression filtering
    expressed_counts = np.sum(data_matrix > min_expression_val, axis=0)
    expressed_mask = (expressed_counts / n_patients) >= min_expressed_fraction
    
    filtered_matrix = data_matrix[:, expressed_mask]
    filtered_genes = [g for g, m in zip(gene_names, expressed_mask) if m]
    
    # 2. Variance calculation & feature selection
    gene_variances = np.var(filtered_matrix, axis=0)
    
    actual_top_n = min(top_n_genes, len(filtered_genes))
    top_indices = np.argsort(gene_variances)[-actual_top_n:][::-1]
    
    X_selected = filtered_matrix[:, top_indices]
    selected_genes = [filtered_genes[i] for i in top_indices]
    selected_variances = gene_variances[top_indices]
    
    # 3. Standardization (zero mean, unit variance)
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X_selected).astype(np.float32)
    
    stats = {
        "modality": "RNA",
        "input_genes": n_genes,
        "genes_passing_expression_filter": len(filtered_genes),
        "selected_genes_count": actual_top_n,
        "variance_min_retained": float(selected_variances[-1]) if len(selected_variances) > 0 else 0.0,
        "variance_max_retained": float(selected_variances[0]) if len(selected_variances) > 0 else 0.0,
        "mean_after_scaling": float(np.mean(X_scaled)),
        "std_after_scaling": float(np.mean(np.std(X_scaled, axis=0)))
    }
    
    return X_scaled, selected_genes, scaler, stats
