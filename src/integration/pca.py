"""Modality-specific Principal Component Analysis (PCA) for dimensionality reduction.

Fitted exclusively on the analysis cohort without outcome labels (zero data leakage).
Records cumulative explained variance ratios and component counts for full transparency.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.decomposition import PCA

def reduce_modality_pca(
    data_matrix: np.ndarray,
    modality_name: str = "Omics",
    variance_threshold: float = 0.80,
    max_components: Optional[int] = 50,
    random_state: int = 42
) -> Tuple[np.ndarray, PCA, Dict[str, Any]]:
    """Perform PCA on a standardized single-omics data matrix.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Standardized matrix of shape (n_samples, n_features), dtype float32.
    modality_name : str
        Human-readable name of the modality (e.g. 'RNA', 'miRNA').
    variance_threshold : float
        Target cumulative explained variance (e.g. 0.80 for 80%).
    max_components : Optional[int]
        Cap on maximum number of principal components to retain.
    random_state : int
        Seed for reproducibility.
        
    Returns
    -------
    X_pca : np.ndarray
        Transformed matrix of shape (n_samples, n_selected_components).
    pca_model : PCA
        Fitted scikit-learn PCA model.
    summary : dict
        Audit report containing component counts, variance ratios, and scree values.
    """
    n_samples, n_features = data_matrix.shape
    n_components_fit = min(n_samples, n_features, 100)
    
    # Fit initial PCA to inspect full variance spectrum
    pca_full = PCA(n_components=n_components_fit, random_state=random_state)
    pca_full.fit(data_matrix)
    
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    
    # Identify number of components reaching target variance
    n_components = int(np.searchsorted(cum_var, variance_threshold) + 1)
    if max_components is not None:
        n_components = min(n_components, max_components)
    n_components = max(2, min(n_components, n_samples - 1))
    
    # Transform with selected component count
    pca_final = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca_final.fit_transform(data_matrix).astype(np.float32)
    
    actual_cum_var = float(np.sum(pca_final.explained_variance_ratio_))
    
    summary = {
        "modality": modality_name,
        "input_features": n_features,
        "n_samples": n_samples,
        "n_components_retained": n_components,
        "target_variance_threshold": variance_threshold,
        "cumulative_variance_explained": round(actual_cum_var, 4),
        "pc1_variance_ratio": round(float(pca_final.explained_variance_ratio_[0]), 4),
        "pc2_variance_ratio": round(float(pca_final.explained_variance_ratio_[1]), 4),
        "top_5_variance_ratios": [round(float(v), 4) for v in pca_final.explained_variance_ratio_[:5]],
        "all_variance_ratios": [float(v) for v in pca_final.explained_variance_ratio_]
    }
    
    return X_pca, pca_final, summary
