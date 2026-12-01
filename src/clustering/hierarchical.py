"""Agglomerative Hierarchical Clustering module."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.cluster import AgglomerativeClustering

def run_hierarchical(
    data_matrix: np.ndarray,
    k: int = 4,
    linkage: str = "ward",
    metric: str = "euclidean"
) -> Tuple[np.ndarray, AgglomerativeClustering, Dict[str, Any]]:
    """Run Agglomerative Hierarchical Clustering.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_samples, n_features).
    k : int
        Number of clusters.
    linkage : str
        'ward', 'complete', or 'average'.
    metric : str
        Distance metric ('euclidean').
        
    Returns
    -------
    labels : np.ndarray
        Cluster labels of shape (n_samples,).
    model : AgglomerativeClustering
        Fitted model.
    summary : dict
        Clustering summary.
    """
    # Ward linkage strictly requires Euclidean metric
    if linkage == "ward":
        metric = "euclidean"
        
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage, metric=metric)
    labels = model.fit_predict(data_matrix)
    
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {f"Cluster_{int(u)}": int(c) for u, c in zip(unique, counts)}
    
    summary = {
        "algorithm": f"Hierarchical ({linkage})",
        "k": k,
        "linkage": linkage,
        "metric": metric,
        "cluster_sizes": cluster_sizes
    }
    
    return labels, model, summary
