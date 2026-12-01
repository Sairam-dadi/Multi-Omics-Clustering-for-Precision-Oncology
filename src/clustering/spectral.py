"""Spectral Clustering module for affinity and graph matrices."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.cluster import SpectralClustering

def run_spectral(
    affinity_or_data: np.ndarray,
    k: int = 4,
    affinity: str = "nearest_neighbors",
    random_state: int = 42,
    n_init: int = 20
) -> Tuple[np.ndarray, SpectralClustering, Dict[str, Any]]:
    """Run Spectral Clustering on feature matrix or precomputed affinity.
    
    Parameters
    ----------
    affinity_or_data : np.ndarray
        Either feature matrix or symmetric precomputed affinity matrix.
    k : int
        Number of clusters.
    affinity : str
        'precomputed' or 'nearest_neighbors' or 'rbf'.
    random_state : int
        Seed for reproducibility.
    n_init : int
        K-Means initializations on spectral embedding.
        
    Returns
    -------
    labels : np.ndarray
        Cluster labels of shape (n_samples,).
    model : SpectralClustering
        Fitted model.
    summary : dict
        Clustering summary.
    """
    model = SpectralClustering(
        n_clusters=k,
        affinity=affinity,
        random_state=random_state,
        n_init=n_init,
        assign_labels="kmeans"
    )
    labels = model.fit_predict(affinity_or_data)
    
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {f"Cluster_{int(u)}": int(c) for u, c in zip(unique, counts)}
    
    summary = {
        "algorithm": "Spectral Clustering",
        "k": k,
        "affinity_type": affinity,
        "cluster_sizes": cluster_sizes,
        "random_state": random_state
    }
    
    return labels, model, summary
