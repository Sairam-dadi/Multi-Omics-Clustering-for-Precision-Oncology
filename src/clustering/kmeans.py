"""K-Means clustering module with fixed random seed and inertia tracking."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.cluster import KMeans

def run_kmeans(
    data_matrix: np.ndarray,
    k: int = 4,
    random_state: int = 42,
    n_init: int = 25
) -> Tuple[np.ndarray, KMeans, Dict[str, Any]]:
    """Run K-Means clustering.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_samples, n_features).
    k : int
        Number of clusters.
    random_state : int
        Seed for reproducibility.
    n_init : int
        Number of distinct random centroid initializations.
        
    Returns
    -------
    labels : np.ndarray
        Cluster labels of shape (n_samples,).
    model : KMeans
        Fitted model.
    summary : dict
        Inertia and cluster sizes.
    """
    model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    labels = model.fit_predict(data_matrix)
    
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {f"Cluster_{int(u)}": int(c) for u, c in zip(unique, counts)}
    
    summary = {
        "algorithm": "K-Means",
        "k": k,
        "inertia": float(model.inertia_),
        "cluster_sizes": cluster_sizes,
        "random_state": random_state
    }
    
    return labels, model, summary
