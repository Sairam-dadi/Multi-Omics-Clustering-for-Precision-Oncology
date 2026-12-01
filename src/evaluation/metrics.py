"""Internal cluster evaluation metrics: Silhouette, Davies-Bouldin, and Calinski-Harabasz."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def evaluate_clustering(
    data_matrix: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean"
) -> Dict[str, Any]:
    """Compute internal clustering quality metrics.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_samples, n_features).
    labels : np.ndarray
        Cluster labels of shape (n_samples,).
    metric : str
        Distance metric ('euclidean').
        
    Returns
    -------
    dict with:
        - silhouette_score: float in [-1, 1] (higher is better)
        - davies_bouldin_index: float >= 0 (lower is better)
        - calinski_harabasz_index: float >= 0 (higher is better)
        - n_clusters: int
        - cluster_sizes: dict
        - size_ratio_min_max: float (balance measure)
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    # Internal metrics require at least 2 distinct clusters and less than n_samples
    if n_clusters < 2 or n_clusters >= len(labels):
        return {
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "calinski_harabasz_index": None,
            "n_clusters": n_clusters,
            "cluster_sizes": {f"Cluster_{int(u)}": int(np.sum(labels == u)) for u in unique_labels},
            "valid": False
        }

    # Silhouette score
    sil = float(silhouette_score(data_matrix, labels, metric=metric))
    
    # Davies-Bouldin index
    db = float(davies_bouldin_score(data_matrix, labels))
    
    # Calinski-Harabasz index
    ch = float(calinski_harabasz_score(data_matrix, labels))
    
    # Sizes and balance
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {f"Cluster_{int(u)}": int(c) for u, c in zip(unique, counts)}
    size_ratio = float(counts.min() / counts.max()) if counts.max() > 0 else 0.0
    
    return {
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(db, 4),
        "calinski_harabasz_index": round(ch, 2),
        "n_clusters": n_clusters,
        "cluster_sizes": cluster_sizes,
        "size_ratio_min_max": round(size_ratio, 4),
        "valid": True
    }
