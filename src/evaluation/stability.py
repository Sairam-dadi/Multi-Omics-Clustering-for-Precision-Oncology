"""Bootstrap cluster stability evaluation.

Assesses cluster reproducibility under perturbation using subsampling bootstrap
and pairwise Adjusted Rand Index / Jaccard stability metrics.
"""

from typing import Callable, Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans

def evaluate_cluster_stability(
    data_matrix: np.ndarray,
    clustering_func: Callable[[np.ndarray, int, int], np.ndarray],
    k: int = 4,
    n_iterations: int = 30,
    subsample_fraction: float = 0.80,
    random_state: int = 42
) -> Dict[str, Any]:
    """Compute cluster stability across bootstrap subsamples.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_samples, n_features).
    clustering_func : callable
        Function taking (X_sub, k, seed) and returning cluster labels.
    k : int
        Number of clusters.
    n_iterations : int
        Number of bootstrap pairs to evaluate.
    subsample_fraction : float
        Fraction of cohort subsampled.
    random_state : int
        Seed for reproducibility.
        
    Returns
    -------
    dict with:
        - mean_stability_ari: float in [-1, 1] (higher is more stable)
        - std_stability_ari: float
        - min_stability_ari: float
        - max_stability_ari: float
        - k: int
    """
    n_samples = data_matrix.shape[0]
    n_sub = int(n_samples * subsample_fraction)
    rng = np.random.default_rng(random_state)
    
    subsample_runs: List[Tuple[np.ndarray, np.ndarray]] = []
    
    # Generate independent subsamples and cluster them
    for i in range(n_iterations):
        sub_idx = rng.choice(n_samples, size=n_sub, replace=False)
        sub_X = data_matrix[sub_idx]
        seed = int(random_state + i * 17)
        sub_labels = clustering_func(sub_X, k, seed)
        subsample_runs.append((sub_idx, sub_labels))
        
    # Evaluate pairwise agreement on shared samples
    pair_aris: List[float] = []
    
    for i in range(len(subsample_runs)):
        idx_i, labels_i = subsample_runs[i]
        map_i = {sample_id: labels_i[pos] for pos, sample_id in enumerate(idx_i)}
        
        for j in range(i + 1, min(i + 10, len(subsample_runs))):
            idx_j, labels_j = subsample_runs[j]
            map_j = {sample_id: labels_j[pos] for pos, sample_id in enumerate(idx_j)}
            
            # Shared samples between run i and run j
            shared = set(idx_i).intersection(set(idx_j))
            if len(shared) > k * 2:
                shared_list = sorted(list(shared))
                l_i = [map_i[s] for s in shared_list]
                l_j = [map_j[s] for s in shared_list]
                score = adjusted_rand_score(l_i, l_j)
                pair_aris.append(score)
                
    if not pair_aris:
        mean_ari = 0.0
        std_ari = 0.0
        min_ari = 0.0
        max_ari = 0.0
    else:
        mean_ari = float(np.mean(pair_aris))
        std_ari = float(np.std(pair_aris))
        min_ari = float(np.min(pair_aris))
        max_ari = float(np.max(pair_aris))
        
    return {
        "k": k,
        "mean_stability_ari": round(mean_ari, 4),
        "std_stability_ari": round(std_ari, 4),
        "min_stability_ari": round(min_ari, 4),
        "max_stability_ari": round(max_ari, 4),
        "n_comparisons": len(pair_aris)
    }
