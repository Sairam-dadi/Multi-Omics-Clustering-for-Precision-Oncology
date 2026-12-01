"""Consensus Clustering module (Monti et al. 2003).

Performs bootstrap subsampling to assess cluster stability, computes the consensus
matrix and CDF curve, and produces consensus cluster assignments.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering

def run_consensus_clustering(
    data_matrix: np.ndarray,
    k: int = 4,
    n_resamples: int = 50,
    subsample_fraction: float = 0.80,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run Consensus Clustering via bootstrap subsampling.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_samples, n_features).
    k : int
        Number of clusters.
    n_resamples : int
        Number of subsampling bootstrap iterations (default 50).
    subsample_fraction : float
        Proportion of patients sampled in each iteration (default 0.80).
    random_state : int
        Seed for reproducibility.
        
    Returns
    -------
    labels : np.ndarray
        Consensus cluster assignments of shape (n_samples,).
    consensus_matrix : np.ndarray
        Pairwise consensus matrix of shape (n_samples, n_samples), values in [0, 1].
    summary : dict
        Consensus CDF statistics, AUC, and cluster sizes.
    """
    n_samples = data_matrix.shape[0]
    n_sub = int(n_samples * subsample_fraction)
    rng = np.random.default_rng(random_state)
    
    # Co-clustering and co-occurrence accumulators
    co_cluster_count = np.zeros((n_samples, n_samples), dtype=np.float32)
    co_sampled_count = np.zeros((n_samples, n_samples), dtype=np.float32)
    
    for b in range(n_resamples):
        # Sample patient indices without replacement
        sub_indices = rng.choice(n_samples, size=n_sub, replace=False)
        sub_data = data_matrix[sub_indices]
        
        # Sub-cluster using KMeans
        km = KMeans(n_clusters=k, random_state=random_state + b, n_init=10)
        sub_labels = km.fit_predict(sub_data)
        
        # Outer mesh for sampled indices
        idx_mesh = np.ix_(sub_indices, sub_indices)
        co_sampled_count[idx_mesh] += 1.0
        
        # Pairwise equality indicator
        same_cluster = (sub_labels[:, None] == sub_labels[None, :]).astype(np.float32)
        co_cluster_count[idx_mesh] += same_cluster
        
    # Consensus matrix
    with np.errstate(divide="ignore", invalid="ignore"):
        consensus_matrix = np.where(
            co_sampled_count > 0,
            co_cluster_count / co_sampled_count,
            0.0
        ).astype(np.float32)
    np.fill_diagonal(consensus_matrix, 1.0)
    
    # Final clustering on (1 - consensus_matrix) using Agglomerative average linkage
    dist_matrix = 1.0 - consensus_matrix
    np.fill_diagonal(dist_matrix, 0.0)
    
    agg = AgglomerativeClustering(n_clusters=k, linkage="average", metric="precomputed")
    labels = agg.fit_predict(dist_matrix)
    
    # Compute CDF over off-diagonal elements
    triu_indices = np.triu_indices(n_samples, k=1)
    consensus_pairs = consensus_matrix[triu_indices]
    
    cdf_bins = np.linspace(0.0, 1.0, 101)
    cdf_values = np.array([np.mean(consensus_pairs <= b) for b in cdf_bins])
    auc = float(np.trapezoid(cdf_values, cdf_bins) if hasattr(np, 'trapezoid') else np.trapz(cdf_values, cdf_bins))
    
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {f"Cluster_{int(u)}": int(c) for u, c in zip(unique, counts)}
    
    summary = {
        "algorithm": "Consensus Clustering",
        "k": k,
        "n_resamples": n_resamples,
        "subsample_fraction": subsample_fraction,
        "cdf_auc": round(auc, 4),
        "cluster_sizes": cluster_sizes,
        "random_state": random_state
    }
    
    return labels, consensus_matrix, summary
