"""Similarity Network and Kernel Fusion for Multi-Omics Integration.

Constructs patient-patient affinity matrices per modality using adaptive local scaling
(k-NN kernel bandwidth) and fuses them into a unified patient similarity network.
Extracts spectral Laplacian coordinates for graph clustering.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import eigh

def compute_affinity_matrix(
    data_matrix: np.ndarray,
    n_neighbors: int = 20,
    mu: float = 0.5
) -> np.ndarray:
    """Compute patient-patient affinity matrix with adaptive k-NN scaling.
    
    Parameters
    ----------
    data_matrix : np.ndarray
        Shape (n_patients, n_features).
    n_neighbors : int
        Number of nearest neighbors to estimate local density / scale.
    mu : float
        Scaling hyperparameter.
        
    Returns
    -------
    W : np.ndarray
        Symmetric affinity matrix with shape (n_patients, n_patients), values in [0, 1].
    """
    n_samples = data_matrix.shape[0]
    dist_mat = cdist(data_matrix, data_matrix, metric="euclidean").astype(np.float32)
    
    # Compute local scale sigma_i as mean distance to k-nearest neighbors
    sorted_dists = np.sort(dist_mat, axis=1)
    actual_k = min(n_neighbors, n_samples - 1)
    sigmas = np.mean(sorted_dists[:, 1:actual_k+1], axis=1) + 1e-6
    
    # Pairwise scale denominator: (sigma_i + sigma_j + dist_ij) / 3
    sigma_mat = (sigmas[:, None] + sigmas[None, :] + dist_mat) / 3.0
    
    W = np.exp(- (dist_mat ** 2) / (2 * (mu * sigma_mat) ** 2))
    np.fill_diagonal(W, 0.0)
    
    # Symmetrize
    W = (W + W.T) / 2.0
    return W.astype(np.float32)


def integrate_similarity_fusion(
    modality_matrices: Dict[str, np.ndarray],
    n_neighbors: int = 20,
    n_spectral_components: int = 20,
    n_iterations: int = 15
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """Fuse multi-omics affinity networks via iterative network diffusion (SNF-inspired).
    
    Parameters
    ----------
    modality_matrices : Dict[str, np.ndarray]
        Mapping from modality name to matrix of shape (n_patients, d_m).
    n_neighbors : int
        Neighbors for local affinity calculation.
    n_spectral_components : int
        Number of spectral Laplacian eigenvectors to extract.
    n_iterations : int
        Number of cross-network diffusion iterations.
        
    Returns
    -------
    W_fused : np.ndarray
        Fused symmetric affinity matrix of shape (n_patients, n_patients).
    X_spectral : np.ndarray
        Spectral embedding matrix of shape (n_patients, n_spectral_components).
    individual_affinities : Dict[str, np.ndarray]
        Individual modality affinity matrices.
    summary : dict
        Integration metadata.
    """
    modality_names = list(modality_matrices.keys())
    m_count = len(modality_names)
    n_patients = modality_matrices[modality_names[0]].shape[0]
    
    # 1. Compute individual affinities
    affinities: Dict[str, np.ndarray] = {}
    P_matrices: List[np.ndarray] = []  # normalized transition matrices
    S_matrices: List[np.ndarray] = []  # local k-NN kernel matrices
    
    for name in modality_names:
        W = compute_affinity_matrix(modality_matrices[name], n_neighbors=n_neighbors)
        affinities[name] = W
        
        # Row normalization for global diffusion P
        row_sums = np.sum(W, axis=1, keepdims=True) + 1e-8
        P = W / (2.0 * row_sums)
        np.fill_diagonal(P, 0.5)
        P_matrices.append(P)
        
        # Local k-NN kernel S
        S = np.zeros_like(W)
        actual_k = min(n_neighbors, n_patients - 1)
        for i in range(n_patients):
            knn_idx = np.argsort(W[i, :])[-actual_k:]
            denom = np.sum(W[i, knn_idx]) + 1e-8
            S[i, knn_idx] = W[i, knn_idx] / denom
        S_matrices.append(S)

    # 2. Iterative Cross-Modality Diffusion
    P_curr = [P.copy() for P in P_matrices]
    for _ in range(n_iterations):
        P_next = []
        for m in range(m_count):
            # Average transition of all other modalities
            other_sum = np.zeros_like(P_curr[0])
            for other_idx in range(m_count):
                if other_idx != m:
                    other_sum += P_curr[other_idx]
            other_avg = other_sum / (m_count - 1)
            
            # Diffusion update: S_m * (average_others) * S_m^T
            P_new = S_matrices[m] @ other_avg @ S_matrices[m].T
            np.fill_diagonal(P_new, 0.5)
            P_next.append(P_new)
        P_curr = P_next
        
    # Fused affinity is the average of diffused networks
    W_fused = np.mean(P_curr, axis=0)
    W_fused = (W_fused + W_fused.T) / 2.0
    np.fill_diagonal(W_fused, 0.0)
    
    # 3. Normalized Spectral Laplacian Embedding
    d = np.sum(W_fused, axis=1) + 1e-8
    d_inv_sqrt = np.diag(1.0 / np.sqrt(d))
    L_sym = d_inv_sqrt @ W_fused @ d_inv_sqrt
    
    # Largest eigenvectors of normalized similarity matrix
    n_comp = min(n_spectral_components, n_patients - 1)
    eigenvalues, eigenvectors = eigh(L_sym)
    
    # Sort descending
    sort_idx = np.argsort(eigenvalues)[::-1]
    top_eigenvectors = eigenvectors[:, sort_idx[:n_comp]]
    
    # Normalize rows of spectral embedding to unit length
    row_norms = np.linalg.norm(top_eigenvectors, axis=1, keepdims=True) + 1e-8
    X_spectral = (top_eigenvectors / row_norms).astype(np.float32)
    
    summary = {
        "integration_strategy": "Similarity / Kernel Network Fusion (SNF)",
        "modalities": modality_names,
        "n_patients": n_patients,
        "n_neighbors": n_neighbors,
        "diffusion_iterations": n_iterations,
        "spectral_components": n_comp,
        "top_eigenvalues": [round(float(v), 4) for v in eigenvalues[sort_idx[:5]]]
    }
    
    return W_fused, X_spectral, affinities, summary
