"""Early Fusion integration for multi-omics data.

Concatenates modality representations with dimension-balanced weighting (1 / sqrt(d_m)),
followed by joint latent factor extraction via PCA.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.decomposition import PCA

def compute_modality_contributions(
    modality_matrices: Dict[str, np.ndarray],
    X_concat: np.ndarray,
    joint_pca: PCA,
    weights_used: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Calculate exact variance contribution of each modality to X_concat and Joint PCA."""
    modality_names = list(modality_matrices.keys())
    total_concat_var = float(np.sum(np.var(X_concat, axis=0)))
    pc_vars = joint_pca.explained_variance_
    total_joint_var = float(np.sum(pc_vars))

    contributions: Dict[str, Any] = {}
    offset = 0
    for name in modality_names:
        mat = modality_matrices[name]
        d_m = mat.shape[1]
        raw_var = float(np.sum(np.var(mat, axis=0)))
        w_block = X_concat[:, offset: offset + d_m]
        weighted_var = float(np.sum(np.var(w_block, axis=0)))
        comp_slice = joint_pca.components_[:, offset: offset + d_m]
        joint_var_share = float(np.sum((comp_slice ** 2).T @ pc_vars))

        contributions[name] = {
            "dimensions": int(d_m),
            "weight": float(weights_used[name]) if weights_used else round(float(1.0 / np.sqrt(d_m)), 6),
            "raw_pca_total_variance": round(raw_var, 4),
            "weighted_concat_variance": round(weighted_var, 4),
            "weighted_concat_variance_pct": round(weighted_var / total_concat_var * 100, 2) if total_concat_var > 0 else 0.0,
            "joint_pca_variance_share_pct": round(joint_var_share / total_joint_var * 100, 2) if total_joint_var > 0 else 0.0,
        }
        offset += d_m

    return contributions


def integrate_early_fusion(
    modality_matrices: Dict[str, np.ndarray],
    n_joint_components: int = 30,
    random_state: int = 42,
    weighting_mode: str = "sqrt_dim"
) -> Tuple[np.ndarray, np.ndarray, PCA, Dict[str, Any]]:
    """Perform weighted Early Fusion across multiple omics modalities.
    
    Parameters
    ----------
    modality_matrices : Dict[str, np.ndarray]
        Mapping from modality name to matrix of shape (n_patients, d_m).
    n_joint_components : int
        Number of cross-omics principal components to retain in joint embedding.
    random_state : int
        Seed for joint PCA.
    weighting_mode : str
        'sqrt_dim' applies w_m = 1 / sqrt(d_m) (Phase 2 baseline).
        'equal_variance' applies w_m = 1 / sqrt(sum_j Var(X_m[:, j])) so each modality
        contributes equal total variance before Joint PCA.
        
    Returns
    -------
    X_concat : np.ndarray
        Weighted concatenated feature matrix of shape (n_patients, sum(d_m)).
    X_joint_pca : np.ndarray
        Joint PCA representation of shape (n_patients, n_joint_components).
    joint_pca_model : PCA
        Fitted joint PCA model.
    summary : dict
        Integration metadata and variance explained.
    """
    modality_names = list(modality_matrices.keys())
    first_mat = modality_matrices[modality_names[0]]
    n_patients = first_mat.shape[0]
    
    weighted_blocks: List[np.ndarray] = []
    modality_dims: Dict[str, int] = {}
    modality_weights: Dict[str, float] = {}
    
    for name in modality_names:
        mat = modality_matrices[name]
        if mat.shape[0] != n_patients:
            raise ValueError(f"Patient count mismatch in {name}: expected {n_patients}, got {mat.shape[0]}")
        d_m = mat.shape[1]
        if weighting_mode == "sqrt_dim":
            weight = 1.0 / np.sqrt(d_m)
        elif weighting_mode == "equal_variance":
            mod_var = float(np.sum(np.var(mat, axis=0)))
            weight = 1.0 / np.sqrt(mod_var) if mod_var > 0 else 1.0
        else:
            raise ValueError(f"Unsupported weighting_mode: {weighting_mode}")

        weighted_blocks.append(mat * np.float32(weight))
        modality_dims[name] = d_m
        modality_weights[name] = float(weight)
        
    X_concat = np.hstack(weighted_blocks).astype(np.float32)
    
    # Joint PCA on concatenated space
    actual_components = min(n_joint_components, n_patients - 1, X_concat.shape[1])
    joint_pca = PCA(n_components=actual_components, random_state=random_state)
    X_joint_pca = joint_pca.fit_transform(X_concat).astype(np.float32)
    
    cum_var = float(np.sum(joint_pca.explained_variance_ratio_))
    contributions = compute_modality_contributions(modality_matrices, X_concat, joint_pca, modality_weights)
    
    summary = {
        "integration_strategy": f"Early Fusion ({weighting_mode} Concatenation + Joint PCA)",
        "weighting_mode": weighting_mode,
        "modalities": modality_names,
        "n_patients": n_patients,
        "total_concatenated_features": int(X_concat.shape[1]),
        "modality_dimensions": modality_dims,
        "modality_weights": modality_weights,
        "modality_variance_contributions": contributions,
        "joint_pca_components": actual_components,
        "joint_pca_cumulative_variance": round(cum_var, 4),
        "joint_pc1_variance": round(float(joint_pca.explained_variance_ratio_[0]), 4),
        "joint_pc2_variance": round(float(joint_pca.explained_variance_ratio_[1]), 4),
        "joint_pc3_variance": round(float(joint_pca.explained_variance_ratio_[2]), 4)
    }
    
    return X_concat, X_joint_pca, joint_pca, summary
