"""Unit tests for multi-omics integration and PAM50 classifier."""

import pytest
import numpy as np
import pandas as pd

from src.integration.pca import reduce_modality_pca
from src.integration.early_fusion import integrate_early_fusion
from src.integration.similarity_fusion import compute_affinity_matrix, integrate_similarity_fusion
from src.evaluation.pam50 import classify_pam50_subtypes, evaluate_against_pam50, PAM50_CENTROIDS, CENTROID_TO_TCGA_MAP

def test_pca_reduction():
    np.random.seed(42)
    X = np.random.randn(50, 40).astype(np.float32)
    X_pca, model, summ = reduce_modality_pca(X, modality_name="Test", variance_threshold=0.80, random_state=42)
    
    assert X_pca.shape[0] == 50
    assert X_pca.shape[1] == summ["n_components_retained"]
    assert summ["cumulative_variance_explained"] >= 0.79
    assert summ["n_components_retained"] <= 40


def test_early_fusion():
    np.random.seed(42)
    X1 = np.random.randn(40, 10).astype(np.float32)
    X2 = np.random.randn(40, 20).astype(np.float32)
    
    mods = {"mod1": X1, "mod2": X2}
    X_concat, X_joint, model, summ = integrate_early_fusion(mods, n_joint_components=15, random_state=42)
    
    assert X_concat.shape == (40, 30)
    assert X_joint.shape == (40, 15)
    assert summ["total_concatenated_features"] == 30
    assert summ["joint_pca_components"] == 15


def test_similarity_fusion():
    np.random.seed(42)
    X1 = np.random.randn(30, 8).astype(np.float32)
    X2 = np.random.randn(30, 12).astype(np.float32)
    
    mods = {"mod1": X1, "mod2": X2}
    W_fused, X_spec, affs, summ = integrate_similarity_fusion(
        mods, n_neighbors=10, n_spectral_components=10, n_iterations=5
    )
    
    # Check symmetry of fused network
    np.testing.assert_allclose(W_fused, W_fused.T, atol=1e-5)
    # Check zero diagonal
    np.testing.assert_allclose(np.diag(W_fused), 0.0, atol=1e-5)
    # Check spectral embedding shape
    assert X_spec.shape == (30, 10)
    # Check row normalization
    row_norms = np.linalg.norm(X_spec, axis=1)
    np.testing.assert_allclose(row_norms, 1.0, atol=1e-4)


def test_pam50_classification_and_metrics():
    np.random.seed(42)
    n_pts = 20
    patient_ids = [f"TCGA-TEST-{i:04d}" for i in range(n_pts)]
    
    # Build synthetic matrix containing all PAM50 genes
    gene_list = []
    for g in PAM50_CENTROIDS.keys():
        gene_list.append(CENTROID_TO_TCGA_MAP.get(g, g))
    
    raw_expr = np.random.uniform(2.0, 12.0, size=(n_pts, len(gene_list))).astype(np.float32)
    
    subtypes, corr_df, meta = classify_pam50_subtypes(
        raw_rna_matrix=raw_expr,
        gene_names=gene_list,
        patient_ids=patient_ids
    )
    
    assert len(subtypes) == n_pts
    assert set(subtypes.unique()).issubset({"Basal", "Her2", "LumA", "LumB", "Normal"})
    assert corr_df.shape == (n_pts, 7)  # 5 subtypes + assigned + confidence
    assert meta["mapped_genes_count"] == 50

    # Test ARI evaluation
    mock_clusters = np.random.choice([0, 1, 2, 3], size=n_pts)
    eval_res = evaluate_against_pam50(mock_clusters, subtypes)
    assert "adjusted_rand_index" in eval_res
    assert "normalized_mutual_info" in eval_res
    assert -1.0 <= eval_res["adjusted_rand_index"] <= 1.0
