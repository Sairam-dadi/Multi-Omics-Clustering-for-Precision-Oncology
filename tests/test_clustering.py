"""Unit tests for clustering algorithms and evaluation metrics."""

import pytest
import numpy as np

from src.clustering.kmeans import run_kmeans
from src.clustering.hierarchical import run_hierarchical
from src.clustering.spectral import run_spectral
from src.clustering.consensus import run_consensus_clustering
from src.evaluation.metrics import evaluate_clustering
from src.evaluation.stability import evaluate_cluster_stability

def test_kmeans_clustering():
    np.random.seed(42)
    # 3 distinct Gaussian blobs
    c1 = np.random.randn(20, 5) + 10
    c2 = np.random.randn(20, 5) - 10
    c3 = np.random.randn(20, 5)
    X = np.vstack([c1, c2, c3]).astype(np.float32)

    labels, model, summ = run_kmeans(X, k=3, random_state=42)
    assert len(labels) == 60
    assert len(np.unique(labels)) == 3
    assert summ["k"] == 3
    assert summ["inertia"] > 0

    metrics = evaluate_clustering(X, labels)
    assert metrics["silhouette_score"] > 0.70  # clearly separated clusters
    assert metrics["davies_bouldin_index"] < 0.50


def test_hierarchical_clustering():
    np.random.seed(42)
    X = np.random.randn(40, 6).astype(np.float32)
    labels, model, summ = run_hierarchical(X, k=4, linkage="ward")
    assert len(labels) == 40
    assert len(np.unique(labels)) == 4
    assert summ["linkage"] == "ward"


def test_spectral_clustering():
    np.random.seed(42)
    X = np.random.randn(35, 5).astype(np.float32)
    labels, model, summ = run_spectral(X, k=3, random_state=42)
    assert len(labels) == 35
    assert len(np.unique(labels)) == 3


def test_consensus_clustering():
    np.random.seed(42)
    X = np.random.randn(30, 4).astype(np.float32)
    labels, cons_mat, summ = run_consensus_clustering(
        X, k=3, n_resamples=15, subsample_fraction=0.80, random_state=42
    )
    assert len(labels) == 30
    assert cons_mat.shape == (30, 30)
    assert np.all(cons_mat >= 0.0) and np.all(cons_mat <= 1.0)
    np.testing.assert_allclose(np.diag(cons_mat), 1.0)
    assert "cdf_auc" in summ


def test_cluster_stability():
    np.random.seed(42)
    X = np.random.randn(40, 5).astype(np.float32)
    stab = evaluate_cluster_stability(
        X,
        clustering_func=lambda data, k_val, seed: run_kmeans(data, k=k_val, random_state=seed)[0],
        k=3,
        n_iterations=10,
        random_state=42
    )
    assert "mean_stability_ari" in stab
    assert -1.0 <= stab["mean_stability_ari"] <= 1.0
