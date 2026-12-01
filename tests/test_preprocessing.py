"""Unit tests for modality-specific preprocessing modules."""

import pytest
import numpy as np
from src.preprocessing.rna import preprocess_rna
from src.preprocessing.mirna import preprocess_mirna
from src.preprocessing.cnv import preprocess_cnv

def test_rna_preprocessing():
    np.random.seed(42)
    n_patients = 50
    n_genes = 100
    
    # Synthetic expression: 80 active genes, 20 silent genes
    raw = np.random.exponential(scale=2.0, size=(n_patients, 80))
    silent = np.zeros((n_patients, 20))
    matrix = np.hstack([raw, silent]).astype(np.float32)
    gene_names = [f"GENE_{i}" for i in range(n_genes)]

    X_scaled, sel_genes, scaler, stats = preprocess_rna(
        data_matrix=matrix,
        gene_names=gene_names,
        top_n_genes=30,
        min_expressed_fraction=0.20
    )

    assert X_scaled.shape == (50, 30)
    assert len(sel_genes) == 30
    assert stats["genes_passing_expression_filter"] == 80
    assert stats["selected_genes_count"] == 30
    
    # Check scaling properties (mean ~ 0, std ~ 1)
    np.testing.assert_allclose(np.mean(X_scaled, axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.std(X_scaled, axis=0), 1.0, atol=1e-5)


def test_mirna_preprocessing():
    np.random.seed(42)
    n_patients = 50
    n_mirnas = 60

    # 40 miRNAs with sparse observations, 20 with >90% missing
    matrix = np.random.uniform(0.5, 5.0, size=(n_patients, 40))
    # inject ~30% missing in the good ones
    mask = np.random.rand(*matrix.shape) < 0.3
    matrix[mask] = np.nan
    
    # bad miRNAs with 95% missing
    bad = np.full((n_patients, 20), np.nan)
    bad[0:2, :] = 1.0
    matrix = np.hstack([matrix, bad]).astype(np.float32)
    mirna_names = [f"MIMAT_{i}" for i in range(n_mirnas)]

    X_scaled, sel_mirnas, scaler, stats = preprocess_mirna(
        data_matrix=matrix,
        mirna_names=mirna_names,
        top_n_mirnas=25,
        max_missing_fraction=0.80,
        impute_value=0.0
    )

    assert X_scaled.shape == (50, 25)
    assert len(sel_mirnas) == 25
    assert stats["mirnas_passing_missing_filter"] == 40
    assert not np.isnan(X_scaled).any()
    np.testing.assert_allclose(np.mean(X_scaled, axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.std(X_scaled, axis=0), 1.0, atol=1e-5)


def test_cnv_preprocessing():
    np.random.seed(42)
    n_patients = 50
    n_genes = 80

    # Discrete calls {-2, -1, 0, 1, 2}
    # 50 altered genes, 30 completely diploid (0)
    altered = np.random.choice([-2, -1, 0, 1, 2], size=(n_patients, 50), p=[0.1, 0.2, 0.4, 0.2, 0.1])
    diploid = np.zeros((n_patients, 30))
    matrix = np.hstack([altered, diploid]).astype(np.float32)
    gene_names = [f"CNV_GENE_{i}" for i in range(n_genes)]

    X_scaled, sel_genes, scaler, stats = preprocess_cnv(
        data_matrix=matrix,
        gene_names=gene_names,
        top_n_genes=20,
        min_alteration_frequency=0.05
    )

    assert X_scaled.shape == (50, 20)
    assert len(sel_genes) == 20
    assert stats["genes_passing_frequency_filter"] == 50
    np.testing.assert_allclose(np.mean(X_scaled, axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.std(X_scaled, axis=0), 1.0, atol=1e-5)
