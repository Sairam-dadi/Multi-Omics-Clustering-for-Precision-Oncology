"""Master Phase 2 Multi-Omics Integration and Clustering Pipeline.

Executes:
1. Modality-specific PCA with explained variance accounting.
2. Dual integration: Early Fusion (Weighted Concatenation + Joint PCA)
   and Similarity Network Fusion (SNF with spectral Laplacian coordinates).
3. Comprehensive clustering comparison: K-Means, Agglomerative Hierarchical,
   Spectral, and Consensus Clustering across k = 2..8.
4. Multidimensional evaluation: Silhouette Score, Davies-Bouldin Index,
   Calinski-Harabasz Index, and Bootstrap Stability.
5. External comparison against exploratory PAM50-like subtypes (ARI & NMI).
6. 3-omics cohort comparison (N=741).
7. Figure generation and structured report generation.
"""

import json
import os
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.cohort import RAW_DATA_PATHS
from src.data.loader import stream_load_features
from src.integration.pca import reduce_modality_pca
from src.integration.early_fusion import integrate_early_fusion
from src.integration.similarity_fusion import integrate_similarity_fusion
from src.clustering.kmeans import run_kmeans
from src.clustering.hierarchical import run_hierarchical
from src.clustering.spectral import run_spectral
from src.clustering.consensus import run_consensus_clustering
from src.evaluation.metrics import evaluate_clustering
from src.evaluation.stability import evaluate_cluster_stability
from src.evaluation.pam50 import classify_pam50_subtypes, evaluate_against_pam50, PAM50_CENTROIDS, CENTROID_TO_TCGA_MAP

def run_phase2_pipeline(
    data_4omics_path: str = "data/processed/cohort_4omics.npz",
    data_3omics_path: str = "data/processed/cohort_3omics.npz",
    report_dir: str = "results/reports",
    fig_dir: str = "results/figures",
    k_range: range = range(2, 9),
    random_state: int = 42
) -> Dict[str, Any]:
    """Execute complete Phase 2 integration and clustering pipeline."""
    start_time = time.time()
    os.makedirs(report_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("==================================================")
    print("PHASE 2: MULTI-OMICS INTEGRATION & CLUSTERING")
    print("==================================================")

    # 1. Load Preprocessed 4-Omics Cohort Data (N=612)
    print("\n[Step 1/7] Loading preprocessed 4-omics cohort (N=612)...")
    d4 = np.load(data_4omics_path)
    patients_4omics = [str(p) for p in d4["patients"]]
    X_rna_4 = d4["X_rna"]
    X_mirna_4 = d4["X_mirna"]
    X_meth_4 = d4["X_meth"]
    X_cnv_4 = d4["X_cnv"]
    n_patients = len(patients_4omics)
    print(f"  -> Loaded 4-omics cohort: {n_patients} patients")
    print(f"     RNA: {X_rna_4.shape}, miRNA: {X_mirna_4.shape}, Meth: {X_meth_4.shape}, CNV: {X_cnv_4.shape}")

    # 2. Exploratory PAM50-Like Subtype Generation (RNA-derived comparator)
    print("\n[Step 2/7] Generating exploratory PAM50-like subtype calls...")
    pam50_req_genes = set()
    for g in PAM50_CENTROIDS.keys():
        pam50_req_genes.add(CENTROID_TO_TCGA_MAP.get(g, g))
    
    raw_pam50_matrix, pam50_genes_found, _ = stream_load_features(
        RAW_DATA_PATHS["rna"],
        target_patients=patients_4omics,
        selected_features=pam50_req_genes,
        dtype=np.float32
    )
    pam50_series, pam50_corr_df, pam50_meta = classify_pam50_subtypes(
        raw_rna_matrix=raw_pam50_matrix,
        gene_names=pam50_genes_found,
        patient_ids=patients_4omics
    )
    print(f"  -> Mapped PAM50 genes: {pam50_meta['mapped_genes_count']}/50")
    print(f"  -> Subtype distribution: {pam50_meta['subtype_distribution']}")

    # 3. Modality-Specific PCA
    print("\n[Step 3/7] Performing modality-specific PCA (80% variance target)...")
    pca_summaries: Dict[str, Any] = {}
    X_pca_dict: Dict[str, np.ndarray] = {}
    
    for name, mat in [("RNA", X_rna_4), ("miRNA", X_mirna_4), ("Methylation", X_meth_4), ("CNV", X_cnv_4)]:
        X_pca, model, summ = reduce_modality_pca(
            mat, modality_name=name, variance_threshold=0.80, max_components=30, random_state=random_state
        )
        X_pca_dict[name] = X_pca
        pca_summaries[name] = summ
        print(f"  * {name}: {summ['input_features']} features -> {summ['n_components_retained']} PCs ({summ['cumulative_variance_explained']*100:.1f}% var)")

    # 4. Multi-Omics Integration (Early Fusion & Similarity Fusion)
    print("\n[Step 4/7] Integrating multi-omics layers...")
    
    # 4a. Early Fusion
    print("  * Computing Early Fusion (weighted concatenation + joint PCA)...")
    X_concat, X_joint_pca, joint_pca_model, early_summary = integrate_early_fusion(
        X_pca_dict, n_joint_components=25, random_state=random_state
    )
    print(f"    Joint PCA shape: {X_joint_pca.shape} ({early_summary['joint_pca_cumulative_variance']*100:.1f}% var)")

    # 4b. Similarity / Kernel Fusion (SNF)
    print("  * Computing Similarity Network Fusion (adaptive k-NN + network diffusion)...")
    W_fused, X_spectral, ind_affinities, sim_summary = integrate_similarity_fusion(
        X_pca_dict, n_neighbors=20, n_spectral_components=20, n_iterations=15
    )
    print(f"    Spectral embedding shape: {X_spectral.shape}")

    # 5. Multi-Algorithm Clustering Comparison across k = 2..8
    print("\n[Step 5/7] Running clustering across algorithms and k = 2..8...")
    clustering_results: List[Dict[str, Any]] = []
    
    # Define clustering targets
    targets = [
        {"strategy": "Early_Fusion", "space": "Joint_PCA", "matrix": X_joint_pca},
        {"strategy": "Similarity_Fusion", "space": "Spectral_Embedding", "matrix": X_spectral}
    ]

    for target in targets:
        strat = target["strategy"]
        mat = target["matrix"]
        print(f"\n  Evaluating strategy: {strat}...")
        
        for k in k_range:
            # 1. K-Means
            km_labels, _, _ = run_kmeans(mat, k=k, random_state=random_state)
            km_metrics = evaluate_clustering(mat, km_labels)
            km_stab = evaluate_cluster_stability(
                mat, lambda X, k_val, seed: run_kmeans(X, k=k_val, random_state=seed)[0], k=k, n_iterations=20, random_state=random_state
            )
            km_pam50 = evaluate_against_pam50(km_labels, pam50_series)
            clustering_results.append({
                "strategy": strat, "algorithm": "K-Means", "k": k,
                "silhouette_score": km_metrics["silhouette_score"],
                "davies_bouldin": km_metrics["davies_bouldin_index"],
                "calinski_harabasz": km_metrics["calinski_harabasz_index"],
                "stability_ari": km_stab["mean_stability_ari"],
                "pam50_ari": km_pam50["adjusted_rand_index"],
                "pam50_nmi": km_pam50["normalized_mutual_info"],
                "cluster_sizes": km_metrics["cluster_sizes"],
                "labels": km_labels.tolist()
            })

            # 2. Agglomerative Hierarchical
            linkage_type = "ward" if strat == "Early_Fusion" else "average"
            hier_labels, _, _ = run_hierarchical(mat, k=k, linkage=linkage_type)
            hier_metrics = evaluate_clustering(mat, hier_labels)
            hier_stab = evaluate_cluster_stability(
                mat, lambda X, k_val, seed: run_hierarchical(X, k=k_val, linkage=linkage_type)[0], k=k, n_iterations=20, random_state=random_state
            )
            hier_pam50 = evaluate_against_pam50(hier_labels, pam50_series)
            clustering_results.append({
                "strategy": strat, "algorithm": f"Hierarchical ({linkage_type})", "k": k,
                "silhouette_score": hier_metrics["silhouette_score"],
                "davies_bouldin": hier_metrics["davies_bouldin_index"],
                "calinski_harabasz": hier_metrics["calinski_harabasz_index"],
                "stability_ari": hier_stab["mean_stability_ari"],
                "pam50_ari": hier_pam50["adjusted_rand_index"],
                "pam50_nmi": hier_pam50["normalized_mutual_info"],
                "cluster_sizes": hier_metrics["cluster_sizes"],
                "labels": hier_labels.tolist()
            })

            # 3. Spectral Clustering
            spec_labels, _, _ = run_spectral(mat, k=k, affinity="nearest_neighbors", random_state=random_state)
            spec_metrics = evaluate_clustering(mat, spec_labels)
            spec_stab = evaluate_cluster_stability(
                mat, lambda X, k_val, seed: run_spectral(X, k=k_val, affinity="nearest_neighbors", random_state=seed)[0], k=k, n_iterations=20, random_state=random_state
            )
            spec_pam50 = evaluate_against_pam50(spec_labels, pam50_series)
            clustering_results.append({
                "strategy": strat, "algorithm": "Spectral", "k": k,
                "silhouette_score": spec_metrics["silhouette_score"],
                "davies_bouldin": spec_metrics["davies_bouldin_index"],
                "calinski_harabasz": spec_metrics["calinski_harabasz_index"],
                "stability_ari": spec_stab["mean_stability_ari"],
                "pam50_ari": spec_pam50["adjusted_rand_index"],
                "pam50_nmi": spec_pam50["normalized_mutual_info"],
                "cluster_sizes": spec_metrics["cluster_sizes"],
                "labels": spec_labels.tolist()
            })

            # 4. Consensus Clustering
            cons_labels, cons_mat, cons_summ = run_consensus_clustering(
                mat, k=k, n_resamples=30, subsample_fraction=0.80, random_state=random_state
            )
            cons_metrics = evaluate_clustering(mat, cons_labels)
            cons_pam50 = evaluate_against_pam50(cons_labels, pam50_series)
            clustering_results.append({
                "strategy": strat, "algorithm": "Consensus", "k": k,
                "silhouette_score": cons_metrics["silhouette_score"],
                "davies_bouldin": cons_metrics["davies_bouldin_index"],
                "calinski_harabasz": cons_metrics["calinski_harabasz_index"],
                "stability_ari": cons_summ["cdf_auc"],  # CDF AUC is consensus stability measure
                "pam50_ari": cons_pam50["adjusted_rand_index"],
                "pam50_nmi": cons_pam50["normalized_mutual_info"],
                "cluster_sizes": cons_metrics["cluster_sizes"],
                "labels": cons_labels.tolist()
            })
            
            print(f"    k={k}: K-Means Sil={km_metrics['silhouette_score']:.3f}, Hier Sil={hier_metrics['silhouette_score']:.3f}, Spec Sil={spec_metrics['silhouette_score']:.3f}, Cons Sil={cons_metrics['silhouette_score']:.3f}")

    # Convert results to DataFrame for analysis
    results_df = pd.DataFrame(clustering_results)

    # 6. Optional 3-Omics Cohort Comparison (N=741)
    print("\n[Step 6/7] Running 3-omics cohort comparison (N=741)...")
    d3 = np.load(data_3omics_path)
    X_rna_3 = d3["X_rna"]
    X_mirna_3 = d3["X_mirna"]
    X_cnv_3 = d3["X_cnv"]
    
    # 3-omics PCA & Early Fusion
    X_pca_3 = {}
    for name, mat in [("RNA", X_rna_3), ("miRNA", X_mirna_3), ("CNV", X_cnv_3)]:
        xp, _, _ = reduce_modality_pca(mat, modality_name=name, variance_threshold=0.80, max_components=30, random_state=random_state)
        X_pca_3[name] = xp
        
    _, X_joint_3, _, early_3_summ = integrate_early_fusion(X_pca_3, n_joint_components=25, random_state=random_state)
    
    results_3omics: List[Dict[str, Any]] = []
    for k in k_range:
        km_l, _, _ = run_kmeans(X_joint_3, k=k, random_state=random_state)
        km_m = evaluate_clustering(X_joint_3, km_l)
        results_3omics.append({
            "k": k,
            "algorithm": "K-Means (Early Fusion)",
            "silhouette_score": km_m["silhouette_score"],
            "davies_bouldin": km_m["davies_bouldin_index"],
            "cluster_sizes": km_m["cluster_sizes"]
        })

    # 7. Generate Figures
    print("\n[Step 7/7] Generating research figures...")
    
    # Figure 1: Scree / Cumulative Variance
    plt.figure(figsize=(9, 5))
    for name, summ in pca_summaries.items():
        cum = np.cumsum(summ["all_variance_ratios"])[:30]
        plt.plot(range(1, len(cum)+1), cum, marker="o", label=f"{name} ({summ['n_components_retained']} PCs)")
    plt.axhline(0.80, color="gray", linestyle="--", alpha=0.7, label="80% Threshold")
    plt.xlabel("Principal Component Index")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("Modality-Specific PCA Scree Plot (TCGA-BRCA)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig1_path = os.path.join(fig_dir, "pca_variance_scree.png")
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    # Figure 2: Early Fusion 2D Joint PCA colored by K-Means (k=4)
    km4_row = results_df[(results_df["strategy"] == "Early_Fusion") & (results_df["algorithm"] == "K-Means") & (results_df["k"] == 4)].iloc[0]
    km4_labels = np.array(km4_row["labels"])
    
    plt.figure(figsize=(8, 6))
    palette = sns.color_palette("Set2", 4)
    for c_idx in range(4):
        mask = km4_labels == c_idx
        plt.scatter(X_joint_pca[mask, 0], X_joint_pca[mask, 1], label=f"Cluster {c_idx+1} (n={np.sum(mask)})", alpha=0.7, s=30, color=palette[c_idx])
    plt.xlabel(f"Joint PC1 ({early_summary['joint_pc1_variance']*100:.1f}% var)")
    plt.ylabel(f"Joint PC2 ({early_summary['joint_pc2_variance']*100:.1f}% var)")
    plt.title("Multi-Omics Early Fusion: Joint PCA Space (k=4 Clusters)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig2_path = os.path.join(fig_dir, "early_fusion_pca_2d.png")
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    # Figure 3: Similarity Fusion Spectral Embedding (k=4)
    spec4_row = results_df[(results_df["strategy"] == "Similarity_Fusion") & (results_df["algorithm"] == "Spectral") & (results_df["k"] == 4)].iloc[0]
    spec4_labels = np.array(spec4_row["labels"])
    
    plt.figure(figsize=(8, 6))
    for c_idx in range(4):
        mask = spec4_labels == c_idx
        plt.scatter(X_spectral[mask, 0], X_spectral[mask, 1], label=f"Cluster {c_idx+1} (n={np.sum(mask)})", alpha=0.7, s=30, color=palette[c_idx])
    plt.xlabel("Spectral Eigenvector 1")
    plt.ylabel("Spectral Eigenvector 2")
    plt.title("Multi-Omics Similarity Network Fusion: Spectral Embedding (k=4 Clusters)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig3_path = os.path.join(fig_dir, "similarity_fusion_spectral_2d.png")
    plt.savefig(fig3_path, dpi=200)
    plt.close()

    # Figure 4: Metric Comparison Curves (Silhouette vs k)
    plt.figure(figsize=(10, 5))
    for (strat, alg), grp in results_df.groupby(["strategy", "algorithm"]):
        plt.plot(grp["k"], grp["silhouette_score"], marker="s", label=f"{strat} - {alg}")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Clustering Quality Comparison Across k = 2..8")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig4_path = os.path.join(fig_dir, "clustering_metrics_comparison.png")
    plt.savefig(fig4_path, dpi=200)
    plt.close()

    # Figure 5: PAM50 Cross-Tabulation Heatmap (k=4 K-Means Early Fusion)
    ct_data = pd.crosstab(
        pd.Series(km4_labels + 1, index=pam50_series.index, name="Discovered Cluster"),
        pam50_series
    )
    plt.figure(figsize=(7, 5))
    sns.heatmap(ct_data, annot=True, fmt="d", cmap="Blues", cbar=True)
    plt.title("Cross-Tabulation: Discovered Clusters vs Exploratory PAM50 Calls")
    plt.tight_layout()
    fig5_path = os.path.join(fig_dir, "pam50_cross_tabulation.png")
    plt.savefig(fig5_path, dpi=200)
    plt.close()

    # Figure 6: Consensus Matrix Heatmap for k=4
    _, cons_mat_4, _ = run_consensus_clustering(X_joint_pca, k=4, n_resamples=30, subsample_fraction=0.80, random_state=random_state)
    sort_order = np.argsort(km4_labels)
    sorted_cons = cons_mat_4[np.ix_(sort_order, sort_order)]
    plt.figure(figsize=(7, 6))
    sns.heatmap(sorted_cons, cmap="Blues", cbar=True, xticklabels=False, yticklabels=False)
    plt.title("Consensus Matrix Heatmap (k=4, Ordered by Cluster)")
    plt.tight_layout()
    fig6_path = os.path.join(fig_dir, "consensus_clustering_heatmap.png")
    plt.savefig(fig6_path, dpi=200)
    plt.close()

    # Save assignments to CSV
    cluster_assignments_df = pd.DataFrame({
        "patient_id": patients_4omics,
        "early_kmeans_k4": km4_labels,
        "similarity_spectral_k4": spec4_labels,
        "exploratory_pam50": pam50_series.values
    }).set_index("patient_id")
    assignments_csv = os.path.join("data/processed", "cluster_assignments_4omics.csv")
    cluster_assignments_df.to_csv(assignments_csv)

    total_elapsed = time.time() - start_time
    
    # Save structured evaluation report
    report = {
        "report_title": "Multi-Omics Integration and Clustering Evaluation Report",
        "phase": "Phase 2 - Integration and Clustering",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": round(total_elapsed, 2),
        "cohorts": {
            "primary_4omics_count": n_patients,
            "comparison_3omics_count": len(d3["patients"])
        },
        "modality_pca_summaries": pca_summaries,
        "integration_summaries": {
            "early_fusion": early_summary,
            "similarity_fusion": sim_summary
        },
        "pam50_validation": pam50_meta,
        "results_4omics_summary": results_df.drop(columns=["labels"]).to_dict(orient="records"),
        "results_3omics_summary": results_3omics,
        "generated_figures": [fig1_path, fig2_path, fig3_path, fig4_path, fig5_path, fig6_path],
        "cluster_assignments_file": assignments_csv
    }
    
    report_path = os.path.join(report_dir, "cluster_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nPhase 2 completed successfully in {total_elapsed:.2f} seconds!")
    print(f"Results report saved to: {report_path}")
    return report

if __name__ == "__main__":
    run_phase2_pipeline()
