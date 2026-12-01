"""Exploratory PAM50-like Nearest-Centroid Subtype Classifier.

RESEARCH SAFEGUARD NOTICE:
This module implements an exploratory nearest-centroid approximation based on the
published Parker et al. (2009) 50-gene intrinsic subtype centroids (Perou Lab source).
It is intended solely as an RNA-derived molecular comparator for Adjusted Rand Index (ARI)
and Normalized Mutual Information (NMI) benchmarking in research, NOT as the proprietary
clinical Prosigna/PAM50 diagnostic test and NOT as independent biological ground truth.

Mapping to TCGA RNA-seq symbols:
- CDCA1 -> NUF2 (HGNC symbol update)
- KNTC2 -> NDC80 (HGNC symbol update)
- ORC6L -> ORC6L (present in HiSeqV2.gz)
- All other 47 genes match exactly.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Official 50-gene centroids from Perou Lab PAM50 classifier (Parker et al. JCO 2009)
# Format: Gene -> (Basal, Her2, LumA, LumB, Normal)
PAM50_CENTROIDS: Dict[str, Tuple[float, float, float, float, float]] = {
    "ACTR3B": (0.71833189, -0.48166567, 0.00998107, -0.19055133, 0.46572287),
    "ANLN": (0.53737230, 0.26693161, -0.57924572, 0.09880418, -0.83693959),
    "BAG1": (-0.57450687, -0.47607287, 0.75822116, -0.40545862, 0.31655297),
    "BCL2": (-0.11876043, -0.15791396, 0.28748744, -0.44133950, 0.53397887),
    "BIRC5": (0.30048864, 0.40573310, -0.88143437, 0.60385078, -0.87663642),
    "BLVRA": (-0.64267751, 0.33533604, 0.04204202, 0.69120496, -0.16341281),
    "CCNB1": (0.19120814, 0.13547665, -0.49166211, 0.50317636, -0.54526931),
    "CCNE1": (0.56027103, 0.06687223, -0.43029123, -0.01666143, -0.25547606),
    "CDC20": (0.39969524, 0.00835552, -0.46904401, -0.07041247, -0.04550481),
    "CDC6": (0.15941828, 0.58900682, -0.61282431, 0.51089597, -0.59575218),
    "CDCA1": (0.47240017, -0.02381921, -0.71252082, 0.58962688, -0.37053336),  # NUF2 in TCGA
    "CDH3": (0.50836201, 0.21088969, -0.51364934, -1.41913444, 0.75792062),
    "CENPF": (0.48297629, -0.02926616, -0.54374023, 0.27822856, -0.07058308),
    "CEP55": (0.56774889, 0.27638102, -0.74672174, 0.46001576, -1.16237419),
    "CXXC5": (-0.92038581, -0.24155061, 0.46741157, 0.32133502, 0.05090144),
    "EGFR": (-0.03041685, -0.09638262, 0.00916296, -0.41240126, 0.34163708),
    "ERBB2": (-0.80835398, 1.75984423, 0.60819126, 0.15965187, -0.87023846),
    "ESR1": (-2.74651309, -1.51311125, 2.16141188, 1.60589991, -0.41828235),
    "EXO1": (0.42809036, 0.04929719, -0.56747451, 0.14124128, -0.45078054),
    "FGFR4": (-0.27123803, 0.82177815, 0.17081192, -0.24703604, 0.85747278),
    "FOXA1": (-2.62694672, 0.02282715, 1.01745742, 0.36075779, -0.78281211),
    "FOXC1": (1.49045147, -0.94717419, -0.17495796, -1.56485496, 1.11154786),
    "GPR160": (-1.05497467, 0.58319483, 0.68548997, 0.71440760, -0.42356847),
    "GRB7": (-0.27612859, 1.03065778, 0.04156899, 0.08775089, 0.24171099),
    "KIF2C": (0.20357258, -0.16510205, -0.50539467, -0.18289071, -0.39001448),
    "KNTC2": (0.60035617, 0.04254679, -0.58822099, 0.38670684, -1.06962886),  # NDC80 in TCGA
    "KRT14": (0.09682672, -0.44364614, 0.36837594, -0.63944697, 1.73568631),
    "KRT17": (0.48256553, -0.33783710, 0.01420986, -1.46374293, 1.75959844),
    "KRT5": (0.50664042, -0.42826178, 0.21532007, -0.91160727, 1.78511690),
    "MAPT": (-0.42582927, -0.35750654, 0.70062272, -0.19034057, 0.11782850),
    "MDM2": (-0.25136621, -0.10672868, 0.14195743, -0.13377904, 0.27421401),
    "MELK": (0.52303387, 0.19801311, -0.58208811, 0.44793463, -0.74376468),
    "MIA": (1.57827637, -0.90489862, -0.16525858, -1.42292627, 2.03885956),
    "MKI67": (0.47653745, 0.06566236, -0.50187162, -0.14521787, -0.16600406),
    "MLPH": (-0.33997246, -0.19522866, 0.33930442, -0.45614991, 0.75075836),
    "MMP11": (-0.55603767, 0.50675876, -0.00625509, 0.33419931, -2.32698512),
    "MYBL2": (0.38989345, 0.20526358, -0.84356993, 0.46728199, -0.60170475),
    "MYC": (0.17876381, -1.04683283, -0.09083082, 0.01526440, 1.02917620),
    "NAT1": (-0.93684895, -0.08998849, 2.92278679, 0.47078804, -0.36327376),
    "ORC6L": (0.21630480, 0.20440245, -0.35222067, 0.11062765, -0.25587949),
    "PGR": (-0.42913339, -0.27940992, 0.44578500, -0.44883984, 0.12601148),
    "PHGDH": (0.63451887, -0.18662586, -0.39868223, -1.03013932, 0.66043775),
    "PTTG1": (0.26413189, 0.05580989, -0.63446827, 0.24972528, -0.54978126),
    "RRM2": (0.15620468, 0.68272489, -0.95076020, 0.35066384, -1.12105493),
    "SFRP1": (0.98798846, -1.04820267, 0.13156636, -1.72045826, 2.43628867),
    "SLC39A6": (-1.05112505, -0.69573646, 2.06145907, 1.65330302, 0.11688969),
    "TMEM45B": (-1.10945818, 1.33063617, 0.44624204, 0.37568823, 0.03620891),
    "TYMS": (0.44980090, 0.05294490, -0.64460208, 0.49260652, -0.72698945),
    "UBE2C": (0.21853415, 0.06108060, -0.51981840, 0.29279931, -0.40889469),
    "UBE2T": (0.38990890, 0.28453681, -0.53925939, 0.73895213, -0.95238101)
}

SUBTYPES = ["Basal", "Her2", "LumA", "LumB", "Normal"]

# Mapping from centroid gene keys to TCGA HiSeqV2 symbols
CENTROID_TO_TCGA_MAP = {
    "CDCA1": "NUF2",
    "KNTC2": "NDC80"
}

def classify_pam50_subtypes(
    raw_rna_matrix: np.ndarray,
    gene_names: List[str],
    patient_ids: List[str]
) -> Tuple[pd.Series, pd.DataFrame, Dict[str, Any]]:
    """Predict exploratory PAM50-like intrinsic subtypes using Parker et al. centroids.
    
    Parameters
    ----------
    raw_rna_matrix : np.ndarray
        Unscaled log2(RSEM + 1) RNA-seq expression matrix of shape (n_patients, n_genes).
    gene_names : List[str]
        Gene symbols corresponding to matrix columns.
    patient_ids : List[str]
        Patient identifiers matching matrix rows.
        
    Returns
    -------
    predicted_subtypes : pd.Series
        Subtype call per patient ('Basal', 'Her2', 'LumA', 'LumB', 'Normal').
    correlation_df : pd.DataFrame
        Spearman correlation coefficients for each patient across all 5 centroids.
    metadata : dict
        Audit metadata describing the classifier, genes mapped, and normalization.
    """
    gene_to_col = {g: idx for idx, g in enumerate(gene_names)}
    
    # Check presence and map all 50 genes
    mapped_genes: List[str] = []
    tcga_cols: List[int] = []
    centroid_matrix_rows: List[List[float]] = []
    missing_genes: List[str] = []
    
    for c_gene, c_vals in PAM50_CENTROIDS.items():
        tcga_sym = CENTROID_TO_TCGA_MAP.get(c_gene, c_gene)
        if tcga_sym in gene_to_col:
            mapped_genes.append(c_gene)
            tcga_cols.append(gene_to_col[tcga_sym])
            centroid_matrix_rows.append(list(c_vals))
        else:
            missing_genes.append(c_gene)
            
    if len(mapped_genes) < 40:
        raise ValueError(f"Too few PAM50 genes found ({len(mapped_genes)}/50). Cannot classify.")
        
    # Extract patient expression for mapped PAM50 genes: shape (n_patients, n_mapped_genes)
    X_pam50 = raw_rna_matrix[:, tcga_cols].astype(np.float64)
    
    # Reference median-centering: subtract cohort median per gene
    cohort_medians = np.median(X_pam50, axis=0)
    X_centered = X_pam50 - cohort_medians
    
    # Centroid matrix: shape (n_mapped_genes, 5)
    C = np.array(centroid_matrix_rows, dtype=np.float64)
    
    # Compute Spearman rank correlation between each patient and each of 5 centroids
    n_patients = len(patient_ids)
    correlations = np.zeros((n_patients, 5), dtype=np.float64)
    
    for i in range(n_patients):
        pt_expr = X_centered[i, :]
        for k_idx in range(5):
            r, _ = spearmanr(pt_expr, C[:, k_idx])
            correlations[i, k_idx] = r if not np.isnan(r) else -1.0
            
    # Assign subtype with maximum correlation
    best_idx = np.argmax(correlations, axis=1)
    assigned_subtypes = [SUBTYPES[idx] for idx in best_idx]
    
    corr_df = pd.DataFrame(
        correlations,
        index=patient_ids,
        columns=SUBTYPES
    )
    corr_df["assigned_subtype"] = assigned_subtypes
    corr_df["confidence_margin"] = np.sort(correlations, axis=1)[:, -1] - np.sort(correlations, axis=1)[:, -2]
    
    predicted_series = pd.Series(assigned_subtypes, index=patient_ids, name="pam50_exploratory_subtype")
    
    subtype_counts = predicted_series.value_counts().to_dict()
    
    metadata = {
        "classifier_name": "Exploratory PAM50-like Nearest-Centroid Subtype Approximation",
        "citation": "Parker et al. (JCO 2009); Centroids from Perou Lab PAM50 repository",
        "correlation_metric": "Spearman rank correlation",
        "normalization_applied": "Gene-wise cohort median centering on log2(RSEM + 1)",
        "mapped_genes_count": len(mapped_genes),
        "missing_genes_count": len(missing_genes),
        "missing_genes": missing_genes,
        "subtype_distribution": subtype_counts,
        "research_disclaimer": "RNA-derived exploratory molecular comparator; not proprietary Prosigna clinical assay and not biological ground truth."
    }
    
    return predicted_series, corr_df, metadata


def evaluate_against_pam50(
    cluster_labels: np.ndarray,
    pam50_subtypes: pd.Series
) -> Dict[str, Any]:
    """Compute Adjusted Rand Index (ARI) and NMI against exploratory PAM50 calls.
    
    Parameters
    ----------
    cluster_labels : np.ndarray
        Unsupervised cluster labels of shape (n_patients,).
    pam50_subtypes : pd.Series
        Exploratory PAM50 subtype labels of shape (n_patients,).
        
    Returns
    -------
    dict with:
        - adjusted_rand_index: float in [-1, 1]
        - normalized_mutual_info: float in [0, 1]
        - contingency_table: dict
    """
    subtype_codes = pd.Categorical(pam50_subtypes).codes
    
    ari = float(adjusted_rand_score(subtype_codes, cluster_labels))
    nmi = float(normalized_mutual_info_score(subtype_codes, cluster_labels))
    
    # Contingency cross-tabulation
    ct = pd.crosstab(
        pd.Series(cluster_labels, name="Discovered_Cluster"),
        pam50_subtypes
    ).to_dict()
    
    return {
        "adjusted_rand_index": round(ari, 4),
        "normalized_mutual_info": round(nmi, 4),
        "cross_tabulation": ct,
        "comparator_type": "Exploratory PAM50-like Subtypes (RNA-derived)"
    }
