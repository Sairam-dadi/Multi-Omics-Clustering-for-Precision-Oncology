## 7. Phase 3 & Research Validation Summary (Programmatically Generated)

All tables, counts, hazard ratios, RMST estimates, effect sizes, and p-values below were generated directly from pipeline JSON/CSV outputs. Original Phase 1 and Phase 2 artifacts remain unmodified.

### 7.1 Phase 0 & Phase 1 Verification Audit
- **Verification Status**: `PASSED (100% consistent)` (`0` discrepancies vs. raw files)
| Modality / Source | Features | Total Samples | Primary Tumors (01) | Normals (11) | Metastases (06) | Unique Primary Patients |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RNA (`HiSeqV2.gz`) | 20,530 | 1,218 | 1,097 | 114 | 7 | 1,097 |
| MIRNA (`miRNA_HiSeq_gene.gz`) | 2,238 | 832 | 749 | 76 | 7 | 749 |
| METHYLATION (`HumanMethylation450.gz`) | 485,577 | 888 | 785 | 98 | 5 | 785 |
| CNV (`Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz`) | 24,776 | 1,080 | 1,080 | 0 | 0 | 1,080 |
- **Cohort Flow to N=612**: RNA (1097) ∩ miRNA (749) = 747 → ∩ CNV (1080) = 741 (3-omics) → ∩ Methylation (785) = 612 (4-omics) → ∩ Clinical (1098) = **612**.
- **Survival & Clinical Alignment**: 611 recorded OS durations, 1 missing (`TCGA-PL-A8LV`), 7 zero-day records, 79 observed death events (`NPZ-Clinical aligned: True`).

### 7.2 Cluster Selection (k=4), PAM50-like Provenance & Primary Baseline Naming
- **Primary Baseline Nomenclature**: The original `1/sqrt(d)` early fusion baseline is referred to consistently as **"CNV-weighted early fusion (61% of joint PCA variance)"**. This reflects the observed post-hoc variance contribution (`CNV = 61.36%` of Joint PCA variance, `55.64%` of concatenated variance vs. `miRNA = 3.36% / 4.76%`), NOT an intentional design choice to prioritize CNV.
- **Why k=4 Was Selected Over k=2 / k=3**: Although `k=2` (Silhouette `0.1639`, Stability ARI `0.9519`) and `k=3` (Silhouette `0.1620`, Stability ARI `0.9529`) scored higher on geometric separation and stability, `k=4` (`Silhouette = 0.1409`, `Stability ARI = 0.9294`) was chosen as the exploratory reference configuration because it increased concordance with the exploratory PAM50-like comparator (`ARI = 0.2237`, `NMI = 0.2700`). Clinical variables and survival outcomes were excluded prior to choosing `k`.
- **Limitation Disclosure**: Because exploratory PAM50-like agreement guided the selection of `k=4`, PAM50 concordance is **NOT independent validation**.
- **PAM50-like Provenance**: Confirmed absent from GDC clinical.tsv (no official PAM50 or receptor columns). All labels were computed by src/evaluation/pam50.py from HiSeqV2.gz (log2 RSEM+1) via gene-wise cohort median centering and Spearman rank correlation against Parker et al. (2009) centroids (50/50 genes mapped: CDCA1->NUF2, KNTC2->NDC80), and represent exploratory PAM50-like approximations rather than official TCGA PAM50 clinical calls. Subtype distribution: {'LumA': 178, 'LumB': 139, 'Basal': 125, 'Normal': 85, 'Her2': 85}.
- **Verified Molecular Subgroup Sizes (`early_kmeans_k4` in `cluster_assignments_4omics.csv`)**: Cluster 1 (label 0) = **101**, Cluster 2 (label 1) = **243**, Cluster 3 (label 2) = **138**, Cluster 4 (label 3) = **130** (**Total = 612**).

### 7.3 Single-Omics vs. Multi-Omics & Clustering Algorithm Comparisons (k=4)
| Representation (K-Means k=4, seed=42, n_init=25) | Dims | Silhouette | Davies-Bouldin | Bootstrap Stability ARI | Exploratory PAM50-like ARI / NMI | Subgroup Sizes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| RNA only (30 PCs) | 30 | 0.1563 | 2.1459 | 0.7518 | 0.3527 / 0.4463 | 126 / 221 / 104 / 161 |
| miRNA only (30 PCs) | 30 | 0.1293 | 2.2393 | 0.7886 | 0.1886 / 0.2639 | 196 / 100 / 208 / 108 |
| Methylation only (30 PCs) | 30 | 0.1700 | 1.7185 | 0.6750 | 0.2164 / 0.2887 | 135 / 110 / 203 / 164 |
| CNV only (12 PCs) | 12 | 0.2117 | 1.6577 | 0.7588 | 0.0877 / 0.0938 | 164 / 74 / 148 / 226 |
| CNV-weighted early fusion (61% of joint PCA variance) | 25 | 0.1409 | 2.2515 | 0.9294 | 0.2237 / 0.2700 | 101 / 243 / 138 / 130 |
| 4-Omics Early Fusion (Equal-Variance, Sensitivity) | 25 | 0.1123 | 2.3968 | 0.8386 | 0.3084 / 0.3926 | 158 / 167 / 111 / 176 |

> *Feature-Space Disclaimer*: Silhouette and Davies-Bouldin indices depend on embedding dimensionality and distance scale across single-omics PCA subspaces (12–30 PCs) and 25-component Early Fusion Joint PCA representations, and are **not directly comparable across different feature spaces**.

![Single-Omics vs Multi-Omics Comparison](../figures/single_vs_multiomics_comparison.png)

#### Clustering Algorithm Comparison Across Fused Spaces (Comparable Bootstrap Stability ARI)
| Strategy | Algorithm | Silhouette | Davies-Bouldin | Calinski-Harabasz | Bootstrap Stability ARI | Exploratory PAM50-like ARI | Subgroup Sizes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| CNV-weighted early fusion (61% Joint PCA) | K-Means | 0.1409 | 2.2515 | 82.96 | 0.9294 | 0.2237 | 101 / 243 / 138 / 130 |
| CNV-weighted early fusion (61% Joint PCA) | Hierarchical (ward) | 0.1144 | 2.4752 | 66.19 | 0.5410 | 0.1805 | 249 / 156 / 88 / 119 |
| CNV-weighted early fusion (61% Joint PCA) | Spectral | 0.1227 | 2.0330 | 70.64 | 0.7322 | 0.1753 | 352 / 104 / 120 / 36 |
| CNV-weighted early fusion (61% Joint PCA) | Consensus | 0.1410 | 2.2521 | 82.93 | 0.9212 (15 outer x 15 inner) | 0.2139 | 245 / 98 / 140 / 129 |
| Similarity_Fusion (SNF Spectral) | K-Means | 0.0920 | 3.2213 | 35.70 | 0.3893 | 0.2273 | 232 / 163 / 123 / 94 |
| Similarity_Fusion (SNF Spectral) | Hierarchical (average) | 0.0714 | 3.2546 | 26.85 | 0.5350 | 0.2176 | 313 / 134 / 142 / 23 |
| Similarity_Fusion (SNF Spectral) | Spectral | 0.0644 | 2.1803 | 23.98 | 0.7999 | 0.1302 | 477 / 99 / 15 / 21 |
| Similarity_Fusion (SNF Spectral) | Consensus | 0.0896 | 3.2752 | 34.61 | 0.4173 (15 outer x 15 inner) | 0.2130 | 148 / 229 / 141 / 94 |

> *Feature-Space & Consensus Diagnostic Note*: Metrics cannot be compared directly between Early Fusion Joint PCA (25 PCs) and SNF Spectral Embedding (20 eigenvectors). SNF displays weak geometric separation (`Silhouette = 0.0644–0.0920`) and unstable K-Means/Consensus partitions (`Stability ARI = 0.3893–0.4173`), and Early Fusion Hierarchical (`ward`) shows weaker resampling stability (`ARI = 0.5410`) than K-Means (`0.9294`). Consensus Clustering internal CDF AUC (non-ARI metric, stored separately) was `0.7216` for Early Fusion and `0.7200` for SNF.

### 7.4 Kaplan-Meier Survival, 5-Year RMST & Equal-Variance Sensitivity Analysis
- **RMST Methodology Verified**: Analytical Greenwood variance over $\tau = 5$ years (`1,826.25` days), yielding SE = $\sqrt{\sum (\int_{t_k}^\tau S(u)du)^2 d_k / [Y_k(Y_k - d_k)]}$, matching 500-replicate bootstrap within ~1.1 days. KM display curves truncate where `n_risk < 10`.
- **Hungarian Alignment Between Partitions (C13)**: Optimal 1-to-1 permutation aligned **389 / 612 patients (63.56%, ARI = 0.4018)** between CNV-weighted baseline and Equal-Variance sensitivity.

| CNV-Weighted \ Equal-Variance Aligned | EqVar Cluster 1 | EqVar Cluster 2 | EqVar Cluster 3 | EqVar Cluster 4 | Row Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cluster 1** | 98 | 3 | 0 | 0 | **101** |
| **Cluster 2** | 1 | 129 | 2 | 111 | **243** |
| **Cluster 3** | 7 | 13 | 112 | 6 | **138** |
| **Cluster 4** | 5 | 31 | 44 | 50 | **130** |

#### Side-by-Side Survival Metrics: CNV-Weighted Primary vs. Equal-Variance Aligned Sensitivity
| Partition & Subgroup | n (Events) | 1-Yr Surv | 3-Yr Surv | 5-Yr Surv | 5-Yr RMST Days (SE) [95% CI] | Truncation (`n_risk>=10`) | Median Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| CNV-Weighted: Cluster 1 | 100 (14) | 0.9668 | 0.8508 | 0.8168 | 1645.3 (53.3) [1540.9-1749.8] | 8.12 yrs | Unreliable (tail crossing at 10.84 yrs, n_risk=1) |
| CNV-Weighted: Cluster 2 | 243 (23) | 0.9776 | 0.9180 | 0.8131 | 1703.0 (27.9) [1648.2-1757.7] | 9.00 yrs | Not Reached |
| CNV-Weighted: Cluster 3 | 138 (19) | 0.9762 | 0.8960 | 0.7871 | 1670.7 (40.3) [1591.8-1749.7] | 7.85 yrs | Unreliable (tail crossing at 9.51 yrs, n_risk=4) |
| CNV-Weighted: Cluster 4 | 130 (23) | 0.9687 | 0.8583 | 0.7480 | 1622.1 (47.5) [1529.1-1715.2] | 8.15 yrs | Unreliable (tail crossing at 9.48 yrs, n_risk=4) |
| CNV-Weighted: Overall Cohort | 611 (79) | 0.9737 | 0.8898 | 0.7942 | 1668.7 (19.7) [1630.1-1707.3] | 10.05 yrs | Unreliable (tail crossing at 10.84 yrs, n_risk=9) |
| Equal-Var Aligned: Cluster 1 | 110 (19) | 0.9694 | 0.8381 | 0.7553 | 1613.3 (52.8) [1509.8-1716.8] | 8.30 yrs | Unreliable (tail crossing at 9.51 yrs, n_risk=2) |
| Equal-Var Aligned: Cluster 2 | 176 (16) | 0.9940 | 0.9441 | 0.8681 | 1736.0 (27.0) [1683.1-1789.0] | 8.97 yrs | Unreliable (tail crossing at 18.05 yrs, n_risk=1) |
| Equal-Var Aligned: Cluster 3 | 158 (20) | 0.9731 | 0.9221 | 0.7736 | 1680.1 (36.5) [1608.6-1751.5] | 7.85 yrs | Not Reached |
| Equal-Var Aligned: Cluster 4 | 167 (24) | 0.9552 | 0.8273 | 0.7548 | 1619.9 (44.9) [1532.0-1707.8] | 8.63 yrs | Not Reached |

- **Log-Rank Comparison**: CNV-weighted primary $\chi^2 = 3.5302$ ($p = 0.3169$); Equal-variance aligned sensitivity $\chi^2 = 7.0066$ ($p = 0.0717$, BH-FDR $p = 0.0717$). Neither shows statistically significant overall survival separation, and survival differences are NOT used to choose between fusion methods.

![Kaplan-Meier Survival Curves with Risk Table](../figures/km_survival_k4_early_fusion.png)
![Fusion Sensitivity KM Comparison](../figures/fusion_sensitivity_km_comparison.png)

### 7.5 Exploratory Multivariable Cox Models, EPV & Exclusion Flow
#### Mutually Exclusive Sequential Exclusion Flow (Primary Stage I-III Model)
| Step | Patients Excluded | Deaths Lost | Remaining N | Remaining Deaths |
| :--- | :---: | :---: | :---: | :---: |
| Initial matched 4-omics cohort | 0 | 0 | 612 | 79 |
| 1. Exclude missing OS duration | 1 | 0 | 611 | 79 |
| 2. Exclude missing age (among valid OS) | 29 | 3 | 582 | 76 |
| 3. Exclude Stage Unknown (among valid OS & age) | 42 | 21 | 540 | 55 |
| 4. Exclude Stage 0/X (0 events; sparse separation) | 2 | 0 | 538 | 55 |
| 5. Exclude Stage IV (sparse category causing separation) | 6 | 5 | 532 | 50 |

- **Primary Model (Stages I-III, Ref = Cluster 1 & Stage I)**: $N=532$, Events = **50**, Fitted Coefficients = **6**, **EPV = 8.33** (`C-index = 0.7436`). This model is **exploratory with limited statistical power and potential overfitting** (EPV < 10 is descriptive context, not a pass/fail gate).
- **Proportional Hazards Violation Flag (B9)**: `Proportional hazards assumption is violated for age_at_diagnosis_years (rank time-transform p < 0.05); corresponding hazard ratios reflect time-averaged effects and require cautious interpretation.` (Specifically, `age_at_diagnosis_years` PH test $p = 0.0452$, requiring cautious interpretation of the age HR).
- **Unknown/Other-Stage Sensitivity Model (B10 — Merged `Other/Unknown` Design Used)**: Retaining Stage 0/X (n=2, 0 deaths) and Stage IV (n=6, 5 deaths) as separate indicator categories causes complete separation / Newton-Raphson non-convergence even under a small penalizer=0.01. Therefore, the sensitivity model retains all N=582 complete-case patients by merging Stage IV, Stage 0/X, and Stage Unknown into a combined Stage_Other_Unknown category (converging unpenalized). Retaining Unknown/Other patients recovers 26 deaths lost in Stage Unknown/IV exclusions but does NOT eliminate selection or misclassification bias because missing pathologic stage reflects mixed etiologies. Retains $N=582$, Events = **76** (excluded: 1 missing OS, 29 missing age = 30 pts, 3 deaths), Coefficients = **7**, **EPV = 10.86**, `C-index = 0.7734`, `all_covariates_satisfy_ph = True`.

| Covariate | Primary CNV-W HR [95% CI] (p, PH p) | Unknown/Other-Merged CNV-W HR [95% CI] (p, PH p) | Equal-Var Sensitivity HR [95% CI] (p, PH p) |
| :--- | :--- | :--- | :--- |
| `Cluster_2` | 1.038 [0.40-2.68] (p=0.9386, PH p=0.7763) | 0.664 [0.34-1.31] (p=0.2361, PH p=0.7881) | 0.751 [0.29-1.93] (p=0.5528, PH p=0.5186) |
| `Cluster_3` | 0.904 [0.33-2.48] (p=0.8445, PH p=0.3467) | 1.159 [0.57-2.36] (p=0.6851, PH p=0.6674) | 1.143 [0.48-2.71] (p=0.7607, PH p=0.7535) |
| `Cluster_4` | 1.760 [0.69-4.51] (p=0.2388, PH p=0.1742) | 1.374 [0.68-2.79] (p=0.3793, PH p=0.5360) | 1.406 [0.59-3.32] (p=0.4376, PH p=0.9610) |
| `age_at_diagnosis_years` | 1.056 [1.03-1.08] (p=3.0063e-06, PH p=0.0452) | 1.044 [1.02-1.06] (p=8.1236e-06, PH p=0.1600) | 1.054 [1.03-1.08] (p=7.6578e-06, PH p=0.0838) |
| `Stage_II` | 2.196 [0.89-5.43] (p=0.0888, PH p=0.8436) | 1.857 [0.76-4.54] (p=0.1745, PH p=0.7642) | 2.222 [0.89-5.53] (p=0.0859, PH p=0.7857) |
| `Stage_III` | 3.590 [1.38-9.34] (p=0.0088, PH p=0.1788) | 3.300 [1.28-8.48] (p=0.0131, PH p=0.2850) | 3.817 [1.46-10.00] (p=0.0064, PH p=0.2759) |
| `Stage_Other_Unknown` | — (Excluded) | 9.085 [3.68-22.42] (p=1.6799e-06, PH p=0.3338) | — (Excluded) |

### 7.6 Clinical Associations, Cramér's V & BH-FDR Side-by-Side (CNV-Weighted vs. Equal-Variance)
| Test (4-Test Family BH-FDR) | CNV-Weighted Primary Result (Raw p / BH-FDR p) | Equal-Variance Aligned Sensitivity Result (Raw p / BH-FDR p) |
| :--- | :--- | :--- |
| **AJCC Main Stages I-III** (N=547) | $\chi^2=22.01$, **Cramér's V = 0.1418** (0.0012 / **0.0024**) | $\chi^2=19.58$, **Cramér's V = 0.1338** (0.0033 / **0.0044**) |
| **Histology (3-Class)** (N=600) | $\chi^2=91.77$, **Cramér's V = 0.2765** (1.2999e-17 / **5.1998e-17**) | $\chi^2=117.15$, **Cramér's V = 0.3124** (6.4729e-23 / **2.5892e-22**) |
| **Age at Diagnosis** (N=583) | $H=2.9967$ (0.3921 / **0.3921**, NS) | $H=14.6534$ (0.0021 / **0.0043**, Sig) |
| **Overall Survival Log-Rank** (N=611) | $\chi^2=3.5302$ (0.3169 / **0.3921**, NS) | $\chi^2=7.0066$ (0.0717 / **0.0717**, NS) |

![AJCC Main Stages Distribution](../figures/clinical_stage_by_cluster.png)
![Histological Classification Distribution](../figures/clinical_histology_by_cluster.png)

### 7.7 Exploratory Candidate Molecular Markers (Effect-Size Thresholds & Annotation Coverage)
- **Circularity & Genome Scope Notice**: Features below are **post-clustering descriptive findings subject to selection circularity (double-dipping)** rather than independent discoveries; differential p-values may be inflated and are shown purely as descriptive context. Testing covers ONLY variance-selected subsets (`2,000` RNA genes / `500` miRNAs / `3,000` CpG probes), NOT the full genome. **Annotation coverage**: RNA (`2,000/2,000` HGNC gene symbols); miRNA (`0/500` mapped to `hsa-miR` locally — unmatched `MIMAT` IDs retained); Methylation (`0/3,000` mapped to genes locally — raw `cg` probe IDs retained).

| Modality | Subgroup | Tested Features | `|r_rb| >= 0.5` Count | `|r_rb| >= 0.3` Count | Top #1 Exploratory Feature (Direction, r_rb, Descriptive FDR p) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| RNA | Cluster 1 (n=101) | 2000 | 652 | 1150 | `MLPH` (Lower in subgroup, r_rb=-0.963, FDR p=0.0000e+00) |
| RNA | Cluster 2 (n=243) | 2000 | 27 | 361 | `NOSTRIN` (Higher in subgroup, r_rb=0.669, FDR p=2.2421e-41) |
| RNA | Cluster 3 (n=138) | 2000 | 0 | 116 | `GPRIN2` (Lower in subgroup, r_rb=-0.486, FDR p=7.2614e-15) |
| RNA | Cluster 4 (n=130) | 2000 | 0 | 31 | `GDF5` (Lower in subgroup, r_rb=-0.392, FDR p=1.3387e-08) |
| miRNA | Cluster 1 (n=101) | 500 | 93 | 215 | `MIMAT0003242` (Higher in subgroup, r_rb=0.885, FDR p=0.0000e+00) |
| miRNA | Cluster 2 (n=243) | 500 | 5 | 111 | `MIMAT0004980` (Lower in subgroup, r_rb=-0.596, FDR p=4.9938e-33) |
| miRNA | Cluster 3 (n=138) | 500 | 0 | 4 | `MIMAT0019841` (Higher in subgroup, r_rb=0.368, FDR p=1.4798e-08) |
| miRNA | Cluster 4 (n=130) | 500 | 0 | 2 | `MIMAT0019037` (Higher in subgroup, r_rb=0.327, FDR p=1.2959e-06) |
| Methylation | Cluster 1 (n=101) | 3000 | 1041 | 1793 | `cg02389084` (Higher in subgroup, r_rb=0.970, FDR p=0.0000e+00) |
| Methylation | Cluster 2 (n=243) | 3000 | 0 | 148 | `cg06350853` (Lower in subgroup, r_rb=-0.488, FDR p=4.2169e-21) |
| Methylation | Cluster 3 (n=138) | 3000 | 2 | 384 | `cg19171161` (Lower in subgroup, r_rb=-0.556, FDR p=7.3710e-20) |
| Methylation | Cluster 4 (n=130) | 3000 | 0 | 206 | `cg04008888` (Higher in subgroup, r_rb=0.443, FDR p=2.5246e-11) |
