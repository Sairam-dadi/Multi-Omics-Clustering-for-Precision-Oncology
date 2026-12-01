# Integrative Analysis of Multi-Omics Data for Cancer Heterogeneity and Clinical Outcome Prediction

**Application Name:** Multi-Omics Clustering for Precision Oncology

> **Exploratory Research Disclaimer:** Exploratory research on TCGA-BRCA. Not a diagnostic or clinical decision-support tool. All endpoints, figures, and visualizations present retrospective research findings for academic and educational evaluation only.

---

## 1. Overview & Research Objectives

This repository implements an end-to-end exploratory multi-omics subtyping and survival analysis pipeline for breast invasive carcinoma (**TCGA-BRCA**), paired with a lightweight FastAPI backend and React + Vite web dashboard that serve precomputed, audited research outputs without reloading raw high-dimensional omics matrices at runtime.

Primary objectives:
1. Harmonize four molecular platforms (**RNA expression**, **miRNA expression**, **DNA methylation**, and **somatic CNV**) and clinical/follow-up records across a matched TCGA-BRCA primary tumor cohort.
2. Perform memory-bounded preprocessing (`8 GB` RAM budget, including two-pass streaming variance selection over `485,577` methylation probes) and modality-specific PCA.
3. Partition patients into `k = 4` exploratory molecular subgroups via early fusion (`1/sqrt(d)` baseline and equal-variance sensitivity weighting) and benchmark against Similarity Network Fusion (SNF) and single-omics PCA subspaces.
4. Test associations with AJCC pathologic stage, collapsed histology, and age at diagnosis with Benjamini–Hochberg false discovery rate (FDR) adjustment (`4`-test family).
5. Evaluate overall survival via Kaplan–Meier estimation, `5`-year analytical Greenwood restricted mean survival time (RMST), log-rank testing, and exploratory multivariable Cox proportional hazards regression.
6. Surface audited results transparently in an interactive, partition-isolated web application without fabricating missing metrics or patient assignments.

---

## 2. Research Scope — TCGA-BRCA Only

- All analyses, clinical tables, survival intervals, and candidate feature ranks pertain exclusively to publicly available **TCGA-BRCA** primary solid tumor samples (`01`).
- No non-breast cancer cohorts, multi-cancer generalizations, or external independent clinical validation cohorts are included.

---

## 3. Four Omics Modalities

| Modality | Raw Source File | Raw Features Screened | Selected High-Variance Features | PCA Components |
| :--- | :--- | ---: | ---: | ---: |
| **RNA Expression** | `HiSeqV2.gz` (`log2(RSEM + 1)`) | 20,530 | 2,000 genes | 30 PCs |
| **miRNA Expression** | `miRNA_HiSeq_gene.gz` | 2,238 | 500 miRNAs | 30 PCs |
| **DNA Methylation (450k)** | `HumanMethylation450.gz` | 485,577 | 3,000 CpG probes | 30 PCs |
| **Copy Number Variation (CNV)** | `Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz` | 24,776 | 2,000 genes | 12 PCs |

Matched cohorts established during Phase 0–1 harmonization:
- **4-Omics Primary Cohort:** `N = 612` primary tumors across all four modalities + clinical records.
- **3-Omics Metadata Comparison Cohort:** `N = 741` matched across RNA, miRNA, and CNV (stored strictly separately).
- **Survival Evaluable Cohort:** `N = 611` (`1` patient missing OS duration excluded; `7` zero-day records preserved; `79` death events; `533` censored).

---

## 4. Architecture Overview

```text
src/               # Phases 0–3 scientific preprocessing, PCA, fusion, clustering, survival & validation modules
data/
  raw/             # Raw TCGA-BRCA archives (ignored by .gitignore)
  interim/         # Cohort harmonization metadata JSON
  processed/       # Harmonized clinical CSVs, cluster_assignments_4omics.csv, & .npz arrays
results/
  reports/         # Audited Phase 0–3 JSON/CSV/Markdown reports (preserved deliverables)
  figures/         # 14 precomputed static evaluation PNG figures (preserved deliverables)
tests/             # 30 scientific unit & validation integrity tests
backend/
  app/             # Read-only FastAPI API (zero heavy ML/plotting imports; serves JSON/CSV + allow-listed files)
  tests/           # 20 backend contract, partition isolation, CORS, and path security tests
frontend/
  src/             # 9-page React + Vite + Tailwind CSS + Recharts research application
```

---

## 5. Technologies Used

- **Scientific Pipeline:** Python `3.13`, NumPy, SciPy, pandas, scikit-learn, lifelines, matplotlib, seaborn
- **Backend API:** FastAPI, Uvicorn, Pydantic v2 (`lru_cache` mtime-keyed file loading)
- **Frontend UI:** React 18, Vite 6, React Router v7, Tailwind CSS 3, Recharts 2, Lucide React
- **Testing:** `pytest` (`50` total tests across `tests/` and `backend/tests/`)

---

## 6. Scientific Workflow

1. **Cohort Harmonization (`src/data/`):** Intersect primary tumor barcodes across RNA (`1,097`), miRNA (`749`), CNV (`1,080`), Methylation (`785`), and clinical tables (`1,098`) to produce `N = 612` (`cohort_4omics.npz`) and `N = 741` (`cohort_3omics.npz`).
2. **Preprocessing & PCA (`src/preprocessing/`, `src/integration/pca.py`):** Variance selection and cohort z-score standardization followed by modality-specific PCA (`102` total PCs).
3. **Multi-Omics Integration & Clustering (`src/integration/`, `src/clustering/`):** Early fusion via `w_m = 1/sqrt(d_m)` (`CNV-weighted early fusion (61% of joint PCA variance)`) and sensitivity weighting (`equal_variance`), compressed into `25` Joint PCs and clustered with K-Means (`k = 4`, `seed = 42`, `n_init = 25`), alongside Hierarchical, Spectral, Consensus Clustering, and SNF benchmarks.
4. **Survival, Clinical & Marker Analysis (`src/survival/`, `src/evaluation/`):** Kaplan–Meier + Greenwood `5`-year RMST (`tau = 1826.25` days), log-rank testing, chi-square (`Cramér's V`), Kruskal–Wallis, BH-FDR (`4`-test family), exploratory Cox PH models, exploratory Spearman PAM50-like mapping, and descriptive post-clustering Mann–Whitney U candidate marker counts.

---

## 7. Key Findings (With Scientific Caveats)

- **Fusion Weighting Sensitivity:** Under baseline `1/sqrt(d)` weighting, CNV contributes `55.64%` of weighted concatenated variance (`61.36%` of Joint PCA variance; `joint_pca_cumulative_variance = 0.9047`) vs. miRNA (`4.76%` / `3.36%`). Equal-variance weighting balances concatenated variance (`25.0%` per modality; CNV Joint PCA variance share = `27.81%`, cumulative variance = `0.8314`) and yields `63.56%` patient agreement after Hungarian alignment (`389 / 612`, `ARI = 0.4018`).
- **Cluster Geometry & Stability (`k = 4`):** CNV-weighted K-Means achieves `Silhouette = 0.1409` and bootstrap `Stability ARI = 0.9294` (`101 / 243 / 138 / 130` subgroups) vs. equal-variance (`Silhouette = 0.1123`, `Stability ARI = 0.8386`). Note that `k = 4` selection was guided by exploratory PAM50-like agreement (`ARI = 0.2237`), so PAM50-like concordance is **not independent validation**.
- **Overall Survival (`N = 611`, `79` events):** Unadjusted multivariate log-rank separation is not statistically significant in either CNV-weighted (`chi2 = 3.5302`, `p = 0.3169`) or equal-variance (`chi2 = 7.0066`, `p = 0.0717`) partitions.
- **Clinical Associations (`4`-test BH-FDR):**
  - *CNV-weighted:* AJCC Main Stage I–III (`N = 547`, `Cramér's V = 0.1418`, FDR `p = 0.0024`), Collapsed Histology (`N = 600`, `Cramér's V = 0.2765`, FDR `p = 5.20e-17`), and Age at Diagnosis (`N = 583`, Kruskal–Wallis FDR `p = 0.3921`, NS).
  - *Equal-variance:* AJCC Main Stage I–III (`Cramér's V = 0.1338`, FDR `p = 0.0044`), Histology (`Cramér's V = 0.3124`, FDR `p = 2.59e-22`), and Age (`H = 14.6534`, FDR `p = 0.0043`).
- **Exploratory Cox PH Models:** Primary Stages I–III model (`N = 532`, `50` events, `6` covariates, `EPV = 8.33`) yields `C-index = 0.7436` (`cnv_weighted`) / `0.7658` (`equal_variance`), with age violating the PH assumption in the CNV-weighted model (`p = 0.0452`). Merging Stage IV/0/X/Unknown into `Stage_Other_Unknown` (`N = 582`, `76` events, `EPV = 10.86`) yields `C-index = 0.7734` / `0.7928`.
- **Candidate Markers (`cnv_weighted` only):** Post-clustering Mann–Whitney U screens cover variance-filtered features only (`2,000` RNA HGNC symbols annotated; `0 / 500` miRNAs mapped to `hsa-miR` locally; `0 / 3,000` methylation probes mapped to genes locally) and are subject to selection circularity. Equal-variance candidate markers and patient assignments were not computed (`HTTP 404` returned by backend).

---

## 8. Dataset Organization

- `data/raw/` holds the five original TCGA-BRCA compressed archives (`clinical.project-tcga-brca.2026-11-30.tar.gz`, `Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz`, `HiSeqV2.gz`, `HumanMethylation450.gz`, `miRNA_HiSeq_gene.gz`).
- `data/interim/cohort_metadata.json` records Phase 0–1 cohort intersection traceability.
- `data/processed/` holds `cluster_assignments_4omics.csv` (`612` rows), clinical tables (`clinical_4omics.csv`, `clinical_3omics.csv`, `clinical_cluster_profiles.csv`), and preprocessed `cohort_4omics.npz` / `cohort_3omics.npz`.
- `results/reports/` and `results/figures/` store all audited JSON/CSV/Markdown outputs and the `14` static figures exposed through the backend allow-list (`GET /api/files`).

---

## 9. Backend Installation & Startup (Windows PowerShell)

All commands run from the repository root directory:

```powershell
# Install lightweight backend API dependencies into existing venv
.\venv\Scripts\pip.exe install -r backend\requirements.txt

# Start the FastAPI server (default CORS permits http://localhost:5173 and http://127.0.0.1:5173)
.\venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`. See [backend/README.md](backend/README.md) for full endpoint specifications and security controls.

---

## 10. Frontend Installation & Startup (Windows PowerShell)

On Windows PowerShell, invoke npm using `npm.cmd`:

```powershell
# Install frontend dependencies
npm.cmd install --prefix frontend

# Start Vite development server on http://127.0.0.1:5173
npm.cmd run dev --prefix frontend

# Build production static assets into frontend/dist/
npm.cmd run build --prefix frontend
```

---

## 11. Environment Variable Setup

### Frontend (`frontend/.env`)
Check [frontend/.env.example](frontend/.env.example) and configure `frontend/.env` with the FastAPI base URL:

```dotenv
VITE_API_URL=http://127.0.0.1:8000
```

### Backend (Optional Overrides)
- `ONCOLOGY_PROJECT_ROOT` — Override resolved workspace root directory (defaults to two levels above `backend/app/config.py`).
- `ONCOLOGY_CORS_ORIGINS` — Comma-separated allowed frontend origins (defaults to `http://localhost:5173,http://127.0.0.1:5173`; wildcard `*` is stripped/prohibited).

---

## 12. Testing Instructions

Run the complete `50`-test suite (`30` scientific pipeline/validation tests + `20` FastAPI endpoint/security tests) from the workspace root:

```powershell
.\venv\Scripts\pytest.exe -v
```

Audit frontend npm dependencies:

```powershell
npm.cmd audit --prefix frontend
```

---

## 13. Application Pages

| Route | Page | Purpose |
| :--- | :--- | :--- |
| `/` | **Dashboard** | Cohort summary, API health, subgroup distribution chart, and headline validation indicators |
| `/multi-omics` | **Multi-Omics Overview** | Raw vs. selected feature dimensions, PCA scree visualization, and weighting variance balance |
| `/clustering` | **Clustering Analysis** | `k = 4` subgroup metrics, projection figures, and paginated `cnv_weighted` assignments (`404` handled cleanly for `equal_variance`) |
| `/survival` | **Survival Analysis** | Kaplan–Meier step curves (`n_risk >= 10`), Greenwood `5`-year RMST, log-rank stats, and multivariable Cox models |
| `/clinical` | **Clinical Associations** | AJCC Stage, Histology, Age at diagnosis tables/charts, and `4`-test BH-FDR family summary |
| `/markers` | **Candidate Markers** | Rank-biserial counts, annotation coverage (`2,000/2,000` RNA; `0/500` miRNA; `0/3,000` methylation), and circularity notice (`404` under `equal_variance`) |
| `/validation` | **Validation** | Single-omics vs. multi-omics comparison, algorithm benchmarks, `k = 2..8` sweeps, PAM50-like notice, and Hungarian partition overlap |
| `/reports` | **Reports & Downloads** | Allow-listed `22` downloadable JSON/CSV/Markdown reports and PNG figures (`GET /api/files`) |
| `/about` | **About & Methodology** | Academic overview, `10`-step pipeline summary, partition-scoped findings, and verified limitations |

---

## 14. Limitations & Ethical Disclaimer

- **No External Validation Cohort:** All analyses reflect retrospective TCGA-BRCA data only.
- **No Clinical / Receptor Calls in Clinical Archive:** Official clinical PAM50 and receptor columns are unavailable in the GDC clinical archive; PAM50-like comparator calls are computational approximations computed from `HiSeqV2.gz`.
- **Equal-Variance Scope:** Equal-variance sensitivity results were generated for K-Means (`k = 4`) survival, clinical, Cox, and Hungarian alignment; patient assignment exports, candidate markers, multi-algorithm comparisons, and `k = 2..8` sweeps are uncomputed (`HTTP 404` / `null`).
- **Low Event-Per-Variable (EPV) Power:** Primary Stages I–III Cox regression has `50` events across `6` predictors (`EPV = 8.33 < 10`), and age shows a rank Schoenfeld proportional-hazards violation (`p = 0.0452`) in the CNV-weighted model.
- **Responsible Use:** **Exploratory research on TCGA-BRCA. Not a diagnostic or clinical decision-support tool.** Do not apply discovered molecular subgroups or candidate markers for clinical decision-making.

---

## 15. Future Work

- External validation of cluster stability and survival generalizability on independent breast cancer multi-omics cohorts (e.g., METABRIC).
- Offline integration of miRBase (`MIMAT` -> `hsa-miR`) and Illumina 450k CpG probe-to-gene manifests for candidate marker annotation.
- Prospective out-of-sample evaluation (cross-validated feature selection and clustering) to eliminate post-clustering selection circularity.
- Full dependency lockfiles (`requirements.lock.txt`) and optional frontend route-level code splitting for production deployment.
