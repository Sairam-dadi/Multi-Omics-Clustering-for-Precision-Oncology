# TCGA-BRCA Multi-Omics Exploratory API (Phase 4 Backend)

Lightweight, read-only FastAPI service exposing precomputed, audited Phase 0–3 outputs for the **Multi-Omics Clustering for Precision Oncology** project without loading raw TCGA matrices or recomputing ML/survival pipelines.

> **Research Disclaimer:** All endpoints serve exploratory research results only and are **not** clinical recommendations or diagnostic tools.

---

## Architecture

```text
backend/
  app/
    main.py             # FastAPI initialization, CORS middleware, safe error handlers
    config.py           # Configurable paths, CORS allow-list, file download allow-list
    data_loader.py      # Memory-safe JSON/CSV reader with mtime caching (no .npz / raw .gz loading)
    dependencies.py     # FastAPI dependency wiring
    schemas.py          # Pydantic response models
    services/
      cluster_service.py
      report_service.py
    routers/
      health.py
      metadata.py
      clusters.py
      survival.py
      clinical.py
      markers.py
      validation.py
      files.py
  tests/
    test_api.py         # Comprehensive endpoint, partition, security, and error-handling tests
  requirements.txt
  README.md
```

---

## Prerequisites & Installation

From the repository root directory:

```powershell
.\venv\Scripts\pip.exe install -r backend\requirements.txt
```

## Starting the Server

```powershell
.\venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI / Swagger UI is served at:
- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **OpenAPI JSON**: `http://127.0.0.1:8000/openapi.json`

## CORS Configuration

Configured in [config.py](app/config.py) (`ONCOLOGY_CORS_ORIGINS` env override supported; unrestricted `*` wildcard prohibited):
- `http://localhost:5173`
- `http://127.0.0.1:5173`

---

## API Endpoints

Results endpoints accept `?partition=cnv_weighted` (default, primary — labeled **`CNV-weighted early fusion (61% of joint PCA variance)`**) or `?partition=equal_variance` (sensitivity). Uncomputed sensitivity data returns `HTTP 404` without recomputing. Every results endpoint includes a context-specific `limitations` array.

| Endpoint | Query Parameters | `cnv_weighted` Source | `equal_variance` Behavior |
| :--- | :--- | :--- | :--- |
| `GET /api/health` | — | File checks across `results/reports/` & `data/processed/` | Same |
| `GET /api/metadata` | — | `data_quality_report.json`, `phase0_phase1_verification.json`, `cluster_evaluation_report.json`, `survival_analysis_report.json` | Same |
| `GET /api/clusters/summary` | `partition` | `cluster_assignments_4omics.csv` (`101/243/138/130`), `cluster_evaluation_report.json`, `validation_report.json` | Returns stored Hungarian-aligned `validation_report.json` sensitivity summary (`111/176/158/167`) |
| `GET /api/clusters/assignments` | `partition`, `limit` (`1..200`), `offset` (`>=0`) | Paginated `patient_id` & `k=4` label from `cluster_assignments_4omics.csv` | **HTTP 404** (patient-level equal-variance assignments not stored) |
| `GET /api/survival/summary` | `partition` | `survival_analysis_report.json` (KM, 5-yr RMST, log-rank, `n_risk>=10` truncation, `+0.1`-day sensitivity) | Returns stored `validation_report.json` equal-variance KM, RMST, and log-rank (`zero_day_sensitivity_available: false`) |
| `GET /api/survival/cox` | `partition` | `survival_analysis_report.json` (`Primary C-index = 0.7436`, age PH `p=0.0452`; `Other/Unknown Merged C-index = 0.7734`) | Returns stored `validation_report.json` (`Primary C-index = 0.7658`; `Other/Unknown Merged C-index = 0.7928`) |
| `GET /api/clinical/associations` | `partition` | `survival_analysis_report.json` (Stage `V=0.1418`, Histology `V=0.2765`, Age NS `p=0.3921`, BH-FDR) | Returns stored `validation_report.json` (Stage `V=0.1338`, Histology `V=0.3124`, Age Sig `FDR p=0.0043`) |
| `GET /api/markers/summary` | `partition` | `candidate_markers_report.json` (`|r_rb| >= 0.50` / `>= 0.30` counts, circularity warning, annotation coverage) | **HTTP 404** (markers not computed for equal-variance) |
| `GET /api/validation/summary` | `partition` | `validation_report.json` (single-vs-multiomics, algorithm table, `k=2..8`, PAM50-like notice, Hungarian `ARI=0.4018`) | Returns stored equal-variance comparison + Hungarian alignment (`null` with explanation for uncomputed algorithm/`k`-sweep fields) |
| `GET /api/files` | — | Lists allow-listed non-raw, non-clinical files (`results/reports/*.json`, `validation_summary.md`, `top20_candidate_markers.csv`, 14 `results/figures/*.png`) | Same |
| `GET /api/files/{file_id}` | — | Streams approved file (`403` on traversal, `404` on unknown/excluded file IDs) | Same |

### Example Requests

```powershell
curl "http://127.0.0.1:8000/api/clusters/summary?partition=cnv_weighted"
curl "http://127.0.0.1:8000/api/clusters/assignments?partition=cnv_weighted&limit=10&offset=0"
curl "http://127.0.0.1:8000/api/survival/cox?partition=equal_variance"
curl "http://127.0.0.1:8000/api/files"
```

---

## Downloadable Files Allow-List & Security

Only non-patient-level JSON/Markdown/aggregate-CSV reports and 14 PNG figures under `results/reports/` and `results/figures/` are exposed via `GET /api/files/{file_id}`:
- **Excluded strictly**: `data/raw/*`, `*.npz`, patient-level clinical tables (`clinical_4omics.csv`, `clinical_3omics.csv`, `clinical_cluster_profiles.csv`), and `cluster_assignments_4omics.csv` (patient-level cluster IDs are exposed solely through paginated `GET /api/clusters/assignments`).
- **Path Traversal Guard**: `..`, `/`, `\`, and non-allow-listed directories are blocked with HTTP `403`, unknown IDs return HTTP `404`, and no internal absolute filesystem paths are returned in error or metadata payloads.

---

## Memory-Conscious Design (8 GB RAM)

The backend reads only lightweight JSON reports (`3 KB – 370 KB`) and the `14 KB` `cluster_assignments_4omics.csv` via `mtime_ns`-keyed `lru_cache`, avoiding `HumanMethylation450.gz` (`783 MB`), `HiSeqV2.gz` (`64 MB`), `cohort_4omics.npz` (`12.3 MB`), and `cohort_3omics.npz` (`7.0 MB`) at startup and per request.
