"""Comprehensive integration tests for the TCGA-BRCA Multi-Omics FastAPI backend."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict

import pytest
from fastapi.testclient import TestClient

from backend.app.config import PRIMARY_PARTITION_LABEL, Settings, get_settings
from backend.app.main import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["all_required_files_available"] is True
    assert "validation_report" in data["required_files"]
    assert "cluster_assignments_csv" in data["required_files"]
    assert "exploratory research" in data["research_notice"].lower()


def test_swagger_docs_and_openapi(client: TestClient) -> None:
    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    assert "Swagger UI" in docs_resp.text
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    paths = openapi_resp.json()["paths"]
    assert "/api/clusters/summary" in paths
    assert "/api/survival/cox" in paths
    assert "/api/files/{file_id}" in paths or "/api/files/{file_id:path}" in paths


def test_metadata_cohort_sizes_and_modalities(client: TestClient) -> None:
    resp = client.get("/api/metadata")
    assert resp.status_code == 200
    data = resp.json()
    assert data["omics_modalities"] == ["RNA", "miRNA", "Methylation", "CNV"]
    assert data["cohort_sizes"]["four_omics_primary"] == 612
    assert data["cohort_sizes"]["three_omics_comparison"] == 741
    assert data["cohort_sizes"]["survival_evaluable"] == 611
    assert data["cohort_sizes"]["observed_death_events"] == 79
    assert data["primary_partition_label"] == PRIMARY_PARTITION_LABEL
    selected_map: Dict[str, int] = {
        m["modality"]: m["selected_features"] for m in data["selected_features"]
    }
    assert selected_map == {"RNA": 2000, "miRNA": 500, "Methylation": 3000, "CNV": 2000}


def test_cluster_summary_both_partitions_and_exact_sizes(client: TestClient) -> None:
    # Primary CNV-weighted
    resp_cnv = client.get("/api/clusters/summary?partition=cnv_weighted")
    assert resp_cnv.status_code == 200
    d_cnv = resp_cnv.json()
    assert d_cnv["partition"] == "cnv_weighted"
    assert d_cnv["partition_label"] == PRIMARY_PARTITION_LABEL
    assert d_cnv["total_patients"] == 612
    sizes_cnv = [item["size"] for item in d_cnv["cluster_sizes"]]
    assert sizes_cnv == [101, 243, 138, 130]
    assert d_cnv["limitations"]

    # Sensitivity Equal-variance
    resp_eq = client.get("/api/clusters/summary?partition=equal_variance")
    assert resp_eq.status_code == 200
    d_eq = resp_eq.json()
    assert d_eq["partition"] == "equal_variance"
    assert d_eq["total_patients"] == 612
    sizes_eq = [item["size"] for item in d_eq["cluster_sizes"]]
    assert sizes_eq == [111, 176, 158, 167]
    assert d_eq["limitations"]


def test_cluster_assignments_pagination_and_missing_equal_var_404(client: TestClient) -> None:
    resp_p1 = client.get("/api/clusters/assignments?partition=cnv_weighted&limit=50&offset=0")
    assert resp_p1.status_code == 200
    d1 = resp_p1.json()
    assert d1["partition_label"] == PRIMARY_PARTITION_LABEL
    assert d1["pagination"] == {
        "limit": 50,
        "offset": 0,
        "total": 612,
        "returned": 50,
        "has_next": True,
        "has_previous": False,
    }
    assert len(d1["assignments"]) == 50
    first_keys = set(d1["assignments"][0].keys())
    assert first_keys == {"patient_id", "cluster_index", "cluster_label"}
    assert d1["limitations"]

    # Last page check
    resp_last = client.get("/api/clusters/assignments?partition=cnv_weighted&limit=50&offset=600")
    assert resp_last.status_code == 200
    d_last = resp_last.json()
    assert d_last["pagination"]["returned"] == 12
    assert d_last["pagination"]["has_next"] is False
    assert d_last["pagination"]["has_previous"] is True

    # Equal-variance assignments are NOT stored -> must return 404 without recomputing
    resp_eq = client.get("/api/clusters/assignments?partition=equal_variance")
    assert resp_eq.status_code == 404
    assert "not stored" in resp_eq.json()["detail"].lower()


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/clusters/summary",
        "/api/clusters/assignments",
        "/api/survival/summary",
        "/api/survival/cox",
        "/api/clinical/associations",
        "/api/markers/summary",
        "/api/validation/summary",
    ],
)
def test_invalid_partition_rejected_422(client: TestClient, endpoint: str) -> None:
    resp = client.get(f"{endpoint}?partition=invalid_mode")
    assert resp.status_code == 422


def test_survival_summary_both_partitions(client: TestClient) -> None:
    # CNV-weighted primary
    r_cnv = client.get("/api/survival/summary?partition=cnv_weighted")
    assert r_cnv.status_code == 200
    d_cnv = r_cnv.json()
    assert d_cnv["partition_label"] == PRIMARY_PARTITION_LABEL
    assert d_cnv["n_total_cohort"] == 612
    assert d_cnv["n_included_analysis"] == 611
    assert d_cnv["n_excluded_missing"] == 1
    assert d_cnv["zero_days_patients_count"] == 7
    assert d_cnv["rmst_horizon_days"] == pytest.approx(1826.25)
    assert d_cnv["min_at_risk_truncation_threshold"] == 10
    assert d_cnv["overall_cohort"]["rmst_5year"]["rmst_days"] == pytest.approx(1668.73, abs=0.05)
    assert d_cnv["logrank_testing"]["overall_multivariate_test"]["is_significant"] is False
    assert d_cnv["zero_day_sensitivity_available"] is True
    assert d_cnv["limitations"]

    # Equal-variance sensitivity
    r_eq = client.get("/api/survival/summary?partition=equal_variance")
    assert r_eq.status_code == 200
    d_eq = r_eq.json()
    assert d_eq["logrank_testing"]["overall_multivariate_test"]["test_statistic_chi2"] == pytest.approx(7.0066)
    assert d_eq["logrank_testing"]["overall_multivariate_test"]["is_significant"] is False
    assert d_eq["zero_day_sensitivity_available"] is False
    assert d_eq["limitations"]


def test_cox_models_both_partitions_and_reconciled_c_indices(client: TestClient) -> None:
    # CNV-weighted primary
    r_cnv = client.get("/api/survival/cox?partition=cnv_weighted")
    assert r_cnv.status_code == 200
    d_cnv = r_cnv.json()
    assert d_cnv["partition_label"] == PRIMARY_PARTITION_LABEL
    assert d_cnv["primary_model_stages_I_to_III"]["n_patients"] == 532
    assert d_cnv["primary_model_stages_I_to_III"]["n_events"] == 50
    assert d_cnv["primary_model_stages_I_to_III"]["n_fitted_coefficients"] == 6
    assert d_cnv["primary_model_stages_I_to_III"]["events_per_variable_epv"] == pytest.approx(8.33)
    assert d_cnv["primary_model_stages_I_to_III"]["concordance_index"] == pytest.approx(0.7436)
    assert d_cnv["sensitivity_model_other_unknown_merged"]["concordance_index"] == pytest.approx(0.7734)
    assert d_cnv["sensitivity_model_other_unknown_merged"]["events_per_variable_epv"] == pytest.approx(10.86)
    assert "0.0452" in d_cnv["ph_diagnostic_warning"]
    assert d_cnv["exclusion_accounting"]["primary_model_total_excluded"] == 80
    total_excl = sum(step["patients_excluded"] for step in d_cnv["sequential_exclusion_flow"])
    assert total_excl == 80
    assert d_cnv["limitations"]

    # Equal-variance sensitivity
    r_eq = client.get("/api/survival/cox?partition=equal_variance")
    assert r_eq.status_code == 200
    d_eq = r_eq.json()
    assert d_eq["primary_model_stages_I_to_III"]["concordance_index"] == pytest.approx(0.7658)
    assert d_eq["sensitivity_model_other_unknown_merged"]["concordance_index"] == pytest.approx(0.7928)
    assert d_eq["primary_model_stages_I_to_III"]["ph_global_summary"]["all_covariates_satisfy_ph"] is True
    assert d_eq["limitations"]


def test_clinical_associations_both_partitions(client: TestClient) -> None:
    r_cnv = client.get("/api/clinical/associations?partition=cnv_weighted")
    assert r_cnv.status_code == 200
    d_cnv = r_cnv.json()
    assert d_cnv["partition_label"] == PRIMARY_PARTITION_LABEL
    assert d_cnv["ajcc_stage_main_I_III"]["cramers_v"] == pytest.approx(0.1418)
    assert d_cnv["histology_collapsed"]["cramers_v"] == pytest.approx(0.2765)
    assert d_cnv["age_at_diagnosis"]["nonparametric_kruskal_wallis"]["is_significant"] is False
    assert d_cnv["limitations"]

    r_eq = client.get("/api/clinical/associations?partition=equal_variance")
    assert r_eq.status_code == 200
    d_eq = r_eq.json()
    assert d_eq["ajcc_stage_main_I_III"]["cramers_v"] == pytest.approx(0.1338)
    assert d_eq["histology_collapsed"]["cramers_v"] == pytest.approx(0.3124)
    assert d_eq["age_at_diagnosis"]["nonparametric_kruskal_wallis"]["is_significant"] is True
    assert d_eq["limitations"]


def test_markers_summary_cnv_weighted_and_equal_var_404(client: TestClient) -> None:
    r_cnv = client.get("/api/markers/summary?partition=cnv_weighted")
    assert r_cnv.status_code == 200
    d_cnv = r_cnv.json()
    assert d_cnv["partition_label"] == PRIMARY_PARTITION_LABEL
    assert "circularity" in d_cnv["circularity_warning"].lower()
    assert d_cnv["modalities"]["RNA"]["subgroups"]["Cluster_1"]["n_abs_rank_biserial_ge_0_5"] == 652
    assert d_cnv["modalities"]["Methylation"]["subgroups"]["Cluster_1"]["n_abs_rank_biserial_ge_0_3"] == 1793
    assert d_cnv["limitations"]

    r_eq = client.get("/api/markers/summary?partition=equal_variance")
    assert r_eq.status_code == 404
    assert "not computed or stored" in r_eq.json()["detail"].lower()


def test_validation_summary_both_partitions(client: TestClient) -> None:
    r_cnv = client.get("/api/validation/summary?partition=cnv_weighted")
    assert r_cnv.status_code == 200
    d_cnv = r_cnv.json()
    assert d_cnv["partition_label"] == PRIMARY_PARTITION_LABEL
    assert len(d_cnv["algorithm_comparison_k4"]) == 8
    assert len(d_cnv["early_fusion_kmeans_k2_to_k8"]) == 7
    assert d_cnv["equal_variance_partition_comparison"]["hungarian_alignment"]["ari"] == pytest.approx(0.4018)
    assert "not independent" in d_cnv["pam50_like_comparison"]["important_notice"].lower()
    assert d_cnv["limitations"]

    r_eq = client.get("/api/validation/summary?partition=equal_variance")
    assert r_eq.status_code == 200
    d_eq = r_eq.json()
    assert d_eq["algorithm_comparison_k4"] is None
    assert d_eq["early_fusion_kmeans_k2_to_k8"] is None
    assert d_eq["consensus_comparable_stability_k4"] is None
    assert d_eq["unavailable_sections_note"] is not None
    assert d_eq["equal_variance_partition_comparison"]["hungarian_alignment"]["ari"] == pytest.approx(0.4018)
    assert d_eq["limitations"]


def test_files_listing_allowlist_download_and_security(client: TestClient) -> None:
    list_resp = client.get("/api/files")
    assert list_resp.status_code == 200
    data = list_resp.json()
    file_ids = {item["file_id"] for item in data["files"]}
    filenames = {item["filename"] for item in data["files"]}

    assert "validation_report" in file_ids
    assert "top20_candidate_markers_csv" in file_ids
    assert "fig_fusion_sensitivity_km_comparison" in file_ids
    # Patient-level clinical CSVs, cluster assignments CSV, and raw TCGA files must NEVER appear
    assert "cluster_assignments_4omics.csv" not in filenames
    assert "clinical_4omics.csv" not in filenames
    assert "clinical_3omics.csv" not in filenames
    assert "clinical_cluster_profiles.csv" not in filenames
    assert "HiSeqV2.gz" not in filenames

    # Approved download succeeds
    dl_csv = client.get("/api/files/top20_candidate_markers_csv")
    assert dl_csv.status_code == 200
    assert "rank_biserial_corr" in dl_csv.text

    dl_png = client.get("/api/files/fig_fusion_sensitivity_km_comparison")
    assert dl_png.status_code == 200
    assert dl_png.headers["content-type"].startswith("image/png")

    # Excluded / unknown file IDs rejected with 404
    for blocked in ("cluster_assignments_4omics", "clinical_4omics", "nonexistent_artifact"):
        bad = client.get(f"/api/files/{blocked}")
        assert bad.status_code == 404

    # Path traversal rejected with 403 (or 404 if client URL-normalizes dot segments)
    for traversal in ("..%2F..%2Fdata%2Fraw%2FHiSeqV2.gz", "..\\requirements.txt", "sub%2F..%2F..%2Fsecret"):
        trav_resp = client.get(f"/api/files/{traversal}")
        assert trav_resp.status_code == 403
        assert "D:\\" not in trav_resp.text and "C:\\" not in trav_resp.text

    norm_resp = client.get("/api/files/sub/../../secret")
    assert norm_resp.status_code in (403, 404)


def test_cors_headers_for_permitted_and_untrusted_origins(client: TestClient) -> None:
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        resp = client.get("/api/health", headers={"Origin": origin})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin

    untrusted = client.get("/api/health", headers={"Origin": "http://untrusted.example.com"})
    assert untrusted.status_code == 200
    assert untrusted.headers.get("access-control-allow-origin") is None


def test_missing_and_malformed_reports_handled_gracefully(tmp_path: Path) -> None:
    # Missing files environment
    missing_root = tmp_path / "missing_repo"
    (missing_root / "results" / "reports").mkdir(parents=True)
    (missing_root / "results" / "figures").mkdir(parents=True)
    (missing_root / "data" / "processed").mkdir(parents=True)

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(project_root=missing_root)
    try:
        with TestClient(app) as tc:
            h = tc.get("/api/health")
            assert h.status_code == 200
            assert h.json()["status"] == "degraded"
            assert h.json()["all_required_files_available"] is False

            m = tc.get("/api/metadata")
            assert m.status_code == 503
            assert "not available" in m.json()["detail"].lower()
            assert str(missing_root) not in m.text  # Internal path never leaked

            # Malformed JSON test
            bad_json = missing_root / "results" / "reports" / "candidate_markers_report.json"
            bad_json.write_text("{not-valid-json", encoding="utf-8")
            mk = tc.get("/api/markers/summary?partition=cnv_weighted")
            assert mk.status_code == 500
            assert "malformed json" in mk.json()["detail"].lower()
            assert str(missing_root) not in mk.text
    finally:
        app.dependency_overrides.clear()
        shutil.rmtree(missing_root, ignore_errors=True)
