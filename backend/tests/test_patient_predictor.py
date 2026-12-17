"""Isolated integration and validation tests for the experimental Patient Predictor API."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.routers.patient_predictor import get_patient_predictor_service
from backend.app.services.patient_predictor_service import PatientPredictorService


@pytest.fixture(scope="module")
def predictor_client() -> TestClient:
    app = create_app()
    with TestClient(app) as client:
        yield client


def test_metadata_endpoint_and_surrogate_transparency(predictor_client: TestClient) -> None:
    resp = predictor_client.get("/api/patient-predictor/metadata")
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction_enabled"] is True
    assert data["is_scientifically_defensible"] is False
    assert data["reproduces_original_7500_feature_model"] is False
    assert data["cohort_summary"]["n_samples"] == 612
    assert len(data["inputs"]) == 4
    assert [item["key"] for item in data["inputs"]] == ["rna", "mirna", "methylation", "cnv"]

    surrogate = data["surrogate_model"]
    assert surrogate is not None
    assert surrogate["model_name"] == "Experimental Random Forest 4-Scalar Surrogate"
    cv = surrogate["validation_metrics"]["cv5_oof_full_cohort"]
    assert cv["accuracy"] == pytest.approx(0.6258, abs=0.001)
    assert cv["balanced_accuracy"] == pytest.approx(0.6346, abs=0.001)
    conf_cal = surrogate["validation_metrics"]["confidence_calibration"]
    assert conf_cal["high_confidence_oof_accuracy"] == pytest.approx(0.8071, abs=0.001)
    assert conf_cal["high_confidence_oof_coverage"] == pytest.approx(0.5507, abs=0.001)

    presets = data["demo_presets"]
    assert len(presets) == 4
    assert [p["intended_group"] for p in presets] == ["Group 1", "Group 2", "Group 3", "Group 4"]

    # Ensure no patient barcodes or raw patient vectors leak
    text_blob = json.dumps(data)
    assert not re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", text_blob)
    assert data["limitations"]


def test_all_four_demonstration_presets_predict_intended_group(predictor_client: TestClient) -> None:
    meta = predictor_client.get("/api/patient-predictor/metadata").json()
    presets = meta["demo_presets"]
    assert len(presets) == 4

    for preset in presets:
        resp = predictor_client.post("/api/patient-predictor/predict", json=preset["values"])
        assert resp.status_code == 200
        body = resp.json()
        assert body["prediction_available"] is True
        assert body["assigned_group"] == preset["intended_group"]
        assert body["original_cluster_label"] == preset["original_cluster_label"]
        assert body["model_name"] == "Experimental Random Forest 4-Scalar Surrogate"

        # Probabilities & percentages sum cleanly and stay display-consistent
        assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
        assert sum(body["probability_percentages"].values()) == pytest.approx(100.0, abs=0.05)
        assert body["top_probability_pct"] == body["probability_percentages"][body["assigned_group"]]
        assert body["probability_margin"] >= 0.0
        assert body["confidence_level"] in ("High Confidence", "Moderate Confidence", "Low Confidence")
        assert body["limitations"]


def test_low_confidence_and_ambiguity_warning_triggered_near_boundary(predictor_client: TestClient) -> None:
    # Near overall cohort medians (mixed Group 2/4 boundary), surrogate emits ambiguity warning
    payload = {
        "rna": -0.1197,
        "mirna": -0.0827,
        "methylation": -0.0555,
        "cnv": -0.1319,
    }
    resp = predictor_client.post("/api/patient-predictor/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction_available"] is True
    assert body["assigned_group"] in ("Group 1", "Group 2", "Group 3", "Group 4")
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(body["probability_percentages"].values()) == pytest.approx(100.0, abs=0.05)
    assert body["low_confidence_warning"] is True
    assert body["confidence_level"] in ("Moderate Confidence", "Low Confidence")
    assert body["ambiguity_warning"] is not None
    assert "7,500-feature" in body["explanation"]


def test_pure_python_runtime_imports_exclude_heavy_ml_libraries(predictor_client: TestClient) -> None:
    # Verify running backend endpoint does not require importing numpy, scipy, or sklearn
    # Note: pytest test process may import sklearn elsewhere if a test file imported it; check backend modules
    service_file = Path("backend/app/services/patient_predictor_service.py").read_text(encoding="utf-8")
    router_file = Path("backend/app/routers/patient_predictor.py").read_text(encoding="utf-8")
    for forbidden in ("import numpy", "import scipy", "import sklearn", "from sklearn"):
        assert forbidden not in service_file
        assert forbidden not in router_file
    assert "four_input_surrogate_model.json" in service_file
    assert "randomforestclassifier" not in service_file.lower() or "exported" in service_file.lower()
    assert "fastapi" in sys.modules


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"rna": 0.0, "mirna": 0.0, "methylation": 0.0},
        {"rna": None, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": "", "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": "abc", "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": True, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": -5.0, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": 0.0, "mirna": 0.0, "methylation": -2.5, "cnv": 0.0},
        {"rna": 0.9, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": 0.0, "mirna": 1e9, "methylation": 0.0, "cnv": 0.0},
        {"rna": "NaN", "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": 0.0, "mirna": "Infinity", "methylation": 0.0, "cnv": 0.0},
        {"rna": 0.0, "mirna": 0.0, "methylation": "-Infinity", "cnv": 0.0},
    ],
)
def test_invalid_inputs_rejected_with_422(predictor_client: TestClient, bad_payload: dict) -> None:
    resp = predictor_client.post("/api/patient-predictor/predict", json=bad_payload)
    assert resp.status_code == 422


def test_raw_json_nan_and_infinity_rejected_with_422(predictor_client: TestClient) -> None:
    for literal in ("NaN", "Infinity", "-Infinity"):
        raw = f'{{"rna": {literal}, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0}}'.encode("utf-8")
        resp = predictor_client.post(
            "/api/patient-predictor/predict",
            content=raw,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422


def test_cors_allows_post_for_configured_origin_and_blocks_untrusted(predictor_client: TestClient) -> None:
    preflight = predictor_client.options(
        "/api/patient-predictor/predict",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    untrusted = predictor_client.get(
        "/api/patient-predictor/metadata",
        headers={"Origin": "http://untrusted.example.com"},
    )
    assert untrusted.headers.get("access-control-allow-origin") is None


def test_missing_or_malformed_artifacts_handled_safely(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing_audit.json"
    app = create_app()
    app.dependency_overrides[get_patient_predictor_service] = lambda: PatientPredictorService(
        artifact_path=missing_path,
        surrogate_model_path=tmp_path / "missing_model.json",
    )
    try:
        with TestClient(app) as tc:
            r_meta = tc.get("/api/patient-predictor/metadata")
            assert r_meta.status_code == 503
            assert str(tmp_path) not in r_meta.text

            bad_json = tmp_path / "bad_audit.json"
            bad_json.write_text("{invalid-json", encoding="utf-8")
            app.dependency_overrides[get_patient_predictor_service] = lambda: PatientPredictorService(
                artifact_path=bad_json,
                surrogate_model_path=tmp_path / "missing_model.json",
            )
            r_pred = tc.post(
                "/api/patient-predictor/predict",
                json={"rna": 0.0, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
            )
            assert r_pred.status_code == 500
            assert str(tmp_path) not in r_pred.text

            # Valid audit with prediction_enabled=True but missing surrogate model file -> 503
            valid_audit = Path("backend/app/artifacts/four_input_feasibility_audit.json").read_text(encoding="utf-8")
            good_audit = tmp_path / "good_audit.json"
            good_audit.write_text(valid_audit, encoding="utf-8")
            app.dependency_overrides[get_patient_predictor_service] = lambda: PatientPredictorService(
                artifact_path=good_audit,
                surrogate_model_path=tmp_path / "missing_model.json",
            )
            r_missing_model = tc.post(
                "/api/patient-predictor/predict",
                json={"rna": 0.0, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
            )
            assert r_missing_model.status_code == 503
            assert str(tmp_path) not in r_missing_model.text
    finally:
        app.dependency_overrides.clear()
        shutil.rmtree(tmp_path, ignore_errors=True)
