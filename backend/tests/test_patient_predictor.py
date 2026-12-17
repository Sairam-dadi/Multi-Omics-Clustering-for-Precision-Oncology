"""Isolated integration and validation tests for the experimental Patient Predictor API."""

from __future__ import annotations

import json
import re
import shutil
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


def test_metadata_endpoint_and_feasibility_disclosure(predictor_client: TestClient) -> None:
    resp = predictor_client.get("/api/patient-predictor/metadata")
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction_enabled"] is False
    assert data["is_scientifically_defensible"] is False
    assert data["cohort_summary"]["n_samples"] == 612
    assert len(data["inputs"]) == 4
    keys = [item["key"] for item in data["inputs"]]
    assert keys == ["rna", "mirna", "methylation", "cnv"]
    # Ensure no patient barcodes or raw patient vectors leak
    text_blob = json.dumps(data)
    assert not re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", text_blob)
    assert data["limitations"]


def test_valid_numerical_inputs_return_honest_non_assignment(predictor_client: TestClient) -> None:
    payload = {
        "rna": -0.1197,
        "mirna": -0.0827,
        "methylation": -0.0555,
        "cnv": -0.1319,
    }
    resp = predictor_client.post("/api/patient-predictor/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction_available"] is False
    assert body["assigned_group"] is None
    assert body["original_cluster_label"] is None
    assert body["submitted_values"]["rna"] == pytest.approx(-0.1197)
    assert "cannot reliably reproduce" in body["message"].lower()
    assert body["limitations"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Missing field
        {"rna": 0.0, "mirna": 0.0, "methylation": 0.0},
        # Empty / null field
        {"rna": None, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": "", "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        # Invalid text input
        {"rna": "abc", "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        # Boolean rejected
        {"rna": True, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        # Negative values outside observed TCGA-BRCA lower bounds
        {"rna": -5.0, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": 0.0, "mirna": 0.0, "methylation": -2.5, "cnv": 0.0},
        # Extremely large & above-range values
        {"rna": 0.9, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
        {"rna": 0.0, "mirna": 1e9, "methylation": 0.0, "cnv": 0.0},
        # String NaN / Infinity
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


def test_missing_or_malformed_audit_artifact_handled_safely(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing_audit.json"
    app = create_app()
    app.dependency_overrides[get_patient_predictor_service] = lambda: PatientPredictorService(
        artifact_path=missing_path
    )
    try:
        with TestClient(app) as tc:
            r_meta = tc.get("/api/patient-predictor/metadata")
            assert r_meta.status_code == 503
            assert str(tmp_path) not in r_meta.text

            bad_json = tmp_path / "bad_audit.json"
            bad_json.write_text("{invalid-json", encoding="utf-8")
            app.dependency_overrides[get_patient_predictor_service] = lambda: PatientPredictorService(
                artifact_path=bad_json
            )
            r_pred = tc.post(
                "/api/patient-predictor/predict",
                json={"rna": 0.0, "mirna": 0.0, "methylation": 0.0, "cnv": 0.0},
            )
            assert r_pred.status_code == 500
            assert str(tmp_path) not in r_pred.text
    finally:
        app.dependency_overrides.clear()
        shutil.rmtree(tmp_path, ignore_errors=True)
