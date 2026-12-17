"""Isolated router and schemas for the experimental Four-Input Patient Molecular Group Predictor."""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Coroutine, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.services.patient_predictor_service import PatientPredictorService


def _reject_nonfinite_constant(constant: str) -> None:
    raise ValueError(f"Non-finite JSON constant '{constant}' is not permitted.")


class StrictFiniteJsonRoute(APIRoute):
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity) with HTTP 422 cleanly."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> Response:
            if request.method == "POST":
                raw_body = await request.body()
                if raw_body:
                    try:
                        json.loads(raw_body.decode("utf-8"), parse_constant=_reject_nonfinite_constant)
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                        return JSONResponse(
                            status_code=422,
                            content={
                                "detail": {
                                    "message": f"Invalid JSON request body: {exc}",
                                    "field_errors": {},
                                }
                            },
                        )
            return await original_route_handler(request)

        return custom_route_handler


router = APIRouter(
    prefix="/api/patient-predictor",
    tags=["Patient Predictor (Experimental)"],
    route_class=StrictFiniteJsonRoute,
)


class PatientPredictorRequest(BaseModel):
    """Strictly validated four-scalar numerical input schema."""

    model_config = ConfigDict(extra="forbid")

    rna: float = Field(..., description="RNA Value (cohort z-score median across 2,000 selected genes)")
    mirna: float = Field(..., description="miRNA Value (cohort z-score median across 500 selected miRNAs)")
    methylation: float = Field(..., description="Methylation Value (cohort z-score median across 3,000 CpG probes)")
    cnv: float = Field(..., description="CNV Value (cohort z-score median across 2,000 GISTIC2 genes)")

    @field_validator("rna", "mirna", "methylation", "cnv", mode="before")
    @classmethod
    def _reject_non_finite_and_booleans(cls, value: Any) -> float:
        if value is None or isinstance(value, bool):
            raise ValueError("Value must be a finite numerical entry.")
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("Value cannot be empty.")
            try:
                numeric = float(stripped)
            except ValueError as exc:
                raise ValueError("Value must be a valid finite number.") from exc
        elif isinstance(value, (int, float)):
            numeric = float(value)
        else:
            raise ValueError("Value must be a valid finite number.")

        if not math.isfinite(numeric):
            raise ValueError("NaN and Infinity values are not permitted.")
        return numeric


class PredictorInputDefinition(BaseModel):
    key: str
    label: str
    modality: str
    selected_features_in_original_model: int
    unit: str
    scale_explanation: str
    permitted_min: float
    permitted_max: float
    cohort_iqr: List[float]
    cohort_median: float
    placeholder: str
    negative_values_note: str


class GroupProbabilityItem(BaseModel):
    group: str
    original_cluster_label: str
    probability: float
    percentage: float


class PredictorDemoPreset(BaseModel):
    id: str
    label: str
    intended_group: str
    original_cluster_label: str
    values: Dict[str, float]
    verified_exported_prediction: str
    verified_oof_cv_correct: bool
    source_note: str


class PatientPredictorMetadataResponse(BaseModel):
    research_status: str
    target_partition: str
    target_partition_label: str
    prediction_enabled: bool
    is_scientifically_defensible: bool
    reproduces_original_7500_feature_model: bool = False
    decision_summary: str
    scientific_findings: List[str]
    cohort_summary: Dict[str, Any]
    inputs: List[PredictorInputDefinition]
    surrogate_model: Optional[Dict[str, Any]] = None
    demo_presets: List[PredictorDemoPreset] = []
    majority_baseline: Dict[str, Any]
    aggregate_benchmarks: Dict[str, Any]
    pc1_theoretical_upper_bound: Dict[str, Any]
    limitations: List[str]


class PatientPredictorResponse(BaseModel):
    research_status: str
    prediction_available: bool
    prediction_status: str
    assigned_group: Optional[str] = None
    original_cluster_label: Optional[str] = None
    submitted_values: Dict[str, float]
    model_name: str
    prediction_method: str
    message: str
    explanation: str
    probabilities: Dict[str, float] = {}
    probability_percentages: Dict[str, float] = {}
    group_probabilities: List[GroupProbabilityItem] = []
    top_probability: Optional[float] = None
    top_probability_pct: Optional[float] = None
    second_best_group: Optional[str] = None
    probability_margin: Optional[float] = None
    probability_margin_pct: Optional[float] = None
    confidence_level: Optional[str] = None
    low_confidence_warning: bool = False
    ambiguity_warning: Optional[str] = None
    confidence_note: str = ""
    validation_summary: Dict[str, Optional[float]]
    limitations: List[str]


def get_patient_predictor_service() -> PatientPredictorService:
    """Dependency provider for isolated PatientPredictorService."""
    return PatientPredictorService()


@router.get(
    "/metadata",
    response_model=PatientPredictorMetadataResponse,
    summary="Retrieve four-input definitions, training bounds, and Phase 2 feasibility evaluation metrics",
)
def get_predictor_metadata(
    service: PatientPredictorService = Depends(get_patient_predictor_service),
) -> PatientPredictorMetadataResponse:
    return PatientPredictorMetadataResponse(**service.get_metadata())


@router.post(
    "/predict",
    response_model=PatientPredictorResponse,
    summary="Validate four modality inputs and return prediction or scientific gating notice",
)
def predict_molecular_group(
    payload: PatientPredictorRequest,
    service: PatientPredictorService = Depends(get_patient_predictor_service),
) -> PatientPredictorResponse:
    outcome = service.evaluate_prediction_request(
        rna=payload.rna,
        mirna=payload.mirna,
        methylation=payload.methylation,
        cnv=payload.cnv,
    )
    if outcome.get("validation_failed"):
        raise HTTPException(
            status_code=422,
            detail={
                "message": "One or more entered values fall outside permitted TCGA-BRCA cohort bounds.",
                "field_errors": outcome["field_errors"],
            },
        )
    return PatientPredictorResponse(**outcome["result"])
