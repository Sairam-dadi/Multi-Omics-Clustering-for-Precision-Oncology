"""Isolated service for the experimental Four-Input Patient Molecular Group Predictor.

Reads strictly from precomputed aggregate feasibility audit metadata
(`backend/app/artifacts/four_input_feasibility_audit.json`) with zero heavy ML/scientific
library imports and zero patient-level training data exposure.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.config import PRIMARY_PARTITION_LABEL, RESEARCH_DISCLAIMER
from backend.app.data_loader import ReportDataError

DEFAULT_AUDIT_ARTIFACT_PATH = (
    Path(__file__).resolve().parents[1] / "artifacts" / "four_input_feasibility_audit.json"
)


@lru_cache(maxsize=4)
def _load_audit_json_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    del mtime_ns
    path = Path(path_str)
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ReportDataError(
            "Malformed JSON in experimental predictor feasibility artifact.",
            status_code=500,
        ) from exc
    except OSError as exc:
        raise ReportDataError(
            "Experimental predictor feasibility artifact could not be read.",
            status_code=503,
        ) from exc

    if not isinstance(data, dict):
        raise ReportDataError(
            "Unexpected JSON format in experimental predictor feasibility artifact.",
            status_code=500,
        )
    return data


class PatientPredictorService:
    """Stateless, memory-safe service exposing feasibility audit and gated prediction endpoint."""

    def __init__(self, artifact_path: Optional[Path] = None) -> None:
        self.artifact_path = (artifact_path or DEFAULT_AUDIT_ARTIFACT_PATH).resolve()

    def _load_audit(self) -> Dict[str, Any]:
        if not self.artifact_path.is_file():
            raise ReportDataError(
                "Experimental predictor feasibility audit artifact is not available.",
                status_code=503,
            )
        stat = self.artifact_path.stat()
        return _load_audit_json_cached(str(self.artifact_path), stat.st_mtime_ns)

    def get_metadata(self) -> Dict[str, Any]:
        """Return validated four-input definitions, training ranges, benchmarks, and gating status."""
        audit = self._load_audit()
        verdict = audit.get("defensibility_verdict", {})
        input_defs = audit.get("input_definitions", {})

        ordered_inputs: List[Dict[str, Any]] = []
        for key in ("rna", "mirna", "methylation", "cnv"):
            spec = input_defs.get(key)
            if not isinstance(spec, dict):
                raise ReportDataError(
                    f"Missing input definition '{key}' in predictor audit artifact.",
                    status_code=500,
                )
            ordered_inputs.append(
                {
                    "key": key,
                    "label": spec["label"],
                    "modality": spec["modality"],
                    "selected_features_in_original_model": spec["selected_features_in_original_model"],
                    "unit": spec["unit"],
                    "scale_explanation": spec["scale_explanation"],
                    "permitted_min": spec["observed_min"],
                    "permitted_max": spec["observed_max"],
                    "cohort_iqr": spec["cohort_iqr"],
                    "cohort_median": spec["cohort_median"],
                    "placeholder": str(spec["cohort_median"]),
                    "negative_values_note": (
                        "Negative cohort z-score values are valid only down to the observed TCGA-BRCA "
                        f"training minimum ({spec['observed_min']}); values below {spec['observed_min']} "
                        f"or above {spec['observed_max']} are rejected."
                    ),
                }
            )

        return {
            "research_status": RESEARCH_DISCLAIMER,
            "target_partition": "cnv_weighted",
            "target_partition_label": PRIMARY_PARTITION_LABEL,
            "prediction_enabled": bool(verdict.get("prediction_enabled", False)),
            "is_scientifically_defensible": bool(verdict.get("is_scientifically_defensible", False)),
            "decision_summary": str(verdict.get("decision_summary", "")),
            "scientific_findings": list(verdict.get("scientific_findings", [])),
            "cohort_summary": audit.get("cohort_summary", {}),
            "inputs": ordered_inputs,
            "majority_baseline": audit.get("majority_baseline", {}),
            "aggregate_benchmarks": {
                "median_z": audit.get("aggregate_benchmarks", {}).get("median_z", {}),
                "mean_z": audit.get("aggregate_benchmarks", {}).get("mean_z", {}),
            },
            "pc1_theoretical_upper_bound": audit.get("pc1_theoretical_upper_bound", {}),
            "limitations": list(audit.get("limitations", [])),
        }

    def evaluate_prediction_request(
        self,
        rna: float,
        mirna: float,
        methylation: float,
        cnv: float,
    ) -> Dict[str, Any]:
        """Validate submitted scalars strictly and apply scientific defensibility gate without guessing."""
        audit = self._load_audit()
        input_defs = audit.get("input_definitions", {})
        submitted = {
            "rna": rna,
            "mirna": mirna,
            "methylation": methylation,
            "cnv": cnv,
        }

        field_errors: Dict[str, str] = {}
        for key, raw_val in submitted.items():
            spec = input_defs.get(key)
            if not isinstance(spec, dict):
                raise ReportDataError(
                    f"Missing bounds specification for '{key}'.",
                    status_code=500,
                )
            if not math.isfinite(raw_val):
                field_errors[key] = f"{spec['label']} must be a finite number (NaN and Infinity are not permitted)."
                continue
            lo = float(spec["observed_min"])
            hi = float(spec["observed_max"])
            if raw_val < lo or raw_val > hi:
                field_errors[key] = (
                    f"{spec['label']} ({raw_val}) is outside the observed TCGA-BRCA cohort range [{lo}, {hi}]."
                )

        if field_errors:
            return {
                "validation_failed": True,
                "field_errors": field_errors,
            }

        verdict = audit.get("defensibility_verdict", {})
        enabled = bool(verdict.get("prediction_enabled", False))
        defensible = bool(verdict.get("is_scientifically_defensible", False))

        # Per scientific integrity policy: never emit a guessed Group 1-4 assignment when
        # the audited four-scalar surrogate fails defensibility criteria.
        if not enabled or not defensible:
            med_gb = (
                audit.get("aggregate_benchmarks", {})
                .get("median_z", {})
                .get("GradientBoosting", {})
                .get("cv5_oof_full_cohort", {})
            )
            med_svc = (
                audit.get("aggregate_benchmarks", {})
                .get("median_z", {})
                .get("SVC_RBF_Balanced", {})
                .get("cv5_oof_full_cohort", {})
            )
            return {
                "validation_failed": False,
                "result": {
                    "research_status": RESEARCH_DISCLAIMER,
                    "prediction_available": False,
                    "prediction_status": "disabled_insufficient_scientific_validity",
                    "assigned_group": None,
                    "original_cluster_label": None,
                    "submitted_values": {k: round(float(v), 6) for k, v in submitted.items()},
                    "model_name": "Evaluated 4-Scalar Surrogate Feasibility Gate (No Unvalidated Assignment Returned)",
                    "prediction_method": "Blocked after Phase 2 stratified evaluation (median_z & PC1 feasibility checks)",
                    "message": (
                        "All four inputs passed numerical and cohort-range validation, but no molecular group "
                        "assignment is returned because the four-scalar surrogate cannot reliably reproduce the "
                        "original 7,500-feature Joint PCA K-Means (k=4) clustering across all four groups."
                    ),
                    "explanation": (
                        "Compressing 7,500 standardized features (102 modality PCs reduced to 25 CNV-weighted Joint PCs) "
                        "into four modality medians yields Group 4 recall of only 33.9%-41.5% (5-fold CV) and frequently "
                        "confuses Group 4 with Group 2. Modality PC1 scores cannot be computed manually without the full "
                        "7,500-feature profile. Therefore, this tool refuses to output a guessed group label."
                    ),
                    "validation_summary": {
                        "majority_baseline_accuracy": audit.get("majority_baseline", {})
                        .get("cv5_oof_full_cohort", {})
                        .get("accuracy"),
                        "median_z_gradient_boosting_cv5_accuracy": med_gb.get("accuracy"),
                        "median_z_gradient_boosting_group4_recall": med_gb.get("per_class", {})
                        .get("Group 4", {})
                        .get("recall"),
                        "median_z_svc_balanced_cv5_balanced_accuracy": med_svc.get("balanced_accuracy"),
                        "median_z_svc_balanced_group4_recall": med_svc.get("per_class", {})
                        .get("Group 4", {})
                        .get("recall"),
                    },
                    "limitations": list(audit.get("limitations", [])),
                },
            }

        raise ReportDataError(
            "Enabled surrogate model execution artifact is not configured.",
            status_code=501,
        )
