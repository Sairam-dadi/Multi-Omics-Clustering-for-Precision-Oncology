"""Isolated service for the experimental Four-Input Patient Molecular Group Predictor.

Reads strictly from precomputed aggregate feasibility audit metadata
(`backend/app/artifacts/four_input_feasibility_audit.json`) and an exported pure-JSON
Random Forest 4-scalar surrogate artifact (`backend/app/artifacts/four_input_surrogate_model.json`)
with zero heavy ML/scientific library imports and zero patient-level training data exposure.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.config import PRIMARY_PARTITION_LABEL, RESEARCH_DISCLAIMER
from backend.app.data_loader import ReportDataError

DEFAULT_AUDIT_ARTIFACT_PATH = (
    Path(__file__).resolve().parents[1] / "artifacts" / "four_input_feasibility_audit.json"
)
DEFAULT_SURROGATE_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "artifacts" / "four_input_surrogate_model.json"
)


@lru_cache(maxsize=8)
def _load_json_cached(path_str: str, mtime_ns: int, label: str) -> Dict[str, Any]:
    del mtime_ns
    path = Path(path_str)
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ReportDataError(
            f"Malformed JSON in {label} artifact.",
            status_code=500,
        ) from exc
    except OSError as exc:
        raise ReportDataError(
            f"{label} artifact could not be read.",
            status_code=503,
        ) from exc

    if not isinstance(data, dict):
        raise ReportDataError(
            f"Unexpected JSON format in {label} artifact.",
            status_code=500,
        )
    return data


def _predict_rf_pure(trees: List[List[List[Any]]], features: Tuple[float, float, float, float]) -> List[float]:
    """Evaluate exported RandomForestClassifier trees in pure Python without NumPy/scikit-learn."""
    if not trees:
        raise ReportDataError("Surrogate model contains zero decision trees.", status_code=500)

    acc = [0.0, 0.0, 0.0, 0.0]
    for nodes in trees:
        idx = 0
        while True:
            node = nodes[idx]
            if node[0] == -1:
                acc[0] += float(node[1])
                acc[1] += float(node[2])
                acc[2] += float(node[3])
                acc[3] += float(node[4])
                break
            feat_idx, threshold, left_idx, right_idx = node
            idx = int(left_idx) if features[int(feat_idx)] <= float(threshold) else int(right_idx)

    total = sum(acc)
    if total <= 0.0:
        raise ReportDataError("Surrogate model produced invalid zero probability sum.", status_code=500)
    return [val / total for val in acc]


def _percentages_summing_to_100(probs: List[float]) -> List[float]:
    """Convert normalized probabilities [0..1] to 2-decimal percentages summing cleanly to 100.00."""
    raw_bps = [p * 10000.0 for p in probs]
    floored = [int(math.floor(x)) for x in raw_bps]
    remainder = 10000 - sum(floored)
    order = sorted(range(len(raw_bps)), key=lambda i: (raw_bps[i] - floored[i]), reverse=True)
    for idx in order[:remainder]:
        floored[idx] += 1
    return [round(val / 100.0, 2) for val in floored]


class PatientPredictorService:
    """Stateless, memory-safe service exposing feasibility audit and experimental surrogate inference."""

    def __init__(
        self,
        artifact_path: Optional[Path] = None,
        surrogate_model_path: Optional[Path] = None,
    ) -> None:
        self.artifact_path = (artifact_path or DEFAULT_AUDIT_ARTIFACT_PATH).resolve()
        self.surrogate_model_path = (surrogate_model_path or DEFAULT_SURROGATE_MODEL_PATH).resolve()

    def _load_audit(self) -> Dict[str, Any]:
        if not self.artifact_path.is_file():
            raise ReportDataError(
                "Experimental predictor feasibility audit artifact is not available.",
                status_code=503,
            )
        stat = self.artifact_path.stat()
        return _load_json_cached(str(self.artifact_path), stat.st_mtime_ns, "experimental predictor feasibility")

    def _load_surrogate_model(self) -> Dict[str, Any]:
        if not self.surrogate_model_path.is_file():
            raise ReportDataError(
                "Experimental predictor surrogate model artifact is not available.",
                status_code=503,
            )
        stat = self.surrogate_model_path.stat()
        return _load_json_cached(str(self.surrogate_model_path), stat.st_mtime_ns, "surrogate model")

    def get_metadata(self) -> Dict[str, Any]:
        """Return validated four-input definitions, training ranges, benchmarks, and active surrogate summary."""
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

        enabled = bool(verdict.get("prediction_enabled", False))
        surrogate_summary: Optional[Dict[str, Any]] = None
        demo_presets: List[Dict[str, Any]] = []
        if enabled and self.surrogate_model_path.is_file():
            surrogate = self._load_surrogate_model()
            surrogate_summary = {
                "model_name": surrogate.get("model_name", "Experimental Random Forest 4-Scalar Surrogate"),
                "algorithm": surrogate.get("algorithm", ""),
                "representation": surrogate.get("representation", "median_z"),
                "validation_metrics": surrogate.get("validation_metrics", {}),
            }
            demo_presets = list(surrogate.get("demo_presets", []))

        return {
            "research_status": RESEARCH_DISCLAIMER,
            "target_partition": "cnv_weighted",
            "target_partition_label": PRIMARY_PARTITION_LABEL,
            "prediction_enabled": enabled,
            "is_scientifically_defensible": bool(verdict.get("is_scientifically_defensible", False)),
            "reproduces_original_7500_feature_model": bool(
                verdict.get("reproduces_original_7500_feature_model", False)
            ),
            "decision_summary": str(verdict.get("decision_summary", "")),
            "scientific_findings": list(verdict.get("scientific_findings", [])),
            "cohort_summary": audit.get("cohort_summary", {}),
            "inputs": ordered_inputs,
            "surrogate_model": surrogate_summary,
            "demo_presets": demo_presets,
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
        """Validate submitted scalars strictly and run pure-Python surrogate classification if enabled."""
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
        if not enabled:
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
                    "message": "Prediction is currently disabled.",
                    "explanation": str(verdict.get("decision_summary", "")),
                    "probabilities": {},
                    "probability_percentages": {},
                    "group_probabilities": [],
                    "top_probability": None,
                    "top_probability_pct": None,
                    "second_best_group": None,
                    "probability_margin": None,
                    "probability_margin_pct": None,
                    "confidence_level": None,
                    "low_confidence_warning": True,
                    "ambiguity_warning": "Prediction output is disabled.",
                    "confidence_note": "No group assignment was computed.",
                    "validation_summary": {},
                    "limitations": list(audit.get("limitations", [])),
                },
            }

        surrogate = self._load_surrogate_model()
        trees = surrogate.get("trees")
        if not isinstance(trees, list):
            raise ReportDataError("Surrogate model artifact is missing decision trees.", status_code=500)

        group_names: List[str] = list(surrogate.get("group_names", ["Group 1", "Group 2", "Group 3", "Group 4"]))
        cluster_labels: List[str] = list(
            surrogate.get("original_cluster_labels", ["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4"])
        )

        features = (float(rna), float(mirna), float(methylation), float(cnv))
        probs = _predict_rf_pure(trees, features)
        pcts = _percentages_summing_to_100(probs)

        ranked_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        top_idx = ranked_indices[0]
        second_idx = ranked_indices[1]

        top_prob = float(probs[top_idx])
        second_prob = float(probs[second_idx])
        margin = max(0.0, top_prob - second_prob)

        top_pct = pcts[top_idx]
        second_pct = pcts[second_idx]
        margin_pct = round(max(0.0, top_pct - second_pct), 2)

        assigned_group = group_names[top_idx]
        original_cluster_label = cluster_labels[top_idx]
        second_group = group_names[second_idx]

        if top_prob >= 0.55 and margin >= 0.15:
            confidence_level = "High Confidence"
            low_confidence_warning = False
            ambiguity_warning = None
        elif top_prob >= 0.45 and margin >= 0.10:
            confidence_level = "Moderate Confidence"
            low_confidence_warning = True
            ambiguity_warning = (
                f"Borderline surrogate assignment: {assigned_group} leads {second_group} by a {margin_pct:.1f}% "
                f"margin ({top_pct:.1f}% vs {second_pct:.1f}%). Treat as ambiguous because four global "
                "medians lose orthogonal gene-module structure, especially between Group 2 and Group 4."
            )
        else:
            confidence_level = "Low Confidence"
            low_confidence_warning = True
            ambiguity_warning = (
                f"Ambiguous boundary: top probability is only {top_pct:.1f}% ({assigned_group}) with a narrow "
                f"{margin_pct:.1f}% margin over {second_group} ({second_pct:.1f}%). Four scalar inputs cannot "
                "reliably separate overlapping molecular profiles here."
            )

        val_metrics = surrogate.get("validation_metrics", {})
        cv_full = val_metrics.get("cv5_oof_full_cohort", {})
        test_20 = val_metrics.get("held_out_test_20pct", {})
        conf_cal = val_metrics.get("confidence_calibration", {})
        per_class = cv_full.get("per_class", {})

        group_probabilities = [
            {
                "group": group_names[i],
                "original_cluster_label": cluster_labels[i],
                "probability": round(probs[i], 4),
                "percentage": pcts[i],
            }
            for i in range(len(group_names))
        ]

        return {
            "validation_failed": False,
            "result": {
                "research_status": RESEARCH_DISCLAIMER,
                "prediction_available": True,
                "prediction_status": "experimental_surrogate_predicted",
                "assigned_group": assigned_group,
                "original_cluster_label": original_cluster_label,
                "submitted_values": {k: round(float(v), 6) for k, v in submitted.items()},
                "model_name": str(surrogate.get("model_name", "Experimental Random Forest 4-Scalar Surrogate")),
                "prediction_method": (
                    "Pure-Python ensemble averaging across 200 exported RandomForest_Balanced decision trees "
                    "(max_depth=6) trained on TCGA-BRCA N=612 median_z cohort summaries."
                ),
                "message": (
                    f"Experimental 4-scalar surrogate classified these inputs as {assigned_group} "
                    f"(corresponding to {original_cluster_label} in the primary TCGA-BRCA partition) with "
                    f"{top_pct:.2f}% ensemble vote share ({confidence_level})."
                ),
                "explanation": (
                    "This assignment comes from an experimental 4-feature surrogate model rather than the original "
                    "7,500-feature Joint PCA K-Means (k=4) clustering model. Cross-validated surrogate accuracy across "
                    "all 612 samples is 62.58% (63.46% balanced accuracy; Group 4 recall 43.1%), rising to 80.71% in "
                    "5-fold OOF evaluation for predictions meeting P >= 55% and margin >= 15% (55.1% coverage)."
                ),
                "probabilities": {group_names[i]: round(probs[i], 6) for i in range(len(group_names))},
                "probability_percentages": {group_names[i]: pcts[i] for i in range(len(group_names))},
                "group_probabilities": group_probabilities,
                "top_probability": round(top_prob, 6),
                "top_probability_pct": top_pct,
                "second_best_group": second_group,
                "probability_margin": round(margin, 6),
                "probability_margin_pct": margin_pct,
                "confidence_level": confidence_level,
                "low_confidence_warning": low_confidence_warning,
                "ambiguity_warning": ambiguity_warning,
                "confidence_note": (
                    "Confidence percentages measure Random Forest tree-vote distribution in 4-scalar surrogate space "
                    "only; high vote agreement does not guarantee biological or clinical correctness."
                ),
                "validation_summary": {
                    "cv5_accuracy": cv_full.get("accuracy"),
                    "cv5_balanced_accuracy": cv_full.get("balanced_accuracy"),
                    "cv5_macro_f1": cv_full.get("macro_f1"),
                    "held_out_test_accuracy": test_20.get("accuracy"),
                    "held_out_test_balanced_accuracy": test_20.get("balanced_accuracy"),
                    "group1_cv5_recall": per_class.get("Group 1", {}).get("recall"),
                    "group2_cv5_recall": per_class.get("Group 2", {}).get("recall"),
                    "group3_cv5_recall": per_class.get("Group 3", {}).get("recall"),
                    "group4_cv5_recall": per_class.get("Group 4", {}).get("recall"),
                    "high_confidence_cv5_accuracy": conf_cal.get("high_confidence_oof_accuracy"),
                    "high_confidence_cv5_coverage": conf_cal.get("high_confidence_oof_coverage"),
                    "majority_baseline_accuracy": audit.get("majority_baseline", {})
                    .get("cv5_oof_full_cohort", {})
                    .get("accuracy"),
                },
                "limitations": list(audit.get("limitations", [])),
            },
        }
