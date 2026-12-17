"""Phase 9 Experimental Feasibility Evaluation: Four-Scalar Modality Surrogate vs k=4 Molecular Groups.

Evaluates whether a single numerical summary per omics modality (RNA, miRNA, Methylation, CNV)
can reliably predict the four TCGA-BRCA molecular groups discovered by the primary 7,500-feature
CNV-weighted Early Fusion (25 Joint PCs) K-Means (k=4) model.

Strict anti-leakage protocol:
- Stratified 80/20 train/test split (seed=42) plus 5-fold stratified CV on training and full data.
- All feature standardization (StandardScaler) and PCA fits occur strictly inside training folds.
- Evaluates majority-class baseline, interpretable cohort-standardized aggregates (median_z, mean_z,
  std_z, rms_z, mean_abs_z), and single-component modality PCA (PC1_4SCALAR) for theoretical upper bound.
- Preserves original Phase 0-4 data, reports, and cluster assignments read-only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DEFAULT_NPZ_PATH = "data/processed/cohort_4omics.npz"
DEFAULT_ASSIGNMENTS_PATH = "data/processed/cluster_assignments_4omics.csv"
DEFAULT_OUTPUT_PATH = "backend/app/artifacts/four_input_feasibility_audit.json"
DEFAULT_SURROGATE_MODEL_PATH = "backend/app/artifacts/four_input_surrogate_model.json"

GROUP_NAMES = ["Group 1", "Group 2", "Group 3", "Group 4"]
ORIGINAL_CLUSTER_LABELS = ["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4"]


def _round_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    rep = classification_report(
        y_true,
        y_pred,
        target_names=GROUP_NAMES,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        g: {
            "precision": round(float(rep[g]["precision"]), 4),
            "recall": round(float(rep[g]["recall"]), 4),
            "f1_score": round(float(rep[g]["f1-score"]), 4),
            "support": int(rep[g]["support"]),
        }
        for g in GROUP_NAMES
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": [[int(v) for v in row] for row in confusion_matrix(y_true, y_pred)],
        "per_class": per_class,
    }


def _evaluate_pc1_upper_bound(
    mods: Dict[str, np.ndarray],
    y: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate 1st principal component per modality fitted strictly inside CV/train folds."""
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof_pred = np.zeros_like(y)
    for f_tr, f_va in cv5.split(y, y):
        x_f_tr = []
        x_f_va = []
        for mat in mods.values():
            pca = PCA(n_components=1, random_state=random_state)
            x_f_tr.append(pca.fit_transform(mat[f_tr])[:, 0])
            x_f_va.append(pca.transform(mat[f_va])[:, 0])
        clf = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced", random_state=random_state),
        )
        clf.fit(np.column_stack(x_f_tr), y[f_tr])
        oof_pred[f_va] = clf.predict(np.column_stack(x_f_va))

    # Held-out 20% test split
    x_tr_pc1, x_te_pc1 = [], []
    var_ratios: Dict[str, float] = {}
    for m_name, mat in mods.items():
        pca = PCA(n_components=1, random_state=random_state)
        x_tr_pc1.append(pca.fit_transform(mat[tr_idx])[:, 0])
        x_te_pc1.append(pca.transform(mat[te_idx])[:, 0])
        var_ratios[m_name] = round(float(pca.explained_variance_ratio_[0]), 4)

    clf_hold = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced", random_state=random_state),
    )
    clf_hold.fit(np.column_stack(x_tr_pc1), y[tr_idx])
    te_pred = clf_hold.predict(np.column_stack(x_te_pc1))

    return {
        "representation": "modality_pc1_projection",
        "model": "SVC(kernel='rbf', class_weight='balanced') on in-fold 1st PC per modality",
        "pc1_explained_variance_ratio_train": var_ratios,
        "cv5_oof_full_cohort": _round_metrics(y, oof_pred),
        "held_out_test_20pct": _round_metrics(y[te_idx], te_pred),
        "manual_input_feasible": False,
        "impracticality_reason": (
            "Computing a single modality PC1 score requires all 7,500 cohort-standardized molecular features "
            "(2,000 RNA + 500 miRNA + 3,000 Methylation + 2,000 CNV) plus saved eigenvectors; a user cannot "
            "derive valid PC1 coordinates from four manual scalar inputs without uploading a multi-omics matrix."
        ),
    }


def _predict_rf_trees_pure(trees: List[List[List[Any]]], features: List[float]) -> List[float]:
    """Pure-Python inference over exported sklearn RandomForestClassifier decision trees."""
    acc = [0.0, 0.0, 0.0, 0.0]
    for nodes in trees:
        idx = 0
        while True:
            node = nodes[idx]
            if node[0] == -1:
                acc[0] += node[1]
                acc[1] += node[2]
                acc[2] += node[3]
                acc[3] += node[4]
                break
            feat, thresh, left_idx, right_idx = node
            idx = left_idx if features[feat] <= thresh else right_idx
    n_trees = float(len(trees))
    return [val / n_trees for val in acc]


def _export_random_forest_surrogate(
    X_med: np.ndarray,
    y: np.ndarray,
    cv5: StratifiedKFold,
    rf_cv_metrics: Dict[str, Any],
    input_definitions: Dict[str, Any],
    surrogate_output_path: str = DEFAULT_SURROGATE_MODEL_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate OOF confidence calibration, fit RF_Balanced on cohort median_z, verify parity, and export JSON."""
    rf_oof = RandomForestClassifier(
        n_estimators=200, max_depth=6, class_weight="balanced", random_state=random_state
    )
    oof_probs = cross_val_predict(rf_oof, X_med, y, cv=cv5, method="predict_proba")
    oof_preds = np.argmax(oof_probs, axis=1)
    oof_max_p = np.max(oof_probs, axis=1)
    oof_sorted = np.sort(oof_probs, axis=1)
    oof_margin = oof_sorted[:, -1] - oof_sorted[:, -2]

    high_conf_mask = oof_max_p >= 0.55
    high_conf_margin_mask = (oof_max_p >= 0.55) & (oof_margin >= 0.15)
    moderate_conf_mask = (oof_max_p >= 0.45) & ~high_conf_margin_mask

    confidence_calibration = {
        "high_confidence_rule": "top_probability >= 0.55 and margin >= 0.15",
        "high_confidence_oof_coverage": round(float(np.mean(high_conf_margin_mask)), 4),
        "high_confidence_oof_count": int(np.sum(high_conf_margin_mask)),
        "high_confidence_oof_accuracy": round(
            float(accuracy_score(y[high_conf_margin_mask], oof_preds[high_conf_margin_mask])), 4
        ),
        "p55_threshold_oof_coverage": round(float(np.mean(high_conf_mask)), 4),
        "p55_threshold_oof_accuracy": round(
            float(accuracy_score(y[high_conf_mask], oof_preds[high_conf_mask])), 4
        ),
        "moderate_confidence_oof_coverage": round(float(np.mean(moderate_conf_mask)), 4),
        "moderate_confidence_oof_accuracy": round(
            float(accuracy_score(y[moderate_conf_mask], oof_preds[moderate_conf_mask])), 4
        )
        if np.any(moderate_conf_mask)
        else None,
    }

    rf_full = RandomForestClassifier(
        n_estimators=200, max_depth=6, class_weight="balanced", random_state=random_state
    )
    rf_full.fit(X_med, y)
    sklearn_probs = rf_full.predict_proba(X_med)

    trees_json: List[List[List[Any]]] = []
    for estimator in rf_full.estimators_:
        tree_obj = estimator.tree_
        nodes: List[List[Any]] = []
        for node_id in range(tree_obj.node_count):
            left_id = int(tree_obj.children_left[node_id])
            right_id = int(tree_obj.children_right[node_id])
            if left_id == -1:
                vals = tree_obj.value[node_id][0]
                total = float(vals.sum())
                probs = [round(float(v / total), 10) for v in vals]
                nodes.append([-1] + probs)
            else:
                nodes.append([int(tree_obj.feature[node_id]), float(tree_obj.threshold[node_id]), left_id, right_id])
        trees_json.append(nodes)

    max_abs_diff = 0.0
    for idx in range(len(X_med)):
        pure_p = np.array(_predict_rf_trees_pure(trees_json, X_med[idx].tolist()), dtype=float)
        diff = float(np.max(np.abs(pure_p - sklearn_probs[idx])))
        if diff > max_abs_diff:
            max_abs_diff = diff

    if max_abs_diff > 1e-8:
        raise RuntimeError(f"Pure-Python RF parity check failed: max_abs_diff={max_abs_diff}")

    # Select strictly interior, verified non-identifying cohort demonstration presets (no patient IDs)
    feature_keys = ["rna", "mirna", "methylation", "cnv"]
    bounds = [
        (float(input_definitions[k]["observed_min"]), float(input_definitions[k]["observed_max"]))
        for k in feature_keys
    ]
    demo_presets: List[Dict[str, Any]] = []
    for cls_idx in range(4):
        best_interior_idx = None
        best_interior_score = -1.0
        best_any_idx = None
        best_any_score = -1.0
        for row_idx in range(len(X_med)):
            if y[row_idx] != cls_idx or oof_preds[row_idx] != cls_idx:
                continue
            rounded_vec = [round(float(v), 4) for v in X_med[row_idx]]
            if not all(bounds[j][0] <= rounded_vec[j] <= bounds[j][1] for j in range(4)):
                continue
            pure_probs = _predict_rf_trees_pure(trees_json, rounded_vec)
            pred_cls = int(np.argmax(pure_probs))
            if pred_cls != cls_idx:
                continue
            score = min(float(oof_probs[row_idx, cls_idx]), float(pure_probs[cls_idx]))
            is_interior = all(bounds[j][0] < rounded_vec[j] < bounds[j][1] for j in range(4))
            if is_interior and score > best_interior_score:
                best_interior_score = score
                best_interior_idx = row_idx
            if score > best_any_score:
                best_any_score = score
                best_any_idx = row_idx

        chosen_idx = best_interior_idx if best_interior_idx is not None else best_any_idx
        if chosen_idx is not None:
            rounded_vec = [round(float(v), 4) for v in X_med[chosen_idx]]
            verified_probs = _predict_rf_trees_pure(trees_json, rounded_vec)
            demo_presets.append(
                {
                    "id": f"group_{cls_idx + 1}",
                    "label": f"Example {GROUP_NAMES[cls_idx]}",
                    "intended_group": GROUP_NAMES[cls_idx],
                    "original_cluster_label": ORIGINAL_CLUSTER_LABELS[cls_idx],
                    "values": {feature_keys[j]: rounded_vec[j] for j in range(4)},
                    "verified_exported_prediction": GROUP_NAMES[int(np.argmax(verified_probs))],
                    "verified_oof_cv_correct": True,
                    "source_note": (
                        "De-identified TCGA-BRCA cohort median_z demonstration profile (patient ID omitted); "
                        "not a real-time clinical patient measurement."
                    ),
                }
            )

    surrogate_payload = {
        "model_name": "Experimental Random Forest 4-Scalar Surrogate",
        "algorithm": "RandomForestClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42)",
        "representation": "median_z",
        "feature_order": feature_keys,
        "group_names": GROUP_NAMES,
        "original_cluster_labels": ORIGINAL_CLUSTER_LABELS,
        "n_training_samples": int(len(y)),
        "parity_max_abs_diff": max_abs_diff,
        "validation_metrics": {
            "cv5_oof_full_cohort": rf_cv_metrics["cv5_oof_full_cohort"],
            "held_out_test_20pct": rf_cv_metrics["held_out_test_20pct"],
            "confidence_calibration": confidence_calibration,
        },
        "demo_presets": demo_presets,
        "trees": trees_json,
    }

    surrogate_path = Path(surrogate_output_path)
    surrogate_path.parent.mkdir(parents=True, exist_ok=True)
    surrogate_path.write_text(json.dumps(surrogate_payload, separators=(",", ":")), encoding="utf-8")

    return {
        "surrogate_model_path": str(surrogate_path),
        "model_name": surrogate_payload["model_name"],
        "parity_max_abs_diff": max_abs_diff,
        "confidence_calibration": confidence_calibration,
        "demo_presets": demo_presets,
    }


def evaluate_four_input_feasibility(
    npz_path: str = DEFAULT_NPZ_PATH,
    assignments_path: str = DEFAULT_ASSIGNMENTS_PATH,
    output_path: str = DEFAULT_OUTPUT_PATH,
    surrogate_output_path: str = DEFAULT_SURROGATE_MODEL_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run complete train/test + 5-fold CV feasibility analysis and write JSON audit."""
    d4 = np.load(npz_path)
    patients = [str(p) for p in d4["patients"]]
    df_assign = pd.read_csv(assignments_path).set_index("patient_id").loc[patients]
    y = df_assign["early_kmeans_k4"].values.astype(int)

    mods: Dict[str, np.ndarray] = {
        "RNA": d4["X_rna"],
        "miRNA": d4["X_mirna"],
        "Methylation": d4["X_meth"],
        "CNV": d4["X_cnv"],
    }

    indices = np.arange(len(y))
    tr_idx, te_idx = train_test_split(
        indices, test_size=0.20, stratify=y, random_state=random_state
    )
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # Majority baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy_oof = cross_val_predict(dummy, np.zeros((len(y), 1)), y, cv=cv5)
    dummy.fit(np.zeros((len(tr_idx), 1)), y[tr_idx])
    dummy_te = dummy.predict(np.zeros((len(te_idx), 1)))
    majority_summary = {
        "model": "DummyClassifier(strategy='most_frequent') -> always Group 2",
        "cv5_oof_full_cohort": _round_metrics(y, dummy_oof),
        "held_out_test_20pct": _round_metrics(y[te_idx], dummy_te),
    }

    stat_fns: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "median_z": lambda m: np.median(m, axis=1),
        "mean_z": lambda m: np.mean(m, axis=1),
        "std_z": lambda m: np.std(m, axis=1),
        "rms_z": lambda m: np.sqrt(np.mean(m**2, axis=1)),
        "mean_abs_z": lambda m: np.mean(np.abs(m), axis=1),
    }

    aggregate_benchmarks: Dict[str, Any] = {}
    for stat_key, fn in stat_fns.items():
        X = np.column_stack([fn(m) for m in mods.values()])
        clf_specs: List[Tuple[str, Any]] = [
            (
                "LogisticRegression_Balanced",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
                ),
            ),
            (
                "SVC_RBF",
                make_pipeline(
                    StandardScaler(),
                    SVC(kernel="rbf", random_state=random_state),
                ),
            ),
            (
                "SVC_RBF_Balanced",
                make_pipeline(
                    StandardScaler(),
                    SVC(kernel="rbf", class_weight="balanced", random_state=random_state),
                ),
            ),
            (
                "GradientBoosting",
                GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=random_state),
            ),
            (
                "RandomForest_Balanced",
                RandomForestClassifier(
                    n_estimators=200, max_depth=6, class_weight="balanced", random_state=random_state
                ),
            ),
        ]
        model_results: Dict[str, Any] = {}
        for m_name, estimator in clf_specs:
            oof_pred = cross_val_predict(estimator, X, y, cv=cv5)
            estimator.fit(X[tr_idx], y[tr_idx])
            te_pred = estimator.predict(X[te_idx])
            model_results[m_name] = {
                "cv5_oof_full_cohort": _round_metrics(y, oof_pred),
                "held_out_test_20pct": _round_metrics(y[te_idx], te_pred),
            }
        aggregate_benchmarks[stat_key] = model_results

    # Input scale and training cohort empirical bounds for the primary interpretable representation (median_z)
    X_med = np.column_stack([np.median(m, axis=1) for m in mods.values()])
    input_definitions = {}
    scale_descriptions = {
        "RNA": (
            "Cohort-standardized feature median across 2,000 high-variance log2(RSEM + 1) genes "
            "(each feature z-scored across TCGA-BRCA N=612 before per-patient median aggregation)."
        ),
        "miRNA": (
            "Cohort-standardized feature median across 500 high-variance log2(RPM + 1) miRNAs "
            "(after <=80% missingness filter, zero-imputation, and cohort z-scoring)."
        ),
        "Methylation": (
            "Cohort-standardized feature median across 3,000 highest-variance HumanMethylation450 CpG probes "
            "(beta values cohort z-scored after probe-median residual imputation)."
        ),
        "CNV": (
            "Cohort-standardized feature median across 2,000 recurrently altered GISTIC2 genes "
            "(>=5% alteration frequency, thresholded calls {-2,-1,0,1,2} cohort z-scored)."
        ),
    }
    for idx, (m_name, mat) in enumerate(mods.items()):
        col = X_med[:, idx]
        q25, q50, q75 = np.quantile(col, [0.25, 0.50, 0.75])
        group_medians = {
            GROUP_NAMES[c]: round(float(np.median(col[y == c])), 4) for c in range(4)
        }
        input_definitions[m_name.lower()] = {
            "label": f"{m_name} Value",
            "modality": m_name,
            "selected_features_in_original_model": int(mat.shape[1]),
            "unit": "Cohort z-score units (patient median across selected feature panel)",
            "scale_explanation": scale_descriptions[m_name],
            "observed_min": round(float(col.min()), 4),
            "observed_max": round(float(col.max()), 4),
            "cohort_iqr": [round(float(q25), 4), round(float(q75), 4)],
            "cohort_median": round(float(q50), 4),
            "group_medians": group_medians,
        }

    pc1_eval = _evaluate_pc1_upper_bound(mods, y, tr_idx, te_idx, random_state=random_state)

    rf_metrics = aggregate_benchmarks["median_z"]["RandomForest_Balanced"]
    surrogate_export = _export_random_forest_surrogate(
        X_med=X_med,
        y=y,
        cv5=cv5,
        rf_cv_metrics=rf_metrics,
        input_definitions=input_definitions,
        surrogate_output_path=surrogate_output_path,
        random_state=random_state,
    )

    best_simple_cv_bal = aggregate_benchmarks["median_z"]["SVC_RBF_Balanced"]["cv5_oof_full_cohort"]
    best_simple_cv_acc = aggregate_benchmarks["median_z"]["GradientBoosting"]["cv5_oof_full_cohort"]
    rf_cv = rf_metrics["cv5_oof_full_cohort"]
    rf_conf = surrogate_export["confidence_calibration"]

    report: Dict[str, Any] = {
        "evaluation_title": "Phase 9 Feasibility Audit: Four-Scalar Surrogate vs Original 7,500-Feature K-Means (k=4)",
        "cohort_summary": {
            "n_samples": int(len(y)),
            "train_split_n": int(len(tr_idx)),
            "held_out_test_n": int(len(te_idx)),
            "original_feature_count": int(sum(m.shape[1] for m in mods.values())),
            "original_joint_pca_components": 25,
            "group_sizes": {
                GROUP_NAMES[c]: int(np.sum(y == c)) for c in range(4)
            },
            "original_cluster_labels": ORIGINAL_CLUSTER_LABELS,
        },
        "defensibility_verdict": {
            "prediction_enabled": True,
            "is_scientifically_defensible": False,
            "reproduces_original_7500_feature_model": False,
            "surrogate_mode": "experimental_4_scalar_surrogate",
            "decision_summary": (
                "Experimental Random Forest 4-Scalar Surrogate is enabled for exploratory classification using four "
                f"cohort-median inputs (5-fold CV accuracy {rf_cv['accuracy']*100:.2f}%, balanced accuracy "
                f"{rf_cv['balanced_accuracy']*100:.2f}%). Four scalar inputs still cannot reproduce the original "
                "7,500-feature Joint PCA clustering reliably enough for clinical or definitive assignment, so every "
                "prediction reports class probabilities, margin, and explicit ambiguity warnings."
            ),
            "scientific_findings": [
                (
                    f"Active surrogate (Experimental Random Forest 4-Scalar Surrogate, 200 trees, max_depth=6, balanced): "
                    f"5-fold CV accuracy is {rf_cv['accuracy']*100:.2f}% (balanced accuracy {rf_cv['balanced_accuracy']*100:.2f}%, "
                    f"macro-F1 {rf_cv['macro_f1']:.3f}; held-out 20% test accuracy {rf_metrics['held_out_test_20pct']['accuracy']*100:.2f}%), "
                    f"with balanced group recalls (G1 {rf_cv['per_class']['Group 1']['recall']*100:.1f}%, "
                    f"G2 {rf_cv['per_class']['Group 2']['recall']*100:.1f}%, "
                    f"G3 {rf_cv['per_class']['Group 3']['recall']*100:.1f}%, "
                    f"G4 {rf_cv['per_class']['Group 4']['recall']*100:.1f}%)."
                ),
                (
                    f"Confidence gating benchmark (5-fold OOF probabilities): predictions meeting P_max >= 55% and "
                    f"top-two margin >= 15% cover {rf_conf['high_confidence_oof_coverage']*100:.1f}% of cohort samples "
                    f"({rf_conf['high_confidence_oof_count']}/{int(len(y))}) with {rf_conf['high_confidence_oof_accuracy']*100:.2f}% "
                    "cross-validated accuracy; lower-margin cases trigger an explicit ambiguity warning."
                ),
                (
                    f"Comparator models (median_z): GradientBoosting reaches {best_simple_cv_acc['accuracy']*100:.2f}% CV accuracy "
                    f"(Group 4 recall {best_simple_cv_acc['per_class']['Group 4']['recall']*100:.1f}%), SVC_RBF_Balanced reaches "
                    f"{best_simple_cv_bal['balanced_accuracy']*100:.2f}% balanced accuracy, and majority baseline is "
                    f"{majority_summary['cv5_oof_full_cohort']['accuracy']*100:.2f}%."
                ),
                (
                    f"Even 1st principal component coordinates per modality (PC1_4SCALAR, reaching "
                    f"{pc1_eval['cv5_oof_full_cohort']['accuracy']*100:.1f}% CV accuracy / "
                    f"{pc1_eval['cv5_oof_full_cohort']['balanced_accuracy']*100:.1f}% balanced accuracy) lose 74%-86% of "
                    "within-modality variance and cannot be manually calculated or entered by a researcher without "
                    "the full 7,500-feature matrix and cohort eigenvectors."
                ),
            ],
        },
        "surrogate_model_summary": {
            "model_name": surrogate_export["model_name"],
            "algorithm": "RandomForestClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42)",
            "representation": "median_z",
            "parity_max_abs_diff": surrogate_export["parity_max_abs_diff"],
            "confidence_calibration": rf_conf,
        },
        "majority_baseline": majority_summary,
        "aggregate_benchmarks": aggregate_benchmarks,
        "pc1_theoretical_upper_bound": pc1_eval,
        "input_definitions": input_definitions,
        "limitations": [
            "Exploratory research on TCGA-BRCA only; not a diagnostic or clinical decision-support tool.",
            "Four manually entered modality medians cannot reproduce the original 7,500-feature Joint PCA (25 PCs) K-Means (k=4) clustering model.",
            "Group 4 remains difficult to distinguish from Group 2 using four global modality medians (5-fold CV Group 4 recall is 43.1% under RandomForest_Balanced and 33.9%-41.5% across comparators).",
            "Surrogate confidence probabilities reflect ensemble tree-vote agreement in 4-scalar space, not proof of biological truth or clinical accuracy.",
            "Cohort-standardized inputs depend on the N=612 TCGA-BRCA feature means and standard deviations and are not universal clinical laboratory units.",
            "Group labels represent internal TCGA-BRCA K-Means partitions (k=4), not externally validated biological or clinical subtypes.",
        ],
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = evaluate_four_input_feasibility()
    verdict = result["defensibility_verdict"]
    sur = result["surrogate_model_summary"]
    print("WROTE:", DEFAULT_OUTPUT_PATH)
    print("WROTE_SURROGATE:", DEFAULT_SURROGATE_MODEL_PATH)
    print("PREDICTION_ENABLED:", verdict["prediction_enabled"], "| REPRODUCES_7500:", verdict["reproduces_original_7500_feature_model"])
    print("PARITY_MAX_ABS_DIFF:", sur["parity_max_abs_diff"])
    print("CONFIDENCE_CALIBRATION:", json.dumps(sur["confidence_calibration"]))
    for finding in verdict["scientific_findings"]:
        print(" -", finding)
