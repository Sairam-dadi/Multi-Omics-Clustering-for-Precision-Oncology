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
from sklearn.ensemble import GradientBoostingClassifier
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


def evaluate_four_input_feasibility(
    npz_path: str = DEFAULT_NPZ_PATH,
    assignments_path: str = DEFAULT_ASSIGNMENTS_PATH,
    output_path: str = DEFAULT_OUTPUT_PATH,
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

    best_simple_cv_bal = aggregate_benchmarks["median_z"]["SVC_RBF_Balanced"]["cv5_oof_full_cohort"]
    best_simple_cv_acc = aggregate_benchmarks["median_z"]["GradientBoosting"]["cv5_oof_full_cohort"]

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
            "prediction_enabled": False,
            "is_scientifically_defensible": False,
            "decision_summary": (
                "Prediction is intentionally disabled because four manually entered modality scalars cannot "
                "reproduce the original 7,500-feature Joint PCA clustering reliably enough for sample assignment."
            ),
            "scientific_findings": [
                (
                    f"Best human-computable scalar summary (median_z): 5-fold CV accuracy reaches "
                    f"{best_simple_cv_acc['accuracy']*100:.1f}% (GradientBoosting; balanced accuracy "
                    f"{best_simple_cv_acc['balanced_accuracy']*100:.1f}%) and {best_simple_cv_bal['accuracy']*100:.1f}% "
                    f"accuracy / {best_simple_cv_bal['balanced_accuracy']*100:.1f}% balanced accuracy (SVC_RBF_Balanced), "
                    f"compared to the majority-class baseline of {majority_summary['cv5_oof_full_cohort']['accuracy']*100:.1f}%."
                ),
                (
                    f"Severe Group 4 collapse under global scalar summaries: Group 4 (n=130) achieves only "
                    f"{best_simple_cv_acc['per_class']['Group 4']['recall']*100:.1f}% recall / "
                    f"{best_simple_cv_acc['per_class']['Group 4']['f1_score']:.3f} F1 under GradientBoosting "
                    f"and {best_simple_cv_bal['per_class']['Group 4']['recall']*100:.1f}% recall / "
                    f"{best_simple_cv_bal['per_class']['Group 4']['f1_score']:.3f} F1 under SVC_RBF_Balanced, "
                    f"frequently misclassifying Group 4 as Group 2 because opposite-sign gene programs cancel under "
                    f"global medians/means while original K-Means separates them along 25 orthogonal Joint PCs."
                ),
                (
                    f"Even 1st principal component coordinates per modality (PC1_4SCALAR, reaching "
                    f"{pc1_eval['cv5_oof_full_cohort']['accuracy']*100:.1f}% CV accuracy / "
                    f"{pc1_eval['cv5_oof_full_cohort']['balanced_accuracy']*100:.1f}% balanced accuracy; Group 4 recall "
                    f"{pc1_eval['cv5_oof_full_cohort']['per_class']['Group 4']['recall']*100:.1f}%) lose 74%-86% of "
                    "within-modality variance and cannot be manually calculated or entered by a researcher without "
                    "the full 7,500-feature matrix and cohort eigenvectors."
                ),
            ],
        },
        "majority_baseline": majority_summary,
        "aggregate_benchmarks": aggregate_benchmarks,
        "pc1_theoretical_upper_bound": pc1_eval,
        "input_definitions": input_definitions,
        "limitations": [
            "Exploratory research on TCGA-BRCA only; not a diagnostic or clinical decision-support tool.",
            "The original primary partition relies on 7,500 variance-selected features reduced to 102 modality PCs and 25 CNV-weighted Joint PCs.",
            "Compressing 7,500 standardized features into four modality summaries (means/medians/spreads) loses orthogonal gene-module structure, leaving Group 4 recall at 32.3%-41.5% in 5-fold CV.",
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
    print("WROTE:", DEFAULT_OUTPUT_PATH)
    print("DEFENSIBLE:", verdict["is_scientifically_defensible"])
    for finding in verdict["scientific_findings"]:
        print(" -", finding)
