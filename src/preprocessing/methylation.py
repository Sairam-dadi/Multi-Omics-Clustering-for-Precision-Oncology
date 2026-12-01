"""DNA Methylation (HumanMethylation450k) Preprocessing Module.

Employs a two-pass memory-aware streaming architecture optimized for 8 GB RAM laptops:
- Pass 1: Streams through all 485,577 CpG probes to compute online probe variances
  using a bounded min-heap (O(1) memory), selecting the top 3,000 most variable probes.
- Pass 2: Streams and extracts only the selected 3,000 probes for the matched cohort,
  resulting in a compact ~7.3 MB matrix in memory.
- Standardizes beta values for multi-omics integration.
"""

import gzip
import heapq
import os
import time
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.data.identifiers import get_patient_id, is_primary_solid_tumor
from src.data.loader import stream_load_features

def select_top_variance_probes_streaming(
    filepath: str,
    target_patients: List[str],
    top_k: int = 3000,
    min_valid_fraction: float = 0.80
) -> List[Tuple[str, float]]:
    """Pass 1: Stream file and identify top-K highest variance probes using a min-heap."""
    target_set = set(target_patients)
    n_targets = len(target_patients)
    min_valid_count = int(n_targets * min_valid_fraction)
    
    # Heap stores (variance, probe_id)
    top_heap: List[Tuple[float, str]] = []
    
    with gzip.open(filepath, "rt", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().rstrip("\r\n")
        sep = "\t" if "\t" in header_line else ","
        raw_headers = header_line.split(sep)
        
        patient_to_col: Dict[str, int] = {}
        for idx, col_name in enumerate(raw_headers[1:], start=1):
            if is_primary_solid_tumor(col_name):
                try:
                    pid = get_patient_id(col_name)
                    if pid in target_set and pid not in patient_to_col:
                        patient_to_col[pid] = idx
                except ValueError:
                    pass
                    
        col_indices = [patient_to_col[p] for p in target_patients if p in patient_to_col]
        na_set = {"", "NA", "null", "NaN", "'--"}
        
        row_counter = 0
        for line in f:
            row_counter += 1
            parts = line.rstrip("\r\n").split(sep)
            probe_id = parts[0].strip()
            
            # Fast online variance
            count = 0
            sum_x = 0.0
            sum_sq = 0.0
            
            for c_idx in col_indices:
                if c_idx < len(parts):
                    v = parts[c_idx]
                    if v not in na_set:
                        try:
                            fv = float(v)
                            sum_x += fv
                            sum_sq += fv * fv
                            count += 1
                        except ValueError:
                            pass
                            
            if count >= min_valid_count and count > 1:
                var = (sum_sq - (sum_x * sum_x) / count) / (count - 1)
                if len(top_heap) < top_k:
                    heapq.heappush(top_heap, (var, probe_id))
                elif var > top_heap[0][0]:
                    heapq.heapreplace(top_heap, (var, probe_id))
                    
    # Return sorted descending by variance
    sorted_probes = sorted(top_heap, key=lambda x: x[0], reverse=True)
    return [(probe, var) for var, probe in sorted_probes]


def preprocess_methylation(
    filepath: str,
    target_patients: List[str],
    top_k_probes: int = 3000
) -> Tuple[np.ndarray, List[str], StandardScaler, Dict[str, Any]]:
    """Two-pass preprocessing for HumanMethylation450k data."""
    start_time = time.time()
    
    # Pass 1: Select top variance probes
    top_probes_with_var = select_top_variance_probes_streaming(
        filepath=filepath,
        target_patients=target_patients,
        top_k=top_k_probes
    )
    selected_probe_names = [p for p, v in top_probes_with_var]
    selected_set = set(selected_probe_names)
    
    pass1_duration = time.time() - start_time
    
    # Pass 2: Extract only selected probes
    matrix, features_extracted, ordered_patients = stream_load_features(
        filepath=filepath,
        target_patients=target_patients,
        selected_features=selected_set,
        dtype=np.float32
    )
    
    # Reorder columns to match descending variance order
    feat_to_col = {feat: idx for idx, feat in enumerate(features_extracted)}
    reorder_indices = [feat_to_col[p] for p in selected_probe_names if p in feat_to_col]
    matrix = matrix[:, reorder_indices]
    final_features = [selected_probe_names[i] for i, _ in enumerate(reorder_indices)]
    
    # Impute residual NaNs with probe median
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        nans = np.isnan(col)
        if np.any(nans):
            valid_vals = col[~nans]
            med = np.median(valid_vals) if len(valid_vals) > 0 else 0.0
            col[nans] = med
            matrix[:, j] = col
            
    # Standardize beta values
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(matrix).astype(np.float32)
    
    total_duration = time.time() - start_time
    
    stats = {
        "modality": "DNA Methylation (450k)",
        "total_probes_screened": 485577,
        "selected_probes_count": len(final_features),
        "pass1_scan_seconds": round(pass1_duration, 2),
        "total_preprocess_seconds": round(total_duration, 2),
        "variance_min_retained": float(top_probes_with_var[-1][1]) if top_probes_with_var else 0.0,
        "variance_max_retained": float(top_probes_with_var[0][1]) if top_probes_with_var else 0.0,
        "mean_after_scaling": float(np.mean(X_scaled)),
        "std_after_scaling": float(np.mean(np.std(X_scaled, axis=0)))
    }
    
    return X_scaled, final_features, scaler, stats
