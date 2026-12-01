"""Memory-aware streaming data loaders for TCGA-BRCA multi-omics files.

Designed specifically for constrained memory (e.g. 8 GB RAM laptops):
- Reads gzipped TSV files line-by-line (streaming).
- Filters for requested sample columns during ingestion so unrequested
  samples are never converted or held in memory.
- Uses 32-bit floating point precision (np.float32) to halve memory footprint.
"""

import gzip
import os
from typing import Dict, List, Optional, Tuple, Set
import numpy as np
import pandas as pd
from src.data.identifiers import get_patient_id, is_primary_solid_tumor

def stream_load_features(
    filepath: str,
    target_patients: List[str],
    selected_features: Optional[Set[str]] = None,
    dtype: np.dtype = np.float32,
    na_values: Tuple[str, ...] = ("", "NA", "null", "NaN", "'--")
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Stream a gzipped TSV matrix and extract only target patient columns.
    
    Parameters
    ----------
    filepath : str
        Path to gzipped TSV file (e.g. HiSeqV2.gz, Gistic2, etc.).
    target_patients : List[str]
        Ordered list of patient identifiers (e.g. 'TCGA-XX-XXXX').
    selected_features : Optional[Set[str]]
        If provided, only rows whose feature identifier is in this set are extracted.
    dtype : np.dtype
        Target numeric dtype, defaults to np.float32.
    na_values : tuple
        Strings treated as missing values (converted to np.nan).
        
    Returns
    -------
    data_matrix : np.ndarray
        Shape (n_patients, n_features) with dtype float32.
    feature_names : List[str]
        List of feature names (genes, miRNAs, probes) corresponding to matrix columns.
    ordered_patients : List[str]
        List of patient IDs corresponding to matrix rows.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    target_set = set(target_patients)
    patient_to_col_idx: Dict[str, int] = {}
    
    with gzip.open(filepath, "rt", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().rstrip("\r\n")
        sep = "\t" if "\t" in header_line else ","
        raw_headers = header_line.split(sep)
        
        # Map target patients to their column index
        for idx, col_name in enumerate(raw_headers[1:], start=1):
            if is_primary_solid_tumor(col_name):
                try:
                    pid = get_patient_id(col_name)
                    if pid in target_set and pid not in patient_to_col_idx:
                        patient_to_col_idx[pid] = idx
                except ValueError:
                    pass

        # Maintain exact order requested by target_patients that were found
        ordered_patients = [p for p in target_patients if p in patient_to_col_idx]
        col_indices = [patient_to_col_idx[p] for p in ordered_patients]
        n_patients = len(ordered_patients)
        
        feature_names: List[str] = []
        feature_rows: List[List[float]] = []
        
        for line in f:
            parts = line.rstrip("\r\n").split(sep)
            feat_id = parts[0].strip()
            
            if selected_features is not None and feat_id not in selected_features:
                continue
                
            feature_names.append(feat_id)
            
            row_vals: List[float] = []
            for c_idx in col_indices:
                if c_idx < len(parts):
                    v = parts[c_idx]
                    if v in na_values:
                        row_vals.append(np.nan)
                    else:
                        try:
                            row_vals.append(float(v))
                        except ValueError:
                            row_vals.append(np.nan)
                else:
                    row_vals.append(np.nan)
            feature_rows.append(row_vals)

    # Transpose from (n_features, n_patients) to standard (n_patients, n_features)
    if feature_rows:
        # np.array on (features, patients) transposed -> (patients, features)
        matrix = np.array(feature_rows, dtype=dtype).T
    else:
        matrix = np.empty((n_patients, 0), dtype=dtype)
        
    return matrix, feature_names, ordered_patients
