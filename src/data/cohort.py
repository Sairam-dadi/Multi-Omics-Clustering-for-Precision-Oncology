"""Cohort Harmonization and Sample Matching for TCGA-BRCA Multi-Omics.

Ensures reproducible patient cohort selection across all available omics layers,
strictly separating primary solid tumors ('01') from normals and metastases,
and tracking sample-to-patient barcode alignments.
"""

import gzip
import json
import os
from typing import Dict, List, Set, Tuple, Any
from src.data.identifiers import get_patient_id, is_primary_solid_tumor, is_valid_tcga_barcode

RAW_DATA_PATHS = {
    "rna": "data/raw/HiSeqV2.gz",
    "mirna": "data/raw/miRNA_HiSeq_gene.gz",
    "methylation": "data/raw/HumanMethylation450.gz",
    "cnv": "data/raw/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
    "clinical": "data/raw/clinical.project-tcga-brca.2026-11-30.tar.gz"
}

def get_header_sample_barcodes(filepath: str) -> List[str]:
    """Extract sample barcode headers from a gzipped TSV file."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    with gzip.open(filepath, "rt", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().rstrip("\r\n")
        sep = "\t" if "\t" in header_line else ","
        cols = header_line.split(sep)
        return cols[1:]  # skip the feature/gene/probe identifier column


def build_cohort_mapping(
    raw_paths: Dict[str, str] = RAW_DATA_PATHS
) -> Dict[str, Any]:
    """Inspect all omics headers and identify patient-sample barcode mappings.
    
    Returns
    -------
    dict with:
        - 'raw_sample_counts': total sample counts per layer
        - 'sample_type_breakdowns': sample type counts per layer
        - 'primary_patient_sets': set of patient IDs per layer (tumor 01 only)
        - 'patient_to_sample_map': dict[layer -> dict[patient_id -> sample_barcode]]
    """
    cohort_info: Dict[str, Any] = {
        "raw_sample_counts": {},
        "primary_patient_sets": {},
        "patient_to_sample_map": {}
    }

    omics_keys = ["rna", "mirna", "methylation", "cnv"]
    for key in omics_keys:
        path = raw_paths[key]
        samples = get_header_sample_barcodes(path)
        cohort_info["raw_sample_counts"][key] = len(samples)

        pats: Set[str] = set()
        p2s: Dict[str, str] = {}
        for s in samples:
            if is_primary_solid_tumor(s):
                pid = get_patient_id(s)
                pats.add(pid)
                p2s[pid] = s

        cohort_info["primary_patient_sets"][key] = pats
        cohort_info["patient_to_sample_map"][key] = p2s

    return cohort_info


def get_matched_cohort(
    omics_layers: List[str] = ("rna", "mirna", "methylation", "cnv"),
    raw_paths: Dict[str, str] = RAW_DATA_PATHS
) -> List[str]:
    """Retrieve sorted list of patient IDs present across all requested omics layers.
    
    Parameters
    ----------
    omics_layers: List of omics layer keys (e.g. ['rna', 'mirna', 'methylation', 'cnv'] or ['rna', 'mirna', 'cnv'])
    
    Returns
    -------
    sorted list of matched patient IDs
    """
    mapping = build_cohort_mapping(raw_paths)
    patient_sets = [mapping["primary_patient_sets"][m] for m in omics_layers if m in mapping["primary_patient_sets"]]
    
    if not patient_sets:
        return []

    intersection = set.intersection(*patient_sets)
    return sorted(list(intersection))


def save_cohort_metadata(
    output_dir: str = "data/interim",
    raw_paths: Dict[str, str] = RAW_DATA_PATHS
) -> Dict[str, Any]:
    """Compute and save metadata for 4-omics and 3-omics cohorts."""
    os.makedirs(output_dir, exist_ok=True)
    mapping = build_cohort_mapping(raw_paths)

    cohort_4omics = get_matched_cohort(["rna", "mirna", "methylation", "cnv"], raw_paths)
    cohort_3omics = get_matched_cohort(["rna", "mirna", "cnv"], raw_paths)

    meta = {
        "cohort_4omics_count": len(cohort_4omics),
        "cohort_3omics_count": len(cohort_3omics),
        "cohort_4omics_patients": cohort_4omics,
        "cohort_3omics_patients": cohort_3omics,
        "raw_counts": mapping["raw_sample_counts"],
        "primary_tumor_counts": {
            k: len(v) for k, v in mapping["primary_patient_sets"].items()
        }
    }

    out_file = os.path.join(output_dir, "cohort_metadata.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta
