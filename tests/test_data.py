"""Unit tests for TCGA-BRCA data loading, identifiers, and cohort matching."""

import os
import pytest
import numpy as np
import pandas as pd

from src.data.identifiers import (
    is_valid_tcga_barcode,
    get_patient_id,
    get_sample_type_code,
    is_primary_solid_tumor,
    is_solid_normal,
    is_metastatic
)
from src.data.clinical import harmonize_stage, load_clinical_data
from src.data.cohort import get_matched_cohort, build_cohort_mapping

def test_tcga_barcode_parsing():
    primary_tumor = "TCGA-A1-A0SB-01A-11R-A144-07"
    normal_sample = "TCGA-BH-A0BQ-11A-23D-A113-09"
    metastatic_sample = "TCGA-E9-A1RB-06A-11D-A142-05"
    short_barcode = "TCGA-3C-AAAU-01"

    # Validation
    assert is_valid_tcga_barcode(primary_tumor)
    assert is_valid_tcga_barcode(normal_sample)
    assert is_valid_tcga_barcode(short_barcode)
    assert not is_valid_tcga_barcode("NOT_TCGA_BARCODE")
    assert not is_valid_tcga_barcode("")

    # Patient ID extraction
    assert get_patient_id(primary_tumor) == "TCGA-A1-A0SB"
    assert get_patient_id(short_barcode) == "TCGA-3C-AAAU"

    # Sample type extraction
    assert get_sample_type_code(primary_tumor) == "01"
    assert get_sample_type_code(normal_sample) == "11"
    assert get_sample_type_code(metastatic_sample) == "06"

    # Sample classification
    assert is_primary_solid_tumor(primary_tumor)
    assert not is_primary_solid_tumor(normal_sample)
    assert is_solid_normal(normal_sample)
    assert is_metastatic(metastatic_sample)


def test_stage_harmonization():
    assert harmonize_stage("Stage IA") == "Stage I"
    assert harmonize_stage("Stage IB") == "Stage I"
    assert harmonize_stage("Stage IIA") == "Stage II"
    assert harmonize_stage("Stage IIB") == "Stage II"
    assert harmonize_stage("Stage IIIA") == "Stage III"
    assert harmonize_stage("Stage IIIB") == "Stage III"
    assert harmonize_stage("Stage IIIC") == "Stage III"
    assert harmonize_stage("Stage IV") == "Stage IV"
    assert harmonize_stage("Stage X") == "Stage 0/X"
    assert harmonize_stage("Stage Tis") == "Stage 0/X"
    assert harmonize_stage("not reported") == "Stage Unknown"
    assert harmonize_stage("'--") == "Stage Unknown"


def test_clinical_data_loading():
    archive_path = "data/raw/clinical.project-tcga-brca.2026-11-30.tar.gz"
    if not os.path.isfile(archive_path):
        pytest.skip("Clinical archive not found at default location")

    df = load_clinical_data(archive_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 1000
    assert "vital_status" in df.columns
    assert "os_event" in df.columns
    assert "os_days" in df.columns
    assert "stage_group" in df.columns

    # Survival sanity checks
    valid_mask = df["survival_quality_flag"] == "Valid"
    assert np.all(df.loc[valid_mask, "os_days"] > 0)
    assert set(df.loc[valid_mask, "os_event"].unique()).issubset({0, 1})


def test_cohort_matching():
    cohort_4omics = get_matched_cohort(["rna", "mirna", "methylation", "cnv"])
    cohort_3omics = get_matched_cohort(["rna", "mirna", "cnv"])

    # Approved cohort sizes
    assert len(cohort_4omics) == 612
    assert len(cohort_3omics) == 741
    # 4-omics must be a strict subset of 3-omics
    assert set(cohort_4omics).issubset(set(cohort_3omics))
