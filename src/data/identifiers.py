"""TCGA barcode parsing and validation utilities.

TCGA barcode structure:
TCGA-XX-XXXX-YY...
- Project: TCGA (chars 0-4)
- Tissue Source Site (TSS): XX (chars 5-7)
- Participant ID: XXXX (chars 8-12)
  -> Patient ID: TCGA-XX-XXXX (first 12 chars)
- Sample Type: YY (chars 13-15)
  - 01-09: Tumor types (01: Primary Solid Tumor, 06: Metastatic)
  - 10-19: Normal types (11: Solid Tissue Normal)
  - 20-29: Control types
"""

import re
from typing import Optional

TCGA_BARCODE_PATTERN = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-[0-9]{2}[A-Z0-9]*)?")

def is_valid_tcga_barcode(barcode: str) -> bool:
    """Validate whether string matches TCGA barcode format."""
    if not isinstance(barcode, str):
        return False
    return bool(TCGA_BARCODE_PATTERN.match(barcode.strip()))

def get_patient_id(barcode: str) -> str:
    """Extract 12-character TCGA patient identifier (e.g. 'TCGA-A1-A0SB')."""
    if not isinstance(barcode, str):
        raise ValueError(f"Expected string barcode, got {type(barcode)}")
    parts = barcode.strip().split('-')
    if len(parts) < 3 or parts[0] != "TCGA":
        raise ValueError(f"Invalid TCGA barcode: {barcode}")
    return f"{parts[0]}-{parts[1]}-{parts[2]}"

def get_sample_type_code(barcode: str) -> Optional[str]:
    """Extract 2-digit sample type code (e.g. '01' for primary tumor, '11' for normal)."""
    parts = barcode.strip().split('-')
    if len(parts) >= 4:
        return parts[3][:2]
    return None

def is_primary_solid_tumor(barcode: str) -> bool:
    """Check if barcode corresponds to Primary Solid Tumor ('01')."""
    return get_sample_type_code(barcode) == "01"

def is_solid_normal(barcode: str) -> bool:
    """Check if barcode corresponds to Solid Tissue Normal ('11')."""
    return get_sample_type_code(barcode) == "11"

def is_metastatic(barcode: str) -> bool:
    """Check if barcode corresponds to Metastatic tumor ('06')."""
    return get_sample_type_code(barcode) == "06"
