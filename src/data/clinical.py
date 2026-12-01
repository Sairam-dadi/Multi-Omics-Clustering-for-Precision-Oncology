"""Clinical and Survival Data Processing for TCGA-BRCA.

Integrates GDC clinical archive (`clinical.tsv` and `follow_up.tsv`),
calculates Overall Survival (OS) time-to-event and censoring endpoints,
and extracts verified clinical covariates.
"""

import csv
import io
import os
import tarfile
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np

def harmonize_stage(raw_stage: str) -> str:
    """Harmonize detailed AJCC pathologic stage strings into standard stages.
    
    e.g. 'Stage IA', 'Stage IB' -> 'Stage I'
         'Stage IIA', 'Stage IIB' -> 'Stage II'
         'Stage IIIA', 'Stage IIIB', 'Stage IIIC' -> 'Stage III'
         'Stage IV' -> 'Stage IV'
         'Stage X', 'Not Reported', missing -> 'Stage Unknown'
    """
    if not isinstance(raw_stage, str) or raw_stage.strip() in ["", "'--", "not reported", "Unknown"]:
        return "Stage Unknown"
    s = raw_stage.strip().upper()
    if s.startswith("STAGE IV"):
        return "Stage IV"
    elif s.startswith("STAGE III"):
        return "Stage III"
    elif s.startswith("STAGE II"):
        return "Stage II"
    elif s.startswith("STAGE I"):
        return "Stage I"
    elif s.startswith("STAGE X") or s.startswith("STAGE 0") or s.startswith("STAGE TIS") or s.startswith("STAGE IS"):
        return "Stage 0/X"
    return "Stage Unknown"


def load_clinical_data(
    archive_path: str = "data/raw/clinical.project-tcga-brca.2026-11-30.tar.gz"
) -> pd.DataFrame:
    """Parse GDC clinical archive and compute verified survival and clinical fields.
    
    Returns
    -------
    pd.DataFrame indexed by patient_id ('TCGA-XX-XXXX') with columns:
        - vital_status: 'Alive', 'Dead', or 'Unknown'
        - os_event: 1 if Dead (event observed), 0 if Alive (censored)
        - os_days: Duration in days (time to death or time to last follow-up)
        - os_months: os_days / 30.4375
        - os_years: os_days / 365.25
        - age_at_diagnosis_years: float or NaN
        - gender: str
        - race: str
        - ethnicity: str
        - pathologic_stage: Detailed AJCC stage
        - stage_group: Harmonized stage ('Stage I', 'Stage II', 'Stage III', 'Stage IV', 'Stage Unknown')
        - primary_diagnosis: Histological type
        - survival_quality_flag: 'Valid', 'Zero_Days', 'Missing_Time', or 'Inconsistent'
    """
    if not os.path.isfile(archive_path):
        raise FileNotFoundError(f"Clinical archive not found: {archive_path}")

    # 1. Parse follow_up.tsv for latest valid follow-up days per patient
    latest_followup_days: Dict[str, float] = {}
    followup_records_count: Dict[str, int] = {}

    with tarfile.open(archive_path, "r:gz") as tar:
        fu_member = tar.extractfile("follow_up.tsv")
        if fu_member is None:
            raise ValueError("follow_up.tsv not found in clinical archive")
        reader_fu = csv.reader(
            io.TextIOWrapper(fu_member, encoding="utf-8", errors="replace"),
            delimiter="\t"
        )
        headers_fu = next(reader_fu)
        col_pid_fu = headers_fu.index("cases.submitter_id")
        col_days_fu = headers_fu.index("follow_ups.days_to_follow_up")

        for row in reader_fu:
            pid = row[col_pid_fu].strip()
            followup_records_count[pid] = followup_records_count.get(pid, 0) + 1
            days_str = row[col_days_fu].strip()
            if days_str not in ["", "'--", "NA", "null"]:
                try:
                    val = float(days_str)
                    if val >= 0:
                        if pid not in latest_followup_days or val > latest_followup_days[pid]:
                            latest_followup_days[pid] = val
                except ValueError:
                    pass

        # 2. Parse clinical.tsv for demographics, diagnoses, and death days
        clin_member = tar.extractfile("clinical.tsv")
        if clin_member is None:
            raise ValueError("clinical.tsv not found in clinical archive")
        reader_clin = csv.reader(
            io.TextIOWrapper(clin_member, encoding="utf-8", errors="replace"),
            delimiter="\t"
        )
        headers_clin = next(reader_clin)
        
        col_pid = headers_clin.index("cases.submitter_id")
        col_vs = headers_clin.index("demographic.vital_status")
        col_death = headers_clin.index("demographic.days_to_death")
        col_diag_follow = headers_clin.index("diagnoses.days_to_last_follow_up")
        col_age_days = headers_clin.index("diagnoses.age_at_diagnosis")
        col_gender = headers_clin.index("demographic.gender") if "demographic.gender" in headers_clin else headers_clin.index("demographic.sex_at_birth")
        col_race = headers_clin.index("demographic.race")
        col_ethnicity = headers_clin.index("demographic.ethnicity")
        col_stage = headers_clin.index("diagnoses.ajcc_pathologic_stage")
        col_diag = headers_clin.index("diagnoses.primary_diagnosis")

        patient_records: Dict[str, Dict[str, Any]] = {}

        for row in reader_clin:
            pid = row[col_pid].strip()
            if not pid or pid in patient_records:
                continue  # already recorded primary diagnosis row

            vs_raw = row[col_vs].strip().capitalize()
            death_str = row[col_death].strip()
            diag_fu_str = row[col_diag_follow].strip()
            age_str = row[col_age_days].strip()
            gender = row[col_gender].strip().capitalize()
            race = row[col_race].strip()
            ethnicity = row[col_ethnicity].strip()
            stage_raw = row[col_stage].strip()
            primary_diag = row[col_diag].strip()

            # Age at diagnosis
            age_years = np.nan
            if age_str not in ["", "'--", "NA", "null"]:
                try:
                    age_years = round(float(age_str) / 365.25, 1)
                except ValueError:
                    pass

            # Vital status and OS calculation
            os_event: Optional[int] = None
            os_days: Optional[float] = None
            quality_flag = "Valid"

            fu_days = latest_followup_days.get(pid, None)
            if fu_days is None and diag_fu_str not in ["", "'--", "NA", "null"]:
                try:
                    fu_days = float(diag_fu_str)
                except ValueError:
                    pass

            if vs_raw == "Dead":
                os_event = 1
                if death_str not in ["", "'--", "NA", "null"]:
                    try:
                        death_val = float(death_str)
                        os_days = death_val
                    except ValueError:
                        pass
                if os_days is None and fu_days is not None:
                    # fallback to latest follow-up if death days missing
                    os_days = fu_days
            elif vs_raw == "Alive":
                os_event = 0
                if fu_days is not None:
                    os_days = fu_days
            else:
                vs_raw = "Unknown"
                quality_flag = "Inconsistent"

            # Check survival time sanity
            if os_days is None:
                quality_flag = "Missing_Time"
            elif os_days < 0:
                quality_flag = "Inconsistent"
            elif os_days == 0:
                quality_flag = "Zero_Days"

            patient_records[pid] = {
                "patient_id": pid,
                "vital_status": vs_raw,
                "os_event": os_event,
                "os_days": os_days,
                "os_months": round(os_days / 30.4375, 2) if os_days is not None else np.nan,
                "os_years": round(os_days / 365.25, 2) if os_days is not None else np.nan,
                "age_at_diagnosis_years": age_years,
                "gender": gender if gender not in ["'--", ""] else "Unknown",
                "race": race if race not in ["'--", ""] else "Not Reported",
                "ethnicity": ethnicity if ethnicity not in ["'--", ""] else "Not Reported",
                "pathologic_stage": stage_raw if stage_raw not in ["'--", ""] else "Not Reported",
                "stage_group": harmonize_stage(stage_raw),
                "primary_diagnosis": primary_diag if primary_diag not in ["'--", ""] else "Not Reported",
                "survival_quality_flag": quality_flag,
                "num_followup_records": followup_records_count.get(pid, 0)
            }

    df = pd.DataFrame.from_dict(patient_records, orient="index")
    df.index.name = "patient_id"
    return df
