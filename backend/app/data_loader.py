"""Memory-safe loader for precomputed lightweight Phase 0-3 JSON and CSV outputs.

Raw TCGA matrices (HiSeqV2.gz, HumanMethylation450.gz, etc.) and dense .npz feature arrays
are strictly never loaded by this module.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from backend.app.config import Settings


class ReportDataError(Exception):
    """Raised when a required precomputed file is missing, unreadable, or malformed."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@lru_cache(maxsize=16)
def _read_json_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    """Read and parse a small JSON report, keyed by resolved path and mtime_ns."""
    del mtime_ns
    path = Path(path_str)
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ReportDataError(
            f"Malformed JSON in report artifact '{path.name}'.",
            status_code=500,
        ) from exc
    except OSError as exc:
        raise ReportDataError(
            f"Unable to read report artifact '{path.name}'.",
            status_code=503,
        ) from exc

    if not isinstance(data, dict):
        raise ReportDataError(
            f"Unexpected non-object JSON root in artifact '{path.name}'.",
            status_code=500,
        )
    return data


@lru_cache(maxsize=4)
def _read_assignments_cached(path_str: str, mtime_ns: int) -> List[Dict[str, Any]]:
    """Read only patient_id and early_kmeans_k4 from cluster_assignments_4omics.csv."""
    del mtime_ns
    path = Path(path_str)
    required_cols = {"patient_id", "early_kmeans_k4"}
    records: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
                raise ReportDataError(
                    f"Required columns missing in cluster assignment table '{path.name}'.",
                    status_code=500,
                )
            for row in reader:
                try:
                    raw_label = int(row["early_kmeans_k4"])
                except (TypeError, ValueError) as exc:
                    raise ReportDataError(
                        f"Invalid integer cluster label encountered in '{path.name}'.",
                        status_code=500,
                    ) from exc
                records.append(
                    {
                        "patient_id": str(row["patient_id"]).strip(),
                        "cluster_index": raw_label,
                        "cluster_label": f"Cluster {raw_label + 1}",
                    }
                )
    except ReportDataError:
        raise
    except OSError as exc:
        raise ReportDataError(
            f"Unable to read cluster assignment table '{path.name}'.",
            status_code=503,
        ) from exc

    if not records:
        raise ReportDataError(
            f"Cluster assignment table '{path.name}' contains no patient rows.",
            status_code=500,
        )
    return records


@dataclass(frozen=True)
class ReportDataLoader:
    """Stateless-friendly facade around cached lightweight report reads."""

    settings: Settings

    def load_json(self, filename: str) -> Dict[str, Any]:
        """Load an approved JSON report file safely without exposing internal host paths."""
        path = self.settings.report_path(filename)
        if not path.is_file():
            raise ReportDataError(
                f"Required report file '{filename}' is not available.",
                status_code=503,
            )
        stat = path.stat()
        return _read_json_cached(str(path), stat.st_mtime_ns)

    def load_cnv_weighted_assignments(self) -> List[Dict[str, Any]]:
        """Load minimal patient_id and k=4 cluster label records for CNV-weighted primary partition."""
        filename = "cluster_assignments_4omics.csv"
        path = self.settings.processed_path(filename)
        if not path.is_file():
            raise ReportDataError(
                f"Required cluster assignment file '{filename}' is not available.",
                status_code=503,
            )
        stat = path.stat()
        return _read_assignments_cached(str(path), stat.st_mtime_ns)

    def check_required_files(self) -> Dict[str, Dict[str, Any]]:
        """Inspect presence and readability of required report/artifact files without full load."""
        statuses: Dict[str, Dict[str, Any]] = {}
        for key, path in self.settings.required_report_files.items():
            exists = path.is_file()
            size_bytes = path.stat().st_size if exists else None
            statuses[key] = {
                "filename": path.name,
                "available": exists,
                "size_bytes": size_bytes,
            }
        return statuses
