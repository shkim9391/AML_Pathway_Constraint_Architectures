"""
01_download_and_inventory_data.py

Project:
Mechanistic OU–Lévy–Branching Modeling of Molecular-to-Ecological
Cancer Evolution

Purpose
-------
Inventory already-downloaded GSE235063 and GSE235923 files and identify:

- raw count matrices;
- feature/gene tables;
- barcode/cell tables;
- sample and patient metadata;
- processed single-cell objects;
- compressed archives;
- directory structure;
- likely patient/stage/subtype information encoded in filenames;
- files requiring later extraction or inspection.

The script does not modify the source files.

Inputs
------
/Molecular_Pathways_OU_Levy_Model/
    GSE235063/GSE235063_RAW
    GSE235923/GSE235923_RAW

Outputs
-------
<PROJECT_ROOT>/inventory/

    all_files_inventory.csv
    dataset_summary.csv
    candidate_data_files.csv
    archive_contents.csv
    hdf5_inventory.csv
    text_table_inventory.csv
    mtx_inventory.csv
    filename_tokens.csv
    inventory_report.json
    inventory_report.md
    inventory_warnings.log

Run
---
python -m pip install tabulate

/Molecular_Pathways_OU_Levy_Model

python 01_download_and_inventory_data.py

Optional:
python 01_download_and_inventory_data.py \
    --project-root /Molecular_Pathways_OU_Levy_Model
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
import re
import sys
import tarfile
import zipfile

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_PROJECT_ROOT = Path(
    "/Molecular_Pathways_OU_Levy_Model"
)

DATASET_RELATIVE_PATHS = {
    "GSE235063": Path("GSE235063/GSE235063_RAW"),
    "GSE235923": Path("GSE235923/GSE235923_RAW"),
}

TEXT_SUFFIXES = {
    ".csv",
    ".tsv",
    ".txt",
    ".tab",
    ".data",
    ".metadata",
}

HDF5_SUFFIXES = {
    ".h5",
    ".hdf5",
    ".h5ad",
    ".loom",
}

MATRIX_SUFFIXES = {
    ".mtx",
}

ARCHIVE_SUFFIXES = {
    ".zip",
    ".tar",
    ".tgz",
    ".gz",
    ".bz2",
    ".xz",
}

COMMON_SINGLE_CELL_TOKENS = {
    "matrix",
    "counts",
    "count",
    "expression",
    "expr",
    "barcodes",
    "barcode",
    "features",
    "genes",
    "gene",
    "metadata",
    "meta",
    "annotation",
    "annotations",
    "cell",
    "cells",
    "sample",
    "samples",
    "patient",
    "patients",
    "cluster",
    "clusters",
    "seurat",
    "scanpy",
    "anndata",
    "h5ad",
    "loom",
    "filtered",
    "raw",
}

STAGE_TOKENS = {
    "diagnosis": ["diagnosis", "diag", "dx", "presentation", "initial"],
    "relapse": ["relapse", "relapsed", "rel", "recurrence", "recurrent"],
    "remission": ["remission", "rem", "cr", "complete_remission"],
    "end_of_induction": [
        "end_of_induction",
        "end-induction",
        "eoi",
        "post_induction",
        "post-induction",
    ],
    "post_treatment": [
        "post_treatment",
        "post-treatment",
        "posttherapy",
        "post_therapy",
        "treated",
    ],
    "pre_treatment": [
        "pre_treatment",
        "pre-treatment",
        "pretreatment",
        "untreated",
    ],
}

LIKELY_METADATA_TOKENS = {
    "metadata",
    "meta",
    "annotation",
    "annotations",
    "clinical",
    "phenotype",
    "pheno",
    "sample_info",
    "sampleinfo",
    "cell_info",
    "cellinfo",
    "manifest",
}

LIKELY_MATRIX_TOKENS = {
    "matrix",
    "counts",
    "count",
    "expression",
    "expr",
    "normalized",
    "raw",
}

LIKELY_BARCODE_TOKENS = {
    "barcode",
    "barcodes",
    "cell",
    "cells",
}

LIKELY_FEATURE_TOKENS = {
    "feature",
    "features",
    "gene",
    "genes",
}


# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------

@dataclass
class FileRecord:
    dataset: str
    root_directory: str
    relative_path: str
    filename: str
    parent_directory: str
    suffix: str
    compound_suffix: str
    file_size_bytes: int
    file_size_mb: float
    modified_time: str
    sha256_first_1mb: str
    detected_category: str
    likely_role: str
    compressed: bool
    patient_tokens: str
    stage_tokens: str
    sample_tokens: str


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

def configure_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("inventory")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def normalize_name(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[\s\-\.]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def get_compound_suffix(path: Path) -> str:
    suffixes = path.suffixes
    if not suffixes:
        return ""
    return "".join(suffixes).lower()


def is_hidden(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def safe_modified_time(path: Path) -> str:
    try:
        timestamp = path.stat().st_mtime
        return datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")
    except OSError:
        return ""


def sha256_first_chunk(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Compute SHA256 of only the first 1 MB.

    This is intended as a lightweight file fingerprint, not as a complete
    integrity checksum.
    """
    hasher = hashlib.sha256()

    try:
        with path.open("rb") as handle:
            chunk = handle.read(chunk_size)
            hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return ""


def detect_compression(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.endswith(".gz")
        or name.endswith(".bz2")
        or name.endswith(".xz")
        or name.endswith(".zip")
        or name.endswith(".tgz")
        or name.endswith(".tar")
        or name.endswith(".tar.gz")
    )


def tokenize_filename(path: Path) -> list[str]:
    stem = path.name.lower()

    for suffix in path.suffixes:
        if stem.endswith(suffix.lower()):
            stem = stem[: -len(suffix)]

    tokens = re.split(r"[^a-z0-9]+", stem)
    return [token for token in tokens if token]


def identify_stage_tokens(path: Path) -> list[str]:
    normalized = normalize_name(path.name)
    found = []

    for stage, aliases in STAGE_TOKENS.items():
        for alias in aliases:
            alias_normalized = normalize_name(alias)

            if re.search(
                rf"(^|_){re.escape(alias_normalized)}($|_)",
                normalized,
            ):
                found.append(stage)
                break

    return sorted(set(found))


def identify_patient_tokens(path: Path) -> list[str]:
    """
    Detect likely patient identifiers conservatively.

    Examples:
    - patient01
    - patient_01
    - pt12
    - p001
    - AML001
    - AML_001
    """
    name = normalize_name(path.name)

    patterns = [
        r"\bpatient_?[a-z0-9]+\b",
        r"\bpt_?[0-9]+\b",
        r"\bp_?[0-9]{2,4}\b",
        r"\baml_?[0-9]{2,5}\b",
        r"\bpedaml_?[0-9]{2,5}\b",
    ]

    found = []

    for pattern in patterns:
        matches = re.findall(pattern, name, flags=re.IGNORECASE)
        found.extend(matches)

    return sorted(set(found))


def identify_sample_tokens(path: Path) -> list[str]:
    """
    Detect common GEO, sequencing, and sample accessions.
    """
    text = path.name.upper()

    patterns = [
        r"GSM\d+",
        r"GSE\d+",
        r"SRR\d+",
        r"SRS\d+",
        r"SRX\d+",
        r"ERR\d+",
        r"ERS\d+",
        r"ERX\d+",
        r"SAMPLE[_\-]?\d+",
    ]

    found = []

    for pattern in patterns:
        found.extend(re.findall(pattern, text))

    return sorted(set(found))


def detect_category(path: Path) -> str:
    name = path.name.lower()
    suffix = path.suffix.lower()
    compound_suffix = get_compound_suffix(path)

    if path.is_dir():
        return "directory"

    if (
        name.endswith(".tar.gz")
        or suffix in {".zip", ".tar", ".tgz"}
    ):
        return "archive"

    if suffix == ".gz" and not name.endswith(".mtx.gz"):
        return "gzip_compressed_file"

    if name.endswith(".mtx") or name.endswith(".mtx.gz"):
        return "matrix_market"

    if suffix in HDF5_SUFFIXES:
        return "hdf5_or_single_cell_object"

    if suffix in TEXT_SUFFIXES or any(
        name.endswith(ext + ".gz") for ext in TEXT_SUFFIXES
    ):
        return "text_table_or_text"

    if compound_suffix.endswith(".rds"):
        return "r_serialized_object"

    if suffix in {".rds", ".rda", ".rdata"}:
        return "r_serialized_object"

    if suffix in {".pkl", ".pickle", ".joblib"}:
        return "python_serialized_object"

    if suffix in {".pdf", ".docx", ".xlsx", ".xls"}:
        return "documentation_or_spreadsheet"

    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".svg"}:
        return "image"

    return "other"


def infer_likely_role(path: Path) -> str:
    normalized = normalize_name(path.name)
    tokens = set(tokenize_filename(path))
    suffix = path.suffix.lower()

    if normalized.endswith("barcodes_tsv") or "barcodes" in tokens:
        return "cell_barcodes"

    if normalized.endswith("features_tsv") or "features" in tokens:
        return "gene_features"

    if normalized.endswith("genes_tsv") or "genes" in tokens:
        return "gene_features"

    if normalized.endswith("matrix_mtx") or "matrix" in tokens:
        return "expression_matrix"

    if tokens & LIKELY_METADATA_TOKENS:
        return "metadata_or_annotations"

    if tokens & LIKELY_BARCODE_TOKENS and suffix in TEXT_SUFFIXES:
        return "cell_barcodes_or_cell_metadata"

    if tokens & LIKELY_FEATURE_TOKENS and suffix in TEXT_SUFFIXES:
        return "gene_features_or_gene_metadata"

    if tokens & LIKELY_MATRIX_TOKENS:
        return "expression_or_count_data"

    if suffix == ".h5ad":
        return "anndata_object"

    if suffix == ".loom":
        return "loom_single_cell_object"

    if suffix in {".h5", ".hdf5"}:
        return "hdf5_data_object"

    if suffix in {".rds", ".rda", ".rdata"}:
        return "r_or_seurat_object"

    if suffix in {".xlsx", ".xls"}:
        return "spreadsheet_metadata_or_results"

    return "unclassified"


def open_text_file(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, mode="rt", encoding="utf-8", errors="replace")

    return path.open(mode="r", encoding="utf-8", errors="replace")


def sniff_delimiter(path: Path) -> Optional[str]:
    try:
        with open_text_file(path) as handle:
            sample = handle.read(8192)

        if not sample.strip():
            return None

        dialect = csv.Sniffer().sniff(
            sample,
            delimiters=[",", "\t", ";", "|"],
        )
        return dialect.delimiter

    except Exception:
        suffix = path.suffix.lower()

        if suffix == ".csv" or path.name.lower().endswith(".csv.gz"):
            return ","

        if suffix in {".tsv", ".tab"} or path.name.lower().endswith(
            (".tsv.gz", ".tab.gz")
        ):
            return "\t"

        return None


def count_text_lines(path: Path, max_lines: Optional[int] = None) -> int:
    count = 0

    try:
        with open_text_file(path) as handle:
            for count, _ in enumerate(handle, start=1):
                if max_lines is not None and count >= max_lines:
                    break

        return count

    except Exception:
        return -1


def safe_json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): safe_json_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [safe_json_value(item) for item in value]

    if pd.isna(value):
        return None

    return value


# ---------------------------------------------------------------------
# Inventory functions
# ---------------------------------------------------------------------

def inventory_files(
    dataset: str,
    root: Path,
    logger: logging.Logger,
) -> list[FileRecord]:
    records: list[FileRecord] = []

    if not root.exists():
        logger.error("Dataset directory does not exist: %s", root)
        return records

    logger.info("Scanning %s: %s", dataset, root)

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        if is_hidden(path.relative_to(root)):
            continue

        try:
            stat = path.stat()
        except OSError as exc:
            logger.warning("Could not stat %s: %s", path, exc)
            continue

        records.append(
            FileRecord(
                dataset=dataset,
                root_directory=str(root),
                relative_path=str(path.relative_to(root)),
                filename=path.name,
                parent_directory=str(path.parent.relative_to(root)),
                suffix=path.suffix.lower(),
                compound_suffix=get_compound_suffix(path),
                file_size_bytes=stat.st_size,
                file_size_mb=round(stat.st_size / (1024**2), 6),
                modified_time=safe_modified_time(path),
                sha256_first_1mb=sha256_first_chunk(path),
                detected_category=detect_category(path),
                likely_role=infer_likely_role(path),
                compressed=detect_compression(path),
                patient_tokens=";".join(identify_patient_tokens(path)),
                stage_tokens=";".join(identify_stage_tokens(path)),
                sample_tokens=";".join(identify_sample_tokens(path)),
            )
        )

    logger.info(
        "%s: found %d files totaling %.2f GB",
        dataset,
        len(records),
        sum(record.file_size_bytes for record in records) / (1024**3),
    )

    return records


def inspect_text_table(
    path: Path,
    dataset: str,
    root: Path,
    logger: logging.Logger,
    max_preview_rows: int = 5,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "dataset": dataset,
        "relative_path": str(path.relative_to(root)),
        "filename": path.name,
        "delimiter": None,
        "estimated_rows": None,
        "n_preview_rows": 0,
        "n_columns": None,
        "column_names": "",
        "first_column_values": "",
        "read_status": "not_read",
        "error": "",
    }

    delimiter = sniff_delimiter(path)
    result["delimiter"] = repr(delimiter) if delimiter else None

    try:
        if path.stat().st_size <= 500 * 1024 * 1024:
            line_count = count_text_lines(path)
            result["estimated_rows"] = (
                max(line_count - 1, 0)
                if line_count >= 0
                else None
            )
        else:
            result["estimated_rows"] = "skipped_large_file"

        read_kwargs: dict[str, Any] = {
            "nrows": max_preview_rows,
            "compression": "infer",
            "engine": "python",
        }

        if delimiter:
            read_kwargs["sep"] = delimiter
        else:
            read_kwargs["sep"] = None

        preview = pd.read_csv(path, **read_kwargs)

        result["n_preview_rows"] = len(preview)
        result["n_columns"] = len(preview.columns)
        result["column_names"] = ";".join(
            str(column) for column in preview.columns
        )

        if len(preview.columns) > 0:
            first_column = preview.iloc[:, 0].astype(str).head(5)
            result["first_column_values"] = ";".join(first_column)

        result["read_status"] = "success"

    except Exception as exc:
        result["read_status"] = "failed"
        result["error"] = str(exc)
        logger.warning("Could not inspect text table %s: %s", path, exc)

    return result


def inspect_matrix_market(
    path: Path,
    dataset: str,
    root: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "dataset": dataset,
        "relative_path": str(path.relative_to(root)),
        "filename": path.name,
        "n_rows": None,
        "n_columns": None,
        "n_nonzero": None,
        "matrix_format": "",
        "read_status": "not_read",
        "error": "",
    }

    try:
        with open_text_file(path) as handle:
            header = handle.readline().strip()
            result["matrix_format"] = header

            dimensions_line = None

            for line in handle:
                stripped = line.strip()

                if not stripped or stripped.startswith("%"):
                    continue

                dimensions_line = stripped
                break

        if dimensions_line:
            values = dimensions_line.split()

            if len(values) >= 3:
                result["n_rows"] = int(values[0])
                result["n_columns"] = int(values[1])
                result["n_nonzero"] = int(values[2])

        result["read_status"] = "success"

    except Exception as exc:
        result["read_status"] = "failed"
        result["error"] = str(exc)
        logger.warning("Could not inspect Matrix Market file %s: %s", path, exc)

    return result


def inspect_archive(
    path: Path,
    dataset: str,
    root: Path,
    logger: logging.Logger,
    max_members: int = 5000,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    try:
        name = path.name.lower()

        if name.endswith(".zip"):
            with zipfile.ZipFile(path, mode="r") as archive:
                members = archive.infolist()

                for member in members[:max_members]:
                    rows.append(
                        {
                            "dataset": dataset,
                            "archive_relative_path": str(path.relative_to(root)),
                            "member_name": member.filename,
                            "member_size_bytes": member.file_size,
                            "member_compressed_size_bytes": member.compress_size,
                            "truncated_archive_listing": len(members) > max_members,
                        }
                    )

        elif (
            name.endswith(".tar")
            or name.endswith(".tgz")
            or name.endswith(".tar.gz")
        ):
            with tarfile.open(path, mode="r:*") as archive:
                members = archive.getmembers()

                for member in members[:max_members]:
                    rows.append(
                        {
                            "dataset": dataset,
                            "archive_relative_path": str(path.relative_to(root)),
                            "member_name": member.name,
                            "member_size_bytes": member.size,
                            "member_compressed_size_bytes": None,
                            "truncated_archive_listing": len(members) > max_members,
                        }
                    )

    except Exception as exc:
        logger.warning("Could not inspect archive %s: %s", path, exc)
        rows.append(
            {
                "dataset": dataset,
                "archive_relative_path": str(path.relative_to(root)),
                "member_name": "",
                "member_size_bytes": None,
                "member_compressed_size_bytes": None,
                "truncated_archive_listing": False,
                "error": str(exc),
            }
        )

    return rows


def inspect_hdf5(
    path: Path,
    dataset: str,
    root: Path,
    logger: logging.Logger,
    max_items: int = 500,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    try:
        import h5py
    except ImportError:
        logger.warning(
            "h5py is not installed; skipping HDF5 inspection. "
            "Install with: pip install h5py"
        )
        return rows

    try:
        with h5py.File(path, mode="r") as handle:
            counter = 0

            def visitor(name: str, obj: Any) -> None:
                nonlocal counter

                if counter >= max_items:
                    return

                row = {
                    "dataset": dataset,
                    "relative_path": str(path.relative_to(root)),
                    "hdf5_key": name,
                    "object_type": type(obj).__name__,
                    "shape": "",
                    "dtype": "",
                    "truncated_hdf5_listing": False,
                }

                if hasattr(obj, "shape"):
                    row["shape"] = str(obj.shape)

                if hasattr(obj, "dtype"):
                    row["dtype"] = str(obj.dtype)

                rows.append(row)
                counter += 1

            handle.visititems(visitor)

            if counter >= max_items:
                for row in rows:
                    row["truncated_hdf5_listing"] = True

    except Exception as exc:
        logger.warning("Could not inspect HDF5 file %s: %s", path, exc)
        rows.append(
            {
                "dataset": dataset,
                "relative_path": str(path.relative_to(root)),
                "hdf5_key": "",
                "object_type": "",
                "shape": "",
                "dtype": "",
                "truncated_hdf5_listing": False,
                "error": str(exc),
            }
        )

    return rows


def collect_filename_tokens(
    records: Iterable[FileRecord],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for record in records:
        tokens = tokenize_filename(Path(record.filename))

        for token in tokens:
            rows.append(
                {
                    "dataset": record.dataset,
                    "relative_path": record.relative_path,
                    "filename": record.filename,
                    "token": token,
                    "recognized_single_cell_token": (
                        token in COMMON_SINGLE_CELL_TOKENS
                    ),
                }
            )

    return pd.DataFrame(rows)


def find_10x_groups(
    inventory_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Identify directories containing Matrix Market + barcode + feature files.
    """
    if inventory_df.empty:
        return pd.DataFrame()

    grouped_rows = []

    for (dataset, parent), group in inventory_df.groupby(
        ["dataset", "parent_directory"],
        dropna=False,
    ):
        roles = set(group["likely_role"].astype(str))
        filenames = group["filename"].astype(str).str.lower().tolist()

        has_matrix = (
            "expression_matrix" in roles
            or any("matrix.mtx" in filename for filename in filenames)
        )

        has_barcodes = (
            "cell_barcodes" in roles
            or any("barcode" in filename for filename in filenames)
        )

        has_features = (
            "gene_features" in roles
            or any(
                "feature" in filename or "genes.tsv" in filename
                for filename in filenames
            )
        )

        grouped_rows.append(
            {
                "dataset": dataset,
                "parent_directory": parent,
                "has_matrix": has_matrix,
                "has_barcodes": has_barcodes,
                "has_features_or_genes": has_features,
                "likely_complete_10x_bundle": (
                    has_matrix and has_barcodes and has_features
                ),
                "n_files": len(group),
                "filenames": ";".join(sorted(group["filename"].astype(str))),
            }
        )

    return pd.DataFrame(grouped_rows)


# ---------------------------------------------------------------------
# Summary and reporting
# ---------------------------------------------------------------------

def create_dataset_summary(
    inventory_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for dataset, group in inventory_df.groupby("dataset"):
        category_counts = Counter(group["detected_category"])
        role_counts = Counter(group["likely_role"])

        rows.append(
            {
                "dataset": dataset,
                "n_files": len(group),
                "total_size_bytes": int(group["file_size_bytes"].sum()),
                "total_size_gb": round(
                    group["file_size_bytes"].sum() / (1024**3),
                    4,
                ),
                "n_compressed_files": int(group["compressed"].sum()),
                "n_matrix_market": category_counts.get(
                    "matrix_market",
                    0,
                ),
                "n_hdf5_objects": category_counts.get(
                    "hdf5_or_single_cell_object",
                    0,
                ),
                "n_text_files": category_counts.get(
                    "text_table_or_text",
                    0,
                ),
                "n_archives": (
                    category_counts.get("archive", 0)
                    + category_counts.get("gzip_compressed_file", 0)
                ),
                "n_expression_candidates": (
                    role_counts.get("expression_matrix", 0)
                    + role_counts.get("expression_or_count_data", 0)
                    + role_counts.get("anndata_object", 0)
                    + role_counts.get("hdf5_data_object", 0)
                    + role_counts.get("r_or_seurat_object", 0)
                ),
                "n_metadata_candidates": role_counts.get(
                    "metadata_or_annotations",
                    0,
                ),
                "n_files_with_patient_tokens": int(
                    group["patient_tokens"].fillna("").ne("").sum()
                ),
                "n_files_with_stage_tokens": int(
                    group["stage_tokens"].fillna("").ne("").sum()
                ),
                "n_files_with_sample_tokens": int(
                    group["sample_tokens"].fillna("").ne("").sum()
                ),
            }
        )

    return pd.DataFrame(rows)


def select_candidate_data_files(
    inventory_df: pd.DataFrame,
) -> pd.DataFrame:
    candidate_roles = {
        "cell_barcodes",
        "cell_barcodes_or_cell_metadata",
        "gene_features",
        "gene_features_or_gene_metadata",
        "expression_matrix",
        "expression_or_count_data",
        "metadata_or_annotations",
        "anndata_object",
        "loom_single_cell_object",
        "hdf5_data_object",
        "r_or_seurat_object",
        "spreadsheet_metadata_or_results",
    }

    mask = (
        inventory_df["likely_role"].isin(candidate_roles)
        | inventory_df["patient_tokens"].fillna("").ne("")
        | inventory_df["stage_tokens"].fillna("").ne("")
        | inventory_df["sample_tokens"].fillna("").ne("")
    )

    columns = [
        "dataset",
        "relative_path",
        "filename",
        "file_size_mb",
        "detected_category",
        "likely_role",
        "patient_tokens",
        "stage_tokens",
        "sample_tokens",
    ]

    return (
        inventory_df.loc[mask, columns]
        .sort_values(
            ["dataset", "likely_role", "relative_path"],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def write_markdown_report(
    output_path: Path,
    project_root: Path,
    dataset_summary_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    tenx_df: pd.DataFrame,
    text_df: pd.DataFrame,
    mtx_df: pd.DataFrame,
    hdf5_df: pd.DataFrame,
) -> None:
    lines: list[str] = []

    lines.append("# Molecular Pathways OU–Lévy Project: Data Inventory")
    lines.append("")
    lines.append(
        f"Generated: {datetime.now().isoformat(timespec='seconds')}"
    )
    lines.append("")
    lines.append(f"Project root: `{project_root}`")
    lines.append("")

    lines.append("## Dataset summary")
    lines.append("")

    if dataset_summary_df.empty:
        lines.append("No dataset files were found.")
    else:
        lines.append(dataset_summary_df.to_markdown(index=False))

    lines.append("")
    lines.append("## Detected file categories")
    lines.append("")

    if not inventory_df.empty:
        category_table = (
            inventory_df.groupby(
                ["dataset", "detected_category"],
                as_index=False,
            )
            .size()
            .rename(columns={"size": "n_files"})
        )
        lines.append(category_table.to_markdown(index=False))
    else:
        lines.append("No files available.")

    lines.append("")
    lines.append("## Likely data roles")
    lines.append("")

    if not inventory_df.empty:
        role_table = (
            inventory_df.groupby(
                ["dataset", "likely_role"],
                as_index=False,
            )
            .size()
            .rename(columns={"size": "n_files"})
        )
        lines.append(role_table.to_markdown(index=False))
    else:
        lines.append("No files available.")

    lines.append("")
    lines.append("## Candidate expression and metadata files")
    lines.append("")

    if candidates_df.empty:
        lines.append("No candidate files were automatically identified.")
    else:
        lines.append(
            candidates_df.head(100).to_markdown(index=False)
        )

        if len(candidates_df) > 100:
            lines.append("")
            lines.append(
                f"Only the first 100 of {len(candidates_df)} candidate "
                "files are shown here. See `candidate_data_files.csv`."
            )

    lines.append("")
    lines.append("## Potential 10x-style directory bundles")
    lines.append("")

    if tenx_df.empty:
        lines.append("No directories were evaluated.")
    else:
        likely_tenx = tenx_df.loc[
            tenx_df["likely_complete_10x_bundle"]
        ]

        if likely_tenx.empty:
            lines.append(
                "No complete matrix/barcode/feature bundles were "
                "automatically detected."
            )
        else:
            lines.append(
                likely_tenx[
                    [
                        "dataset",
                        "parent_directory",
                        "n_files",
                        "likely_complete_10x_bundle",
                    ]
                ].to_markdown(index=False)
            )

    lines.append("")
    lines.append("## Matrix Market files")
    lines.append("")

    if mtx_df.empty:
        lines.append("No Matrix Market files were detected.")
    else:
        lines.append(mtx_df.to_markdown(index=False))

    lines.append("")
    lines.append("## Text-table previews")
    lines.append("")

    if text_df.empty:
        lines.append("No text tables were inspected.")
    else:
        columns = [
            "dataset",
            "relative_path",
            "estimated_rows",
            "n_columns",
            "column_names",
            "read_status",
        ]

        existing_columns = [
            column for column in columns if column in text_df.columns
        ]

        lines.append(
            text_df[existing_columns].head(50).to_markdown(index=False)
        )

        if len(text_df) > 50:
            lines.append("")
            lines.append(
                f"Only the first 50 of {len(text_df)} inspected text "
                "files are shown. See `text_table_inventory.csv`."
            )

    lines.append("")
    lines.append("## HDF5/H5AD contents")
    lines.append("")

    if hdf5_df.empty:
        lines.append(
            "No HDF5 content was recorded, or `h5py` was unavailable."
        )
    else:
        lines.append(hdf5_df.head(100).to_markdown(index=False))

        if len(hdf5_df) > 100:
            lines.append("")
            lines.append(
                f"Only the first 100 of {len(hdf5_df)} HDF5 entries "
                "are shown. See `hdf5_inventory.csv`."
            )

    lines.append("")
    lines.append("## Interpretation notes")
    lines.append("")
    lines.append(
        "- Files labeled `expression_matrix`, "
        "`expression_or_count_data`, `anndata_object`, "
        "`hdf5_data_object`, or `r_or_seurat_object` are the primary "
        "candidates for expression data."
    )
    lines.append(
        "- Files labeled `metadata_or_annotations` are the primary "
        "candidates for patient, stage, cell-type, and clinical metadata."
    )
    lines.append(
        "- A complete 10x bundle normally contains a matrix file, "
        "a barcode file, and a feature or gene file."
    )
    lines.append(
        "- Filename-based patient and stage assignments are preliminary "
        "and must be validated against authoritative metadata."
    )
    lines.append(
        "- The next script should build an explicit patient–sample–stage "
        "manifest rather than relying on filenames alone."
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inventory extracted GSE235063 and GSE235923 single-cell "
            "dataset files."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
        help=(
            "Project root containing GSE235063 and GSE235923 directories."
        ),
    )

    parser.add_argument(
        "--max-text-files",
        type=int,
        default=200,
        help=(
            "Maximum number of text-like files per dataset to inspect. "
            "Default: 200."
        ),
    )

    parser.add_argument(
        "--max-hdf5-items",
        type=int,
        default=500,
        help=(
            "Maximum number of HDF5 keys to record per file. "
            "Default: 500."
        ),
    )

    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    project_root = args.project_root.expanduser().resolve()
    output_dir = project_root / "inventory"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = configure_logging(
        output_dir / "inventory_warnings.log"
    )

    logger.info("Project root: %s", project_root)
    logger.info("Inventory output: %s", output_dir)

    all_records: list[FileRecord] = []
    text_rows: list[dict[str, Any]] = []
    mtx_rows: list[dict[str, Any]] = []
    archive_rows: list[dict[str, Any]] = []
    hdf5_rows: list[dict[str, Any]] = []

    missing_directories: list[str] = []

    for dataset, relative_path in DATASET_RELATIVE_PATHS.items():
        dataset_root = project_root / relative_path

        if not dataset_root.exists():
            missing_directories.append(str(dataset_root))
            logger.error(
                "Missing expected dataset directory: %s",
                dataset_root,
            )
            continue

        records = inventory_files(
            dataset=dataset,
            root=dataset_root,
            logger=logger,
        )
        all_records.extend(records)

        text_candidates = []
        hdf5_candidates = []
        mtx_candidates = []
        archive_candidates = []

        for record in records:
            path = dataset_root / record.relative_path

            if record.detected_category == "text_table_or_text":
                text_candidates.append(path)

            elif record.detected_category == "matrix_market":
                mtx_candidates.append(path)

            elif (
                record.detected_category
                == "hdf5_or_single_cell_object"
            ):
                hdf5_candidates.append(path)

            elif record.detected_category == "archive":
                archive_candidates.append(path)

        logger.info(
            "%s: inspecting %d text files, %d MTX files, "
            "%d HDF5 files, and %d archives",
            dataset,
            min(len(text_candidates), args.max_text_files),
            len(mtx_candidates),
            len(hdf5_candidates),
            len(archive_candidates),
        )

        for path in text_candidates[: args.max_text_files]:
            text_rows.append(
                inspect_text_table(
                    path=path,
                    dataset=dataset,
                    root=dataset_root,
                    logger=logger,
                )
            )

        for path in mtx_candidates:
            mtx_rows.append(
                inspect_matrix_market(
                    path=path,
                    dataset=dataset,
                    root=dataset_root,
                    logger=logger,
                )
            )

        for path in hdf5_candidates:
            hdf5_rows.extend(
                inspect_hdf5(
                    path=path,
                    dataset=dataset,
                    root=dataset_root,
                    logger=logger,
                    max_items=args.max_hdf5_items,
                )
            )

        for path in archive_candidates:
            archive_rows.extend(
                inspect_archive(
                    path=path,
                    dataset=dataset,
                    root=dataset_root,
                    logger=logger,
                )
            )

    if not all_records:
        logger.error(
            "No files were inventoried. Check the project root and "
            "dataset directory paths."
        )

        report = {
            "project_root": str(project_root),
            "missing_directories": missing_directories,
            "n_files": 0,
            "status": "no_files_found",
        }

        with (output_dir / "inventory_report.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(report, handle, indent=2)

        return 1

    inventory_df = pd.DataFrame(
        [asdict(record) for record in all_records]
    ).sort_values(
        ["dataset", "relative_path"],
        kind="stable",
    )

    dataset_summary_df = create_dataset_summary(inventory_df)
    candidates_df = select_candidate_data_files(inventory_df)
    filename_tokens_df = collect_filename_tokens(all_records)
    tenx_df = find_10x_groups(inventory_df)

    text_df = pd.DataFrame(text_rows)
    mtx_df = pd.DataFrame(mtx_rows)
    archive_df = pd.DataFrame(archive_rows)
    hdf5_df = pd.DataFrame(hdf5_rows)

    inventory_df.to_csv(
        output_dir / "all_files_inventory.csv",
        index=False,
    )

    dataset_summary_df.to_csv(
        output_dir / "dataset_summary.csv",
        index=False,
    )

    candidates_df.to_csv(
        output_dir / "candidate_data_files.csv",
        index=False,
    )

    filename_tokens_df.to_csv(
        output_dir / "filename_tokens.csv",
        index=False,
    )

    tenx_df.to_csv(
        output_dir / "tenx_directory_inventory.csv",
        index=False,
    )

    text_df.to_csv(
        output_dir / "text_table_inventory.csv",
        index=False,
    )

    mtx_df.to_csv(
        output_dir / "mtx_inventory.csv",
        index=False,
    )

    archive_df.to_csv(
        output_dir / "archive_contents.csv",
        index=False,
    )

    hdf5_df.to_csv(
        output_dir / "hdf5_inventory.csv",
        index=False,
    )

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(project_root),
        "output_directory": str(output_dir),
        "dataset_paths": {
            dataset: str(project_root / relative_path)
            for dataset, relative_path in DATASET_RELATIVE_PATHS.items()
        },
        "missing_directories": missing_directories,
        "n_files_total": int(len(inventory_df)),
        "total_size_gb": round(
            inventory_df["file_size_bytes"].sum() / (1024**3),
            4,
        ),
        "dataset_summary": dataset_summary_df.to_dict(
            orient="records"
        ),
        "n_candidate_data_files": int(len(candidates_df)),
        "n_text_files_inspected": int(len(text_df)),
        "n_matrix_market_files": int(len(mtx_df)),
        "n_hdf5_entries": int(len(hdf5_df)),
        "n_archive_members": int(len(archive_df)),
        "n_complete_10x_bundles": (
            int(tenx_df["likely_complete_10x_bundle"].sum())
            if not tenx_df.empty
            else 0
        ),
    }

    with (output_dir / "inventory_report.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            safe_json_value(report),
            handle,
            indent=2,
            ensure_ascii=False,
        )

    write_markdown_report(
        output_path=output_dir / "inventory_report.md",
        project_root=project_root,
        dataset_summary_df=dataset_summary_df,
        inventory_df=inventory_df,
        candidates_df=candidates_df,
        tenx_df=tenx_df,
        text_df=text_df,
        mtx_df=mtx_df,
        hdf5_df=hdf5_df,
    )

    logger.info("Inventory completed successfully.")
    logger.info(
        "Main report: %s",
        output_dir / "inventory_report.md",
    )
    logger.info(
        "Candidate files: %s",
        output_dir / "candidate_data_files.csv",
    )

    print("\nDataset summary:")
    print(dataset_summary_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
