"""
03_qc_and_harmonize_single_cell_data.py

Project
-------
Mechanistic OU–Lévy–Branching Modeling of Molecular-to-Ecological
Cancer Evolution

Purpose
-------
Load, validate, and harmonize the preferred processed single-cell
expression matrices for:

    - GSE235063
    - GSE235923

The script:

1. Reads the preferred sample manifest produced by
   02_build_patient_stage_metadata.py.
2. Loads each Matrix Market matrix as a sparse matrix.
3. Reads barcodes and gene/feature tables.
4. Converts expression matrices to cells x genes.
5. Preserves published GSE235063 cell metadata.
6. Attaches only sample-level metadata to GSE235923 cells.
7. Adds standardized sample, patient, stage, and dataset fields.
8. Generates globally unique cell identifiers.
9. Calculates basic per-cell QC metrics without filtering.
10. Concatenates samples within each dataset.
11. Writes harmonized AnnData files and QC summaries.

Important
---------
No cell-type or malignant-cell inference is performed for GSE235923.
That analysis belongs in a subsequent annotation script.

No aggressive QC filtering is performed. Published processed cells are
retained and descriptive QC flags are added.

Inputs
------
<PROJECT_ROOT>/metadata/preferred_processed_manifest.csv

Raw data paths are read directly from the manifest.

Outputs
-------
<PROJECT_ROOT>/processed/

    GSE235063_harmonized.h5ad
    GSE235063_malignant.h5ad
    GSE235063_nonmalignant.h5ad
    GSE235923_harmonized.h5ad

<PROJECT_ROOT>/qc/

    sample_loading_summary.csv
    sample_qc_summary.csv
    cell_annotation_summary.csv
    gene_identifier_summary.csv
    bundle_loading_issues.csv
    harmonization_report.md

Run
---
python -m pip install anndata scipy pandas numpy h5py

/Molecular_Pathways_OU_Levy_Model

python 03_qc_and_harmonize_single_cell_data.py

Dependencies
------------
python -m pip install anndata scipy pandas numpy h5py

Optional:
python -m pip install scanpy
"""

from __future__ import annotations

import argparse
import gzip
import logging
import re
import sys
from pathlib import Path
from typing import Any, Optional

import anndata as ad
import numpy as np
import pandas as pd

from scipy import sparse
from scipy.io import mmread


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_PROJECT_ROOT = Path(
    "/Molecular_Pathways_OU_Levy_Model"
)

DEFAULT_MANIFEST_RELATIVE_PATH = Path(
    "metadata/preferred_processed_manifest.csv"
)

DATASET_ORDER = [
    "GSE235063",
    "GSE235923",
]

STAGE_ORDER = {
    "diagnosis": 0,
    "end_of_induction": 1,
    "remission": 2,
    "relapse": 3,
    "unknown": 99,
}

# Descriptive QC flags only. Cells are not removed.
MIN_COUNTS_FLAG = 500
MIN_GENES_FLAG = 200
MAX_MITO_PERCENT_FLAG = 20.0

# Metadata columns expected from the manifest.
MANIFEST_REQUIRED_COLUMNS = {
    "dataset",
    "bundle_id",
    "gsm",
    "patient_id",
    "sample_label",
    "stage_code",
    "clinical_stage",
    "stage_order",
    "processing",
    "matrix_path",
    "barcodes_path",
    "genes_or_features_path",
    "metadata_path",
    "matrix_columns_cells",
    "valid_bundle",
}

# GSE235063 published metadata columns that are particularly important.
GSE235063_IMPORTANT_METADATA = [
    "Cell_Barcode",
    "GEO_ID",
    "Lambo_et_al_ID",
    "Patient_Sample",
    "Library_ID",
    "Counts",
    "Features",
    "Mitochondria_percent",
    "Classified_Celltype",
    "Seurat_Cluster",
    "Malignant",
    "Patient_ID",
    "Biopsy_Origin",
    "Age_Months",
    "Disease_free_days",
    "Clinical_Blast_Percent",
    "Expected_Driving_Aberration",
    "Subgroup",
    "Color_Subgroup",
    "Known_CNVs",
    "Treatment_Outcome",
    "nCount_RNA",
    "nFeature_RNA",
]


# =============================================================================
# Logging
# =============================================================================

def configure_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("harmonize")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(
        log_path,
        mode="w",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# =============================================================================
# Utility functions
# =============================================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load and harmonize GSE235063 and GSE235923 single-cell "
            "expression matrices."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
        help="Project root directory.",
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to preferred_processed_manifest.csv. "
            "Defaults to <project-root>/metadata/"
            "preferred_processed_manifest.csv."
        ),
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_ORDER,
        default=DATASET_ORDER,
        help="Datasets to process.",
    )

    parser.add_argument(
        "--skip-subsets",
        action="store_true",
        help=(
            "Do not write GSE235063 malignant and nonmalignant subset "
            "objects."
        ),
    )

    parser.add_argument(
        "--compression",
        choices=["gzip", "lzf", "none"],
        default="gzip",
        help="H5AD compression method. Default: gzip.",
    )

    return parser.parse_args()


def path_or_none(value: Any) -> Optional[Path]:
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()

    if not text:
        return None

    return Path(text).expanduser().resolve()


def open_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(
            path,
            mode="rt",
            encoding="utf-8",
            errors="replace",
        )

    return path.open(
        mode="r",
        encoding="utf-8",
        errors="replace",
    )


def open_binary(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, mode="rb")

    return path.open(mode="rb")


def sanitize_identifier(value: Any) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def make_unique_names(values: list[str]) -> list[str]:
    """
    Make strings unique while preserving their original order.

    Example:
        TP53, TP53, GAPDH
    becomes:
        TP53, TP53-1, GAPDH
    """
    counts: dict[str, int] = {}
    output: list[str] = []

    for value in values:
        value = str(value)

        if value not in counts:
            counts[value] = 0
            output.append(value)
        else:
            counts[value] += 1
            output.append(f"{value}-{counts[value]}")

    return output


def coerce_string_series(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna(pd.NA)


def first_nonmissing(series: pd.Series) -> Any:
    nonmissing = series.dropna()

    if nonmissing.empty:
        return pd.NA

    return nonmissing.iloc[0]


# =============================================================================
# Input readers
# =============================================================================

def read_barcodes(path: Path) -> pd.Index:
    table = pd.read_csv(
        path,
        sep="\t",
        header=None,
        compression="infer",
        dtype=str,
    )

    if table.shape[1] < 1:
        raise ValueError(f"No barcode column found in {path}")

    barcodes = table.iloc[:, 0].astype(str)

    if barcodes.duplicated().any():
        duplicate_count = int(barcodes.duplicated().sum())
        raise ValueError(
            f"{path} contains {duplicate_count} duplicated barcodes."
        )

    return pd.Index(barcodes, name="cell_barcode_original")


def detect_feature_columns(table: pd.DataFrame) -> dict[str, pd.Series]:
    """
    Standardize one-, two-, or three-column feature files.

    Common formats
    --------------
    GSE235063 genes.tsv:
        gene symbol

    or:
        gene_id    gene_symbol

    GSE235923 features.tsv:
        gene_id    gene_symbol    feature_type
    """
    n_columns = table.shape[1]

    if n_columns == 1:
        feature_id = table.iloc[:, 0].astype(str)
        gene_symbol = table.iloc[:, 0].astype(str)
        feature_type = pd.Series(
            ["Gene Expression"] * len(table),
            index=table.index,
            dtype="string",
        )

    elif n_columns == 2:
        feature_id = table.iloc[:, 0].astype(str)
        gene_symbol = table.iloc[:, 1].astype(str)
        feature_type = pd.Series(
            ["Gene Expression"] * len(table),
            index=table.index,
            dtype="string",
        )

    else:
        feature_id = table.iloc[:, 0].astype(str)
        gene_symbol = table.iloc[:, 1].astype(str)
        feature_type = table.iloc[:, 2].astype(str)

    # Replace missing or blank gene symbols with feature IDs.
    invalid_symbol = (
        gene_symbol.isna()
        | gene_symbol.astype(str).str.strip().eq("")
        | gene_symbol.astype(str).str.lower().eq("nan")
    )

    gene_symbol = gene_symbol.copy()
    gene_symbol.loc[invalid_symbol] = feature_id.loc[invalid_symbol]

    return {
        "feature_id": feature_id,
        "gene_symbol": gene_symbol,
        "feature_type": feature_type,
    }


def read_features(path: Path) -> pd.DataFrame:
    table = pd.read_csv(
        path,
        sep="\t",
        header=None,
        compression="infer",
        dtype=str,
    )

    if table.empty:
        raise ValueError(f"Feature table is empty: {path}")

    parsed = detect_feature_columns(table)

    var = pd.DataFrame(
        {
            "feature_id": parsed["feature_id"].astype(str).values,
            "gene_symbol": parsed["gene_symbol"].astype(str).values,
            "feature_type": parsed["feature_type"].astype(str).values,
        }
    )

    original_symbols = var["gene_symbol"].astype(str).tolist()
    unique_symbols = make_unique_names(original_symbols)

    var["gene_symbol_original"] = original_symbols
    var.index = pd.Index(
        unique_symbols,
        name="gene_symbol_unique",
    )

    var["gene_symbol_duplicated"] = (
        pd.Series(original_symbols).duplicated(keep=False).values
    )

    return var


def read_sparse_matrix(path: Path) -> sparse.csr_matrix:
    """
    Read a possibly gzipped Matrix Market file without converting it to
    a dense array.
    """
    with open_binary(path) as handle:
        matrix = mmread(handle)

    if not sparse.issparse(matrix):
        matrix = sparse.coo_matrix(matrix)

    matrix = matrix.tocsr()

    # Most matrices should contain raw integer counts. Preserve floating
    # values when they are not integer-like.
    if np.issubdtype(matrix.dtype, np.integer):
        matrix = matrix.astype(np.int32)
    else:
        if matrix.nnz > 0:
            values = matrix.data
            integer_like = np.allclose(
                values,
                np.round(values),
                rtol=0,
                atol=1e-8,
            )
        else:
            integer_like = True

        if integer_like:
            matrix.data = np.round(matrix.data)
            matrix = matrix.astype(np.int32)
        else:
            matrix = matrix.astype(np.float32)

    matrix.eliminate_zeros()

    return matrix


def orient_matrix(
    matrix: sparse.csr_matrix,
    n_barcodes: int,
    n_features: int,
) -> sparse.csr_matrix:
    """
    Return matrix in cells x genes orientation.
    """
    shape = matrix.shape

    if shape == (n_features, n_barcodes):
        return matrix.transpose().tocsr()

    if shape == (n_barcodes, n_features):
        return matrix.tocsr()

    raise ValueError(
        "Matrix dimensions do not match barcode and feature counts: "
        f"matrix={shape}, barcodes={n_barcodes}, features={n_features}"
    )


def read_published_metadata(
    path: Path,
    expected_barcodes: pd.Index,
) -> pd.DataFrame:
    metadata = pd.read_csv(
        path,
        sep="\t",
        compression="infer",
        low_memory=False,
    )

    if "Cell_Barcode" not in metadata.columns:
        raise ValueError(
            f"GSE235063 metadata lacks Cell_Barcode: {path}"
        )

    metadata["Cell_Barcode"] = metadata["Cell_Barcode"].astype(str)

    if metadata["Cell_Barcode"].duplicated().any():
        duplicate_count = int(
            metadata["Cell_Barcode"].duplicated().sum()
        )
        raise ValueError(
            f"{path} has {duplicate_count} duplicated metadata barcodes."
        )

    expected = pd.Index(
        expected_barcodes.astype(str),
        name="Cell_Barcode",
    )
    observed = pd.Index(
        metadata["Cell_Barcode"].astype(str),
        name="Cell_Barcode",
    )

    if len(metadata) != len(expected):
        raise ValueError(
            "Metadata and barcode row counts differ: "
            f"metadata={len(metadata)}, barcodes={len(expected)}"
        )

    if observed.equals(expected):
        aligned = metadata.copy()
    elif set(observed) == set(expected):
        aligned = (
            metadata
            .set_index("Cell_Barcode")
            .loc[expected]
            .reset_index()
        )
    else:
        missing_from_metadata = len(set(expected) - set(observed))
        extra_in_metadata = len(set(observed) - set(expected))

        raise ValueError(
            "Metadata barcodes do not match expression barcodes: "
            f"missing={missing_from_metadata}, "
            f"extra={extra_in_metadata}"
        )

    aligned.index = expected_barcodes

    return aligned


# =============================================================================
# QC calculations
# =============================================================================

def identify_mitochondrial_genes(var: pd.DataFrame) -> np.ndarray:
    symbols = pd.Index(var.index.astype(str)).str.upper()

    mito_mask = (
        symbols.str.startswith("MT-")
        | symbols.str.startswith("MT.")
    )

    return np.asarray(mito_mask, dtype=bool)


def calculate_basic_qc(
    adata: ad.AnnData,
) -> None:
    """
    Calculate descriptive QC metrics directly from the matrix.

    No cells are removed.
    """
    X = adata.X

    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
        adata.X = X

    X = X.tocsr()

    total_counts = np.asarray(X.sum(axis=1)).ravel()
    n_genes = np.asarray((X > 0).sum(axis=1)).ravel()

    mito_mask = identify_mitochondrial_genes(adata.var)

    if mito_mask.any():
        mitochondrial_counts = np.asarray(
            X[:, mito_mask].sum(axis=1)
        ).ravel()
    else:
        mitochondrial_counts = np.zeros(
            adata.n_obs,
            dtype=float,
        )

    percent_mito = np.divide(
        mitochondrial_counts * 100.0,
        total_counts,
        out=np.zeros_like(
            mitochondrial_counts,
            dtype=float,
        ),
        where=total_counts > 0,
    )

    adata.obs["total_counts_calculated"] = total_counts
    adata.obs["n_genes_by_counts_calculated"] = n_genes
    adata.obs["mitochondrial_counts_calculated"] = mitochondrial_counts
    adata.obs["pct_counts_mito_calculated"] = percent_mito

    adata.obs["qc_low_counts"] = (
        adata.obs["total_counts_calculated"] < MIN_COUNTS_FLAG
    )

    adata.obs["qc_low_features"] = (
        adata.obs["n_genes_by_counts_calculated"] < MIN_GENES_FLAG
    )

    adata.obs["qc_high_mito"] = (
        adata.obs["pct_counts_mito_calculated"]
        > MAX_MITO_PERCENT_FLAG
    )

    adata.obs["qc_pass_conservative"] = ~(
        adata.obs["qc_low_counts"]
        | adata.obs["qc_low_features"]
        | adata.obs["qc_high_mito"]
    )

    adata.var["mitochondrial_gene"] = mito_mask

    # Basic gene-level summaries.
    adata.var["n_cells_by_counts"] = np.asarray(
        (X > 0).sum(axis=0)
    ).ravel()

    adata.var["total_counts"] = np.asarray(
        X.sum(axis=0)
    ).ravel()


# =============================================================================
# Metadata harmonization
# =============================================================================

def attach_sample_level_fields(
    obs: pd.DataFrame,
    sample: pd.Series,
) -> pd.DataFrame:
    obs = obs.copy()

    obs["dataset"] = str(sample["dataset"])
    obs["gsm"] = str(sample["gsm"])
    obs["bundle_id"] = str(sample["bundle_id"])
    obs["analysis_patient_id"] = str(sample["patient_id"])
    obs["sample_label"] = str(sample["sample_label"])
    obs["clinical_stage"] = str(sample["clinical_stage"])
    obs["stage_code"] = str(sample["stage_code"])
    obs["stage_order"] = int(sample["stage_order"])
    obs["processing"] = str(sample["processing"])

    obs["longitudinal_sample_id"] = (
        obs["dataset"].astype(str)
        + "_"
        + obs["analysis_patient_id"].astype(str)
        + "_"
        + obs["clinical_stage"].astype(str)
    )

    return obs


def add_standardized_gse235063_fields(
    obs: pd.DataFrame,
) -> pd.DataFrame:
    obs = obs.copy()

    if "Malignant" in obs.columns:
        malignant_text = (
            obs["Malignant"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        malignant_map = {
            "malignant": "malignant",
            "normal": "nonmalignant",
        }

        obs["malignant_status"] = (
            malignant_text.map(malignant_map).fillna("unknown")
        )
    else:
        obs["malignant_status"] = "unknown"

    if "Classified_Celltype" in obs.columns:
        obs["published_cell_type"] = coerce_string_series(
            obs["Classified_Celltype"]
        )
    else:
        obs["published_cell_type"] = pd.NA

    if "Seurat_Cluster" in obs.columns:
        obs["published_cluster"] = coerce_string_series(
            obs["Seurat_Cluster"]
        )
    else:
        obs["published_cluster"] = pd.NA

    if "Expected_Driving_Aberration" in obs.columns:
        obs["driver_aberration"] = coerce_string_series(
            obs["Expected_Driving_Aberration"]
        )
    else:
        obs["driver_aberration"] = pd.NA

    if "Subgroup" in obs.columns:
        obs["molecular_subgroup"] = coerce_string_series(
            obs["Subgroup"]
        )
    else:
        obs["molecular_subgroup"] = pd.NA

    if "Treatment_Outcome" in obs.columns:
        obs["treatment_outcome"] = coerce_string_series(
            obs["Treatment_Outcome"]
        )
    else:
        obs["treatment_outcome"] = pd.NA

    if "Patient_ID" in obs.columns:
        obs["published_patient_id"] = coerce_string_series(
            obs["Patient_ID"]
        )
    else:
        obs["published_patient_id"] = pd.NA

    return obs


def add_gse235923_placeholder_fields(
    obs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add explicit placeholders showing that annotation has not yet been
    performed for GSE235923.
    """
    obs = obs.copy()

    obs["malignant_status"] = "not_annotated"
    obs["published_cell_type"] = pd.NA
    obs["published_cluster"] = pd.NA
    obs["driver_aberration"] = pd.NA
    obs["molecular_subgroup"] = pd.NA
    obs["treatment_outcome"] = pd.NA
    obs["published_patient_id"] = pd.NA

    return obs


def harmonize_obs_dtypes(obs: pd.DataFrame) -> pd.DataFrame:
    obs = obs.copy()

    categorical_columns = [
        "dataset",
        "gsm",
        "bundle_id",
        "analysis_patient_id",
        "sample_label",
        "clinical_stage",
        "stage_code",
        "processing",
        "longitudinal_sample_id",
        "malignant_status",
        "published_cell_type",
        "published_cluster",
        "driver_aberration",
        "molecular_subgroup",
        "treatment_outcome",
        "published_patient_id",
    ]

    for column in categorical_columns:
        if column in obs.columns:
            obs[column] = obs[column].astype("category")

    return obs


# =============================================================================
# Sample loading
# =============================================================================

def load_sample_anndata(
    sample: pd.Series,
    logger: logging.Logger,
) -> tuple[ad.AnnData, dict[str, Any]]:
    dataset = str(sample["dataset"])
    gsm = str(sample["gsm"])
    bundle_id = str(sample["bundle_id"])

    matrix_path = path_or_none(sample["matrix_path"])
    barcode_path = path_or_none(sample["barcodes_path"])
    feature_path = path_or_none(sample["genes_or_features_path"])
    metadata_path = path_or_none(sample.get("metadata_path", None))

    required_paths = {
        "matrix": matrix_path,
        "barcodes": barcode_path,
        "features": feature_path,
    }

    for label, path in required_paths.items():
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"{bundle_id}: missing {label} file: {path}"
            )

    logger.info(
        "Loading %s | %s | %s | %s",
        dataset,
        gsm,
        sample["patient_id"],
        sample["clinical_stage"],
    )

    barcodes = read_barcodes(barcode_path)
    var = read_features(feature_path)
    matrix = read_sparse_matrix(matrix_path)

    X = orient_matrix(
        matrix=matrix,
        n_barcodes=len(barcodes),
        n_features=len(var),
    )

    if X.shape != (len(barcodes), len(var)):
        raise ValueError(
            f"{bundle_id}: final matrix shape {X.shape} does not match "
            f"cells={len(barcodes)}, genes={len(var)}"
        )

    if dataset == "GSE235063":
        if metadata_path is None or not metadata_path.exists():
            raise FileNotFoundError(
                f"{bundle_id}: missing published metadata file."
            )

        obs = read_published_metadata(
            path=metadata_path,
            expected_barcodes=barcodes,
        )

        # Preserve the original metadata columns exactly as published.
        obs = attach_sample_level_fields(obs, sample)
        obs = add_standardized_gse235063_fields(obs)

    elif dataset == "GSE235923":
        obs = pd.DataFrame(index=barcodes)
        obs["Cell_Barcode"] = barcodes.astype(str)
        obs = attach_sample_level_fields(obs, sample)
        obs = add_gse235923_placeholder_fields(obs)

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    original_barcodes = pd.Index(
        obs.index.astype(str),
        name="cell_barcode_original",
    )

    unique_cell_ids = [
        (
            f"{sanitize_identifier(dataset)}_"
            f"{sanitize_identifier(gsm)}_"
            f"{sanitize_identifier(barcode)}"
        )
        for barcode in original_barcodes
    ]

    obs["cell_barcode_original"] = original_barcodes.astype(str)
    obs["cell_id_unique"] = unique_cell_ids
    obs.index = pd.Index(
        unique_cell_ids,
        name="cell_id_unique",
    )

    obs = harmonize_obs_dtypes(obs)

    adata = ad.AnnData(
        X=X,
        obs=obs,
        var=var,
    )

    adata.uns["dataset"] = dataset
    adata.uns["gsm"] = gsm
    adata.uns["bundle_id"] = bundle_id
    adata.uns["analysis_patient_id"] = str(sample["patient_id"])
    adata.uns["clinical_stage"] = str(sample["clinical_stage"])
    adata.uns["source_matrix_path"] = str(matrix_path)
    adata.uns["source_barcodes_path"] = str(barcode_path)
    adata.uns["source_features_path"] = str(feature_path)
    adata.uns["source_metadata_path"] = (
        str(metadata_path) if metadata_path is not None else ""
    )

    calculate_basic_qc(adata)

    # Preserve raw count matrix semantics in a named layer.
    # This assignment does not immediately duplicate sparse values in memory.
    adata.layers["counts"] = adata.X.copy()

    loading_record = {
        "dataset": dataset,
        "gsm": gsm,
        "bundle_id": bundle_id,
        "analysis_patient_id": str(sample["patient_id"]),
        "clinical_stage": str(sample["clinical_stage"]),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "matrix_nonzero": int(adata.X.nnz),
        "matrix_dtype": str(adata.X.dtype),
        "n_duplicate_original_gene_symbols": int(
            adata.var["gene_symbol_duplicated"].sum()
        ),
        "n_mitochondrial_genes": int(
            adata.var["mitochondrial_gene"].sum()
        ),
        "metadata_attached": bool(dataset == "GSE235063"),
        "load_status": "success",
        "error": "",
    }

    return adata, loading_record


# =============================================================================
# Dataset concatenation
# =============================================================================

def concatenate_dataset_samples(
    sample_objects: list[ad.AnnData],
    dataset: str,
    logger: logging.Logger,
) -> ad.AnnData:
    if not sample_objects:
        raise ValueError(f"No sample objects available for {dataset}")

    logger.info(
        "Concatenating %d samples for %s",
        len(sample_objects),
        dataset,
    )

    # Outer join preserves genes that appear in only a subset of samples.
    # Missing values are filled with zero and the matrix remains sparse.
    combined = ad.concat(
        sample_objects,
        axis=0,
        join="outer",
        merge="same",
        uns_merge="unique",
        label=None,
        index_unique=None,
        fill_value=0,
        pairwise=False,
    )

    if not combined.obs_names.is_unique:
        duplicates = int(combined.obs_names.duplicated().sum())
        raise ValueError(
            f"{dataset}: concatenated object has {duplicates} duplicate "
            "cell identifiers."
        )

    combined.X = sparse.csr_matrix(combined.X)

    if "counts" in combined.layers:
        combined.layers["counts"] = sparse.csr_matrix(
            combined.layers["counts"]
        )

    combined.uns["dataset"] = dataset
    combined.uns["n_samples"] = int(
        combined.obs["gsm"].astype(str).nunique()
    )
    combined.uns["n_patients"] = int(
        combined.obs["analysis_patient_id"].astype(str).nunique()
    )
    combined.uns["harmonization_note"] = (
        "Published processed/cell-called matrices were retained. "
        "Basic QC flags are descriptive and no cells were removed."
    )

    combined.obs = harmonize_obs_dtypes(combined.obs)

    return combined


# =============================================================================
# Summaries
# =============================================================================

def build_sample_qc_summary(
    adata: ad.AnnData,
) -> pd.DataFrame:
    obs = adata.obs.copy()

    grouping_columns = [
        "dataset",
        "gsm",
        "analysis_patient_id",
        "clinical_stage",
        "stage_order",
    ]

    rows: list[dict[str, Any]] = []

    for keys, group in obs.groupby(
        grouping_columns,
        observed=True,
        sort=True,
    ):
        (
            dataset,
            gsm,
            patient_id,
            clinical_stage,
            stage_order,
        ) = keys

        row = {
            "dataset": str(dataset),
            "gsm": str(gsm),
            "analysis_patient_id": str(patient_id),
            "clinical_stage": str(clinical_stage),
            "stage_order": int(stage_order),
            "n_cells": int(len(group)),
            "median_total_counts": float(
                group["total_counts_calculated"].median()
            ),
            "mean_total_counts": float(
                group["total_counts_calculated"].mean()
            ),
            "median_genes_detected": float(
                group["n_genes_by_counts_calculated"].median()
            ),
            "mean_genes_detected": float(
                group["n_genes_by_counts_calculated"].mean()
            ),
            "median_pct_mito": float(
                group["pct_counts_mito_calculated"].median()
            ),
            "mean_pct_mito": float(
                group["pct_counts_mito_calculated"].mean()
            ),
            "n_low_counts_flag": int(
                group["qc_low_counts"].sum()
            ),
            "n_low_features_flag": int(
                group["qc_low_features"].sum()
            ),
            "n_high_mito_flag": int(
                group["qc_high_mito"].sum()
            ),
            "n_qc_pass_conservative": int(
                group["qc_pass_conservative"].sum()
            ),
            "pct_qc_pass_conservative": float(
                group["qc_pass_conservative"].mean() * 100.0
            ),
        }

        if "malignant_status" in group.columns:
            malignant_values = (
                group["malignant_status"]
                .astype(str)
                .value_counts()
            )

            row["n_malignant"] = int(
                malignant_values.get("malignant", 0)
            )
            row["n_nonmalignant"] = int(
                malignant_values.get("nonmalignant", 0)
            )
            row["n_not_annotated"] = int(
                malignant_values.get("not_annotated", 0)
            )
            row["n_unknown_malignancy"] = int(
                malignant_values.get("unknown", 0)
            )

        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        [
            "dataset",
            "analysis_patient_id",
            "stage_order",
            "gsm",
        ],
        kind="stable",
    )


def build_annotation_summary(
    adata: ad.AnnData,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for column in [
        "malignant_status",
        "published_cell_type",
        "published_cluster",
        "driver_aberration",
        "molecular_subgroup",
        "treatment_outcome",
    ]:
        if column not in adata.obs.columns:
            continue

        counts = (
            adata.obs[column]
            .astype("string")
            .fillna("<missing>")
            .value_counts(dropna=False)
        )

        for value, count in counts.items():
            rows.append(
                {
                    "dataset": str(
                        first_nonmissing(adata.obs["dataset"])
                    ),
                    "annotation_column": column,
                    "annotation_value": str(value),
                    "n_cells": int(count),
                }
            )

    return pd.DataFrame(rows)


def build_gene_summary(
    adata: ad.AnnData,
) -> pd.DataFrame:
    dataset = str(
        first_nonmissing(adata.obs["dataset"])
    )

    return pd.DataFrame(
        [
            {
                "dataset": dataset,
                "n_genes": int(adata.n_vars),
                "n_feature_ids_unique": int(
                    adata.var["feature_id"].astype(str).nunique()
                )
                if "feature_id" in adata.var.columns
                else pd.NA,
                "n_original_gene_symbols_unique": int(
                    adata.var["gene_symbol_original"]
                    .astype(str)
                    .nunique()
                )
                if "gene_symbol_original" in adata.var.columns
                else pd.NA,
                "n_duplicate_original_gene_symbols": int(
                    adata.var["gene_symbol_duplicated"].sum()
                )
                if "gene_symbol_duplicated" in adata.var.columns
                else pd.NA,
                "n_mitochondrial_genes": int(
                    adata.var["mitochondrial_gene"].sum()
                )
                if "mitochondrial_gene" in adata.var.columns
                else pd.NA,
                "n_genes_detected_in_at_least_one_cell": int(
                    (adata.var["n_cells_by_counts"] > 0).sum()
                )
                if "n_cells_by_counts" in adata.var.columns
                else pd.NA,
            }
        ]
    )


def write_harmonization_report(
    path: Path,
    loading_summary: pd.DataFrame,
    sample_qc: pd.DataFrame,
    annotation_summary: pd.DataFrame,
    gene_summary: pd.DataFrame,
    issues: pd.DataFrame,
    output_files: list[Path],
) -> None:
    lines: list[str] = []

    lines.append("# Single-Cell Harmonization Report")
    lines.append("")

    lines.append("## Loading summary")
    lines.append("")

    if loading_summary.empty:
        lines.append("No samples were loaded.")
    else:
        dataset_loading = (
            loading_summary.groupby(
                "dataset",
                as_index=False,
            )
            .agg(
                n_samples=("gsm", "nunique"),
                n_cells=("n_cells", "sum"),
                median_genes_per_sample=("n_genes", "median"),
                successful_samples=(
                    "load_status",
                    lambda values: int(
                        (values == "success").sum()
                    ),
                ),
            )
        )

        lines.append(
            dataset_loading.to_markdown(index=False)
        )

    lines.append("")
    lines.append("## Clinical-stage summary")
    lines.append("")

    if sample_qc.empty:
        lines.append("No sample QC results were generated.")
    else:
        stage_summary = (
            sample_qc.groupby(
                ["dataset", "clinical_stage"],
                as_index=False,
            )
            .agg(
                n_samples=("gsm", "nunique"),
                n_patients=(
                    "analysis_patient_id",
                    "nunique",
                ),
                n_cells=("n_cells", "sum"),
                median_counts=(
                    "median_total_counts",
                    "median",
                ),
                median_genes=(
                    "median_genes_detected",
                    "median",
                ),
                median_mito_percent=(
                    "median_pct_mito",
                    "median",
                ),
            )
        )

        lines.append(stage_summary.to_markdown(index=False))

    lines.append("")
    lines.append("## Gene identifier summary")
    lines.append("")

    if gene_summary.empty:
        lines.append("No gene summary was generated.")
    else:
        lines.append(gene_summary.to_markdown(index=False))

    lines.append("")
    lines.append("## Annotation summary")
    lines.append("")

    if annotation_summary.empty:
        lines.append("No annotation summary was generated.")
    else:
        selected = annotation_summary.loc[
            annotation_summary[
                "annotation_column"
            ].isin(
                [
                    "malignant_status",
                    "molecular_subgroup",
                    "treatment_outcome",
                ]
            )
        ]

        lines.append(
            selected.head(100).to_markdown(index=False)
        )

    lines.append("")
    lines.append("## Loading issues")
    lines.append("")

    if issues.empty:
        lines.append("No sample-loading issues were detected.")
    else:
        lines.append(issues.to_markdown(index=False))

    lines.append("")
    lines.append("## Output objects")
    lines.append("")

    for output_file in output_files:
        lines.append(f"- `{output_file}`")

    lines.append("")
    lines.append("## Interpretation notes")
    lines.append("")
    lines.append(
        "- All expression matrices were stored as sparse cells-by-genes "
        "matrices."
    )
    lines.append(
        "- Published processed cells were retained; QC flags are "
        "descriptive and were not used to remove cells."
    )
    lines.append(
        "- GSE235063 published cell-type and malignant-status annotations "
        "were preserved."
    )
    lines.append(
        "- GSE235923 contains only sample-level annotations at this stage; "
        "cell-type and malignant-cell inference remain intentionally "
        "deferred."
    )
    lines.append(
        "- The `counts` layer preserves the imported expression matrix."
    )
    lines.append(
        "- Globally unique cell identifiers combine dataset, GSM accession, "
        "and original barcode."
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# =============================================================================
# Writing
# =============================================================================

def write_h5ad(
    adata: ad.AnnData,
    path: Path,
    compression: str,
    logger: logging.Logger,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    compression_value = None if compression == "none" else compression

    logger.info(
        "Writing %s | cells=%d genes=%d",
        path,
        adata.n_obs,
        adata.n_vars,
    )

    adata.write_h5ad(
        path,
        compression=compression_value,
    )


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    args = parse_arguments()

    project_root = args.project_root.expanduser().resolve()

    manifest_path = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else project_root / DEFAULT_MANIFEST_RELATIVE_PATH
    )

    processed_dir = project_root / "processed"
    qc_dir = project_root / "qc"

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    qc_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = configure_logging(
        qc_dir / "harmonization.log"
    )

    logger.info("Project root: %s", project_root)
    logger.info("Manifest: %s", manifest_path)

    if not manifest_path.exists():
        logger.error(
            "Manifest does not exist: %s",
            manifest_path,
        )
        return 1

    manifest = pd.read_csv(
        manifest_path,
        low_memory=False,
    )

    missing_columns = (
        MANIFEST_REQUIRED_COLUMNS - set(manifest.columns)
    )

    if missing_columns:
        logger.error(
            "Manifest is missing required columns: %s",
            sorted(missing_columns),
        )
        return 1

    manifest = manifest.loc[
        manifest["dataset"].isin(args.datasets)
    ].copy()

    manifest = manifest.loc[
        manifest["valid_bundle"].astype(bool)
    ].copy()

    manifest["stage_order"] = (
        pd.to_numeric(
            manifest["stage_order"],
            errors="coerce",
        )
        .fillna(
            manifest["clinical_stage"]
            .map(STAGE_ORDER)
            .fillna(99)
        )
        .astype(int)
    )

    manifest = manifest.sort_values(
        [
            "dataset",
            "patient_id",
            "stage_order",
            "gsm",
        ],
        kind="stable",
    ).reset_index(drop=True)

    all_loading_records: list[dict[str, Any]] = []
    all_issue_records: list[dict[str, Any]] = []
    sample_qc_tables: list[pd.DataFrame] = []
    annotation_tables: list[pd.DataFrame] = []
    gene_tables: list[pd.DataFrame] = []
    output_files: list[Path] = []

    for dataset in args.datasets:
        dataset_manifest = manifest.loc[
            manifest["dataset"] == dataset
        ].copy()

        if dataset_manifest.empty:
            logger.warning(
                "No manifest rows found for %s",
                dataset,
            )
            continue

        sample_objects: list[ad.AnnData] = []

        for _, sample in dataset_manifest.iterrows():
            try:
                sample_adata, loading_record = (
                    load_sample_anndata(
                        sample=sample,
                        logger=logger,
                    )
                )

                sample_objects.append(sample_adata)
                all_loading_records.append(loading_record)

            except Exception as exc:
                logger.exception(
                    "Failed to load %s",
                    sample["bundle_id"],
                )

                issue = {
                    "dataset": dataset,
                    "gsm": sample.get("gsm", ""),
                    "bundle_id": sample.get("bundle_id", ""),
                    "analysis_patient_id": sample.get(
                        "patient_id",
                        "",
                    ),
                    "clinical_stage": sample.get(
                        "clinical_stage",
                        "",
                    ),
                    "error": str(exc),
                }

                all_issue_records.append(issue)

                all_loading_records.append(
                    {
                        "dataset": dataset,
                        "gsm": sample.get("gsm", ""),
                        "bundle_id": sample.get(
                            "bundle_id",
                            "",
                        ),
                        "analysis_patient_id": sample.get(
                            "patient_id",
                            "",
                        ),
                        "clinical_stage": sample.get(
                            "clinical_stage",
                            "",
                        ),
                        "n_cells": 0,
                        "n_genes": 0,
                        "matrix_nonzero": 0,
                        "matrix_dtype": "",
                        "n_duplicate_original_gene_symbols": 0,
                        "n_mitochondrial_genes": 0,
                        "metadata_attached": False,
                        "load_status": "failed",
                        "error": str(exc),
                    }
                )

        if not sample_objects:
            logger.error(
                "No %s samples loaded successfully.",
                dataset,
            )
            continue

        combined = concatenate_dataset_samples(
            sample_objects=sample_objects,
            dataset=dataset,
            logger=logger,
        )

        output_path = (
            processed_dir / f"{dataset}_harmonized.h5ad"
        )

        write_h5ad(
            adata=combined,
            path=output_path,
            compression=args.compression,
            logger=logger,
        )

        output_files.append(output_path)

        sample_qc_tables.append(
            build_sample_qc_summary(combined)
        )

        annotation_tables.append(
            build_annotation_summary(combined)
        )

        gene_tables.append(
            build_gene_summary(combined)
        )

        if (
            dataset == "GSE235063"
            and not args.skip_subsets
        ):
            malignant_mask = (
                combined.obs["malignant_status"]
                .astype(str)
                .eq("malignant")
                .to_numpy()
            )

            nonmalignant_mask = (
                combined.obs["malignant_status"]
                .astype(str)
                .eq("nonmalignant")
                .to_numpy()
            )

            malignant = combined[
                malignant_mask
            ].copy()

            nonmalignant = combined[
                nonmalignant_mask
            ].copy()

            malignant_path = (
                processed_dir
                / "GSE235063_malignant.h5ad"
            )

            nonmalignant_path = (
                processed_dir
                / "GSE235063_nonmalignant.h5ad"
            )

            write_h5ad(
                adata=malignant,
                path=malignant_path,
                compression=args.compression,
                logger=logger,
            )

            write_h5ad(
                adata=nonmalignant,
                path=nonmalignant_path,
                compression=args.compression,
                logger=logger,
            )

            output_files.extend(
                [
                    malignant_path,
                    nonmalignant_path,
                ]
            )

            logger.info(
                "GSE235063 subsets | malignant=%d | nonmalignant=%d",
                malignant.n_obs,
                nonmalignant.n_obs,
            )

        # Explicitly release sample-level objects before next dataset.
        del sample_objects
        del combined

    loading_summary = pd.DataFrame(
        all_loading_records
    )

    issues = pd.DataFrame(
        all_issue_records
    )

    sample_qc = (
        pd.concat(
            sample_qc_tables,
            ignore_index=True,
        )
        if sample_qc_tables
        else pd.DataFrame()
    )

    annotation_summary = (
        pd.concat(
            annotation_tables,
            ignore_index=True,
        )
        if annotation_tables
        else pd.DataFrame()
    )

    gene_summary = (
        pd.concat(
            gene_tables,
            ignore_index=True,
        )
        if gene_tables
        else pd.DataFrame()
    )

    loading_summary.to_csv(
        qc_dir / "sample_loading_summary.csv",
        index=False,
    )

    sample_qc.to_csv(
        qc_dir / "sample_qc_summary.csv",
        index=False,
    )

    annotation_summary.to_csv(
        qc_dir / "cell_annotation_summary.csv",
        index=False,
    )

    gene_summary.to_csv(
        qc_dir / "gene_identifier_summary.csv",
        index=False,
    )

    issues.to_csv(
        qc_dir / "bundle_loading_issues.csv",
        index=False,
    )

    write_harmonization_report(
        path=qc_dir / "harmonization_report.md",
        loading_summary=loading_summary,
        sample_qc=sample_qc,
        annotation_summary=annotation_summary,
        gene_summary=gene_summary,
        issues=issues,
        output_files=output_files,
    )

    print("\nHarmonization completed.")

    if not loading_summary.empty:
        print("\nLoading summary:")
        print(
            loading_summary.groupby(
                "dataset"
            ).agg(
                samples=("gsm", "nunique"),
                cells=("n_cells", "sum"),
                successful=(
                    "load_status",
                    lambda values: int(
                        (values == "success").sum()
                    ),
                ),
                failed=(
                    "load_status",
                    lambda values: int(
                        (values == "failed").sum()
                    ),
                ),
            )
        )

    if not sample_qc.empty:
        print("\nStage summary:")
        print(
            sample_qc.groupby(
                [
                    "dataset",
                    "clinical_stage",
                ]
            ).agg(
                samples=("gsm", "nunique"),
                patients=(
                    "analysis_patient_id",
                    "nunique",
                ),
                cells=("n_cells", "sum"),
                median_counts=(
                    "median_total_counts",
                    "median",
                ),
                median_genes=(
                    "median_genes_detected",
                    "median",
                ),
                median_mito=(
                    "median_pct_mito",
                    "median",
                ),
            )
        )

    if not issues.empty:
        print(
            f"\nWARNING: {len(issues)} bundles failed. "
            "See qc/bundle_loading_issues.csv."
        )
        return 1

    print(
        "\nReport:",
        qc_dir / "harmonization_report.md",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
