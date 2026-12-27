"""
04_annotate_GSE235923_cells.py

Project
-------
Mechanistic OU–Lévy–Branching Modeling of Molecular-to-Ecological
Cancer Evolution

Purpose
-------
Evaluate whether the high mitochondrial signal in GSE235923 relapse
samples reflects:

    1. technical degradation,
    2. genuine therapy/relapse-associated biology,
    3. or a mixture of both.

The script also performs provisional cell-type and malignant-cell
annotation for GSE235923 by transferring published labels from
GSE235063 and combining them with marker-module evidence.

Key principles
--------------
- No cells are discarded from the master output.
- QC filtering is represented through flags.
- GSE235923 malignancy calls are probabilistic.
- Low-confidence and conflicting cells remain explicitly uncertain.
- Published GSE235063 annotations are used as the reference.
- Relapse samples are evaluated individually and against matched
  diagnosis/end-of-induction samples.

Inputs
------
processed/GSE235063_harmonized.h5ad
processed/GSE235923_harmonized.h5ad

Outputs
-------
processed/GSE235923_annotated.h5ad
processed/GSE235923_candidate_malignant.h5ad
processed/GSE235923_candidate_nonmalignant.h5ad
processed/GSE235923_annotation_uncertain.h5ad

annotation_qc/
    sample_qc_diagnostics.csv
    matched_longitudinal_qc_changes.csv
    technical_degradation_assessment.csv
    cell_type_annotation_summary.csv
    malignancy_annotation_summary.csv
    reference_classifier_performance.csv
    marker_score_summary.csv
    relapse_interpretation.csv
    annotation_report.md

annotation_qc/figures/
    sample_mitochondrial_distribution.png
    sample_qc_pass_fraction.png
    sample_counts_vs_genes.png
    relapse_qc_comparison.png
    annotation_confidence_distribution.png
    cell_type_composition_by_sample.png
    malignancy_composition_by_sample.png

Run
---
/Molecular_Pathways_OU_Levy_Model

python 04_annotate_GSE235923_cells.py

Recommended:
python 04_annotate_GSE235923_cells.py --compression lzf

Dependencies
------------
python -m pip install \
    anndata numpy pandas scipy scikit-learn matplotlib h5py tabulate
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_PROJECT_ROOT = Path(
    "/Molecular_Pathways_OU_Levy_Model"
)

REFERENCE_RELATIVE_PATH = Path(
    "processed/GSE235063_harmonized.h5ad"
)

TARGET_RELATIVE_PATH = Path(
    "processed/GSE235923_harmonized.h5ad"
)

RANDOM_SEED = 9391

STAGE_ORDER = {
    "diagnosis": 0,
    "end_of_induction": 1,
    "remission": 2,
    "relapse": 3,
    "unknown": 99,
}

# Analysis dimensions
N_VARIABLE_GENES = 4000
N_SVD_COMPONENTS = 50

# Maximum training cells sampled from each class.
MAX_REFERENCE_CELLS_PER_MALIGNANCY_CLASS = 50_000
MAX_REFERENCE_CELLS_PER_CELL_TYPE = 15_000
MIN_REFERENCE_CELLS_PER_CELL_TYPE = 100

# Used only to select variable genes and fit the shared latent space.
MAX_REFERENCE_LATENT_FIT_CELLS = 60_000
MAX_TARGET_LATENT_FIT_CELLS = 30_000

# Annotation-confidence thresholds
HIGH_CONFIDENCE_THRESHOLD = 0.80
MODERATE_CONFIDENCE_THRESHOLD = 0.60

# Malignancy integration thresholds
MALIGNANT_PROBABILITY_HIGH = 0.80
MALIGNANT_PROBABILITY_LOW = 0.20

# QC thresholds used as descriptive flags, not automatic exclusions.
LOW_COUNTS_THRESHOLD = 500
LOW_GENES_THRESHOLD = 200
HIGH_MITO_THRESHOLD = 20.0
VERY_HIGH_MITO_THRESHOLD = 40.0

# Sample-level technical-degradation criteria.
DEGRADED_MEDIAN_MITO = 25.0
SEVERELY_DEGRADED_MEDIAN_MITO = 40.0
DEGRADED_MEDIAN_GENES = 800
SEVERELY_DEGRADED_MEDIAN_GENES = 500
DEGRADED_QC_PASS_FRACTION = 0.60
SEVERELY_DEGRADED_QC_PASS_FRACTION = 0.30


# =============================================================================
# Marker definitions
# =============================================================================

CELL_TYPE_MARKERS = {
    "HSC_Progenitor": [
        "CD34",
        "KIT",
        "GATA2",
        "MEIS1",
        "HLF",
        "PROM1",
        "MPO",
    ],
    "Myeloid": [
        "MPO",
        "ELANE",
        "AZU1",
        "CTSG",
        "LYZ",
        "FCGR3A",
        "S100A8",
        "S100A9",
        "CTSS",
    ],
    "Monocyte": [
        "LYZ",
        "LST1",
        "CTSS",
        "FCER1G",
        "TYROBP",
        "CTSD",
        "FCGR3A",
        "S100A8",
        "S100A9",
    ],
    "B_cell": [
        "CD79A",
        "CD79B",
        "MS4A1",
        "CD37",
        "CD74",
        "HLA-DRA",
        "CD22",
        "CD19",
    ],
    "T_cell": [
        "CD3D",
        "CD3E",
        "CD3G",
        "TRAC",
        "IL7R",
        "LTB",
        "MALAT1",
    ],
    "NK_cell": [
        "NKG7",
        "GNLY",
        "KLRD1",
        "PRF1",
        "GZMB",
        "GZMH",
        "CTSW",
    ],
    "Erythroid": [
        "HBB",
        "HBA1",
        "HBA2",
        "ALAS2",
        "GYPA",
        "AHSP",
        "CA1",
        "KLF1",
    ],
    "Megakaryocyte": [
        "PPBP",
        "PF4",
        "NRGN",
        "GP9",
        "ITGA2B",
        "GP1BA",
        "TREML1",
    ],
    "Dendritic": [
        "FCER1A",
        "CST3",
        "CLEC10A",
        "CD1C",
        "HLA-DPA1",
        "HLA-DPB1",
        "HLA-DRA",
    ],
    "Plasma_cell": [
        "MZB1",
        "JCHAIN",
        "SDC1",
        "TNFRSF17",
        "DERL3",
        "IGHG1",
        "IGKC",
    ],
}

MALIGNANCY_POSITIVE_MARKERS = [
    "CD34",
    "KIT",
    "MPO",
    "MEIS1",
    "HOXA9",
    "HOXA10",
    "FLT3",
    "GATA2",
    "PROM1",
    "LMO2",
    "SOX4",
    "HOPX",
]

IMMUNE_NORMAL_MARKERS = [
    "CD3D",
    "CD3E",
    "TRAC",
    "MS4A1",
    "CD79A",
    "CD74",
    "NKG7",
    "GNLY",
    "KLRD1",
    "FCER1A",
    "CD1C",
]

STRESS_MARKERS = [
    "FOS",
    "JUN",
    "JUNB",
    "DUSP1",
    "ATF3",
    "HSPA1A",
    "HSPA1B",
    "HSP90AA1",
    "DNAJB1",
    "IER2",
]

APOPTOSIS_STRESS_MARKERS = [
    "BAX",
    "BBC3",
    "PMAIP1",
    "DDIT3",
    "GADD45A",
    "GADD45B",
    "TXNIP",
    "BNIP3",
]

OXIDATIVE_STRESS_MARKERS = [
    "HMOX1",
    "NQO1",
    "SOD1",
    "SOD2",
    "GPX1",
    "PRDX1",
    "PRDX2",
    "TXN",
    "GCLC",
]


# =============================================================================
# Broad cell-type mapping for the reference dataset
# =============================================================================

REFERENCE_CELL_TYPE_MAP = {
    "HSC": "HSC_Progenitor",
    "Progenitor": "HSC_Progenitor",
    "GMP": "Myeloid",
    "Monocytes": "Monocyte",
    "CD16.Monocytes": "Monocyte",
    "B.Cell": "B_cell",
    "Pre.B.Cell": "B_cell",
    "Plasma": "Plasma_cell",
    "CD4.Naive": "T_cell",
    "CD4.Memory": "T_cell",
    "CD8.Naive": "T_cell",
    "CD8.Memory": "T_cell",
    "CD8.Effector": "T_cell",
    "NK": "NK_cell",
    "Early.Erythrocyte": "Erythroid",
    "Late.Erythrocyte": "Erythroid",
    "Early.Basophil": "Myeloid",
    "cDC": "Dendritic",
    "pDC": "Dendritic",
    "Megakaryocyte": "Megakaryocyte",
    "Unknown": "Unknown",
}


# =============================================================================
# Logging and arguments
# =============================================================================

def configure_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("annotate_gse235923")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(
        log_path,
        mode="w",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assess GSE235923 relapse quality and perform provisional "
            "cell-type and malignancy annotation."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional path to GSE235063 harmonized H5AD.",
    )

    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Optional path to GSE235923 harmonized H5AD.",
    )

    parser.add_argument(
        "--n-variable-genes",
        type=int,
        default=N_VARIABLE_GENES,
    )

    parser.add_argument(
        "--n-components",
        type=int,
        default=N_SVD_COMPONENTS,
    )

    parser.add_argument(
        "--compression",
        choices=["gzip", "lzf", "none"],
        default="lzf",
    )

    return parser.parse_args()


# =============================================================================
# General utilities
# =============================================================================

def ensure_sparse_csr(matrix: Any) -> sparse.csr_matrix:
    if sparse.issparse(matrix):
        return matrix.tocsr()

    return sparse.csr_matrix(matrix)


def safe_numeric(
    values: pd.Series,
    fill_value: float = np.nan,
) -> pd.Series:
    return pd.to_numeric(
        values,
        errors="coerce",
    ).fillna(fill_value)


def sample_indices_by_class(
    labels: pd.Series,
    max_per_class: int,
    min_class_size: int = 1,
    random_seed: int = RANDOM_SEED,
) -> np.ndarray:
    rng = np.random.default_rng(random_seed)
    selected: list[np.ndarray] = []

    labels = labels.astype(str)

    for class_name in sorted(labels.unique()):
        class_indices = np.flatnonzero(
            labels.to_numpy() == class_name
        )

        if len(class_indices) < min_class_size:
            continue

        if len(class_indices) > max_per_class:
            class_indices = rng.choice(
                class_indices,
                size=max_per_class,
                replace=False,
            )

        selected.append(np.asarray(class_indices, dtype=int))

    if not selected:
        return np.array([], dtype=int)

    return np.concatenate(selected)


def random_sample_indices(
    n_total: int,
    n_maximum: int,
    random_seed: int,
) -> np.ndarray:
    if n_total <= n_maximum:
        return np.arange(n_total)

    rng = np.random.default_rng(random_seed)

    return np.sort(
        rng.choice(
            n_total,
            size=n_maximum,
            replace=False,
        )
    )


def normalize_log1p_sparse(
    matrix: sparse.csr_matrix,
    target_sum: float = 10_000.0,
) -> sparse.csr_matrix:
    """
    Library-size normalize and log1p-transform a sparse matrix.
    """
    matrix = ensure_sparse_csr(matrix).astype(np.float32)

    totals = np.asarray(matrix.sum(axis=1)).ravel()

    scale = np.divide(
        target_sum,
        totals,
        out=np.zeros_like(totals, dtype=np.float32),
        where=totals > 0,
    )

    normalized = sparse.diags(scale).dot(matrix).tocsr()
    normalized.data = np.log1p(normalized.data)

    return normalized


def sparse_column_variance(
    matrix: sparse.csr_matrix,
) -> np.ndarray:
    matrix = ensure_sparse_csr(matrix)

    means = np.asarray(matrix.mean(axis=0)).ravel()
    squared_means = np.asarray(
        matrix.power(2).mean(axis=0)
    ).ravel()

    variances = squared_means - means ** 2
    variances[variances < 0] = 0

    return variances


def fix_obs_index_for_h5ad(adata: ad.AnnData) -> None:
    """
    Ensure that the observation index does not conflict with an obs column.
    The globally unique cell identifier remains in adata.obs_names.
    """
    adata.obs_names = adata.obs_names.astype(str)
    adata.obs_names.name = "cell_id_unique"

    if "cell_id_unique" in adata.obs.columns:
        column_values = (
            adata.obs["cell_id_unique"]
            .astype(str)
            .to_numpy()
        )

        index_values = (
            adata.obs_names
            .astype(str)
            .to_numpy()
        )

        if np.array_equal(
            column_values,
            index_values,
        ):
            adata.obs = adata.obs.drop(
                columns=["cell_id_unique"]
            )
        else:
            adata.obs = adata.obs.rename(
                columns={
                    "cell_id_unique":
                    "cell_id_unique_original_column"
                }
            )


def sanitize_for_h5ad(adata: ad.AnnData) -> None:
    """
    Avoid problematic object columns during H5AD writing.
    """
    for column in adata.obs.columns:
        if adata.obs[column].dtype == object:
            adata.obs[column] = (
                adata.obs[column]
                .astype("string")
                .fillna(pd.NA)
            )

    for column in adata.var.columns:
        if adata.var[column].dtype == object:
            adata.var[column] = (
                adata.var[column]
                .astype("string")
                .fillna(pd.NA)
            )


# =============================================================================
# QC diagnostics
# =============================================================================

def ensure_target_qc_columns(target: ad.AnnData) -> None:
    required = {
        "total_counts_calculated",
        "n_genes_by_counts_calculated",
        "pct_counts_mito_calculated",
    }

    if required.issubset(target.obs.columns):
        return

    X = ensure_sparse_csr(target.X)

    total_counts = np.asarray(X.sum(axis=1)).ravel()
    n_genes = np.asarray((X > 0).sum(axis=1)).ravel()

    mito_mask = np.asarray(
        pd.Index(target.var_names.astype(str))
        .str.upper()
        .str.startswith("MT-"),
        dtype=bool,
    )

    if mito_mask.any():
        mito_counts = np.asarray(
            X[:, mito_mask].sum(axis=1)
        ).ravel()
    else:
        mito_counts = np.zeros(target.n_obs)

    pct_mito = np.divide(
        mito_counts * 100.0,
        total_counts,
        out=np.zeros_like(total_counts, dtype=float),
        where=total_counts > 0,
    )

    target.obs["total_counts_calculated"] = total_counts
    target.obs["n_genes_by_counts_calculated"] = n_genes
    target.obs["pct_counts_mito_calculated"] = pct_mito


def add_target_qc_flags(target: ad.AnnData) -> None:
    ensure_target_qc_columns(target)

    target.obs["qc_low_counts_04"] = (
        target.obs["total_counts_calculated"]
        < LOW_COUNTS_THRESHOLD
    )

    target.obs["qc_low_genes_04"] = (
        target.obs["n_genes_by_counts_calculated"]
        < LOW_GENES_THRESHOLD
    )

    target.obs["qc_high_mito_04"] = (
        target.obs["pct_counts_mito_calculated"]
        > HIGH_MITO_THRESHOLD
    )

    target.obs["qc_very_high_mito_04"] = (
        target.obs["pct_counts_mito_calculated"]
        > VERY_HIGH_MITO_THRESHOLD
    )

    target.obs["qc_pass_04"] = ~(
        target.obs["qc_low_counts_04"]
        | target.obs["qc_low_genes_04"]
        | target.obs["qc_high_mito_04"]
    )


def build_sample_qc_diagnostics(
    target: ad.AnnData,
) -> pd.DataFrame:
    obs = target.obs.copy()

    group_columns = [
        "gsm",
        "analysis_patient_id",
        "clinical_stage",
        "stage_order",
    ]

    rows: list[dict[str, Any]] = []

    for keys, group in obs.groupby(
        group_columns,
        observed=True,
        sort=True,
    ):
        gsm, patient, stage, stage_order = keys

        mito = safe_numeric(
            group["pct_counts_mito_calculated"]
        )

        counts = safe_numeric(
            group["total_counts_calculated"]
        )

        genes = safe_numeric(
            group["n_genes_by_counts_calculated"]
        )

        row = {
            "gsm": str(gsm),
            "analysis_patient_id": str(patient),
            "clinical_stage": str(stage),
            "stage_order": int(stage_order),
            "n_cells": int(len(group)),
            "median_counts": float(counts.median()),
            "mean_counts": float(counts.mean()),
            "median_genes": float(genes.median()),
            "mean_genes": float(genes.mean()),
            "median_pct_mito": float(mito.median()),
            "mean_pct_mito": float(mito.mean()),
            "pct_mito_q25": float(mito.quantile(0.25)),
            "pct_mito_q75": float(mito.quantile(0.75)),
            "fraction_mito_gt_20": float(
                (mito > 20).mean()
            ),
            "fraction_mito_gt_40": float(
                (mito > 40).mean()
            ),
            "fraction_low_counts": float(
                group["qc_low_counts_04"].mean()
            ),
            "fraction_low_genes": float(
                group["qc_low_genes_04"].mean()
            ),
            "fraction_qc_pass": float(
                group["qc_pass_04"].mean()
            ),
        }

        rows.append(row)

    result = pd.DataFrame(rows)

    return result.sort_values(
        [
            "analysis_patient_id",
            "stage_order",
            "gsm",
        ],
        kind="stable",
    ).reset_index(drop=True)


def classify_sample_degradation(
    row: pd.Series,
) -> tuple[str, int]:
    score = 0

    if row["median_pct_mito"] >= SEVERELY_DEGRADED_MEDIAN_MITO:
        score += 4
    elif row["median_pct_mito"] >= DEGRADED_MEDIAN_MITO:
        score += 2

    if row["median_genes"] <= SEVERELY_DEGRADED_MEDIAN_GENES:
        score += 3
    elif row["median_genes"] <= DEGRADED_MEDIAN_GENES:
        score += 1

    if (
        row["fraction_qc_pass"]
        <= SEVERELY_DEGRADED_QC_PASS_FRACTION
    ):
        score += 3
    elif (
        row["fraction_qc_pass"]
        <= DEGRADED_QC_PASS_FRACTION
    ):
        score += 1

    if row["fraction_mito_gt_40"] >= 0.50:
        score += 2
    elif row["fraction_mito_gt_40"] >= 0.20:
        score += 1

    if score >= 8:
        category = "severe_technical_degradation"
    elif score >= 5:
        category = "probable_technical_degradation"
    elif score >= 3:
        category = "possible_mixed_degradation"
    else:
        category = "no_strong_technical_degradation"

    return category, score


def build_degradation_assessment(
    sample_qc: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for _, row in sample_qc.iterrows():
        category, score = classify_sample_degradation(row)

        record = row.to_dict()
        record["technical_degradation_score"] = score
        record["technical_degradation_category"] = category

        rows.append(record)

    return pd.DataFrame(rows)


def build_matched_longitudinal_changes(
    sample_qc: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    metrics = [
        "median_counts",
        "median_genes",
        "median_pct_mito",
        "fraction_mito_gt_20",
        "fraction_mito_gt_40",
        "fraction_qc_pass",
    ]

    for patient, group in sample_qc.groupby(
        "analysis_patient_id",
        observed=True,
    ):
        group = group.sort_values("stage_order")

        for i in range(1, len(group)):
            previous = group.iloc[i - 1]
            current = group.iloc[i]

            row = {
                "analysis_patient_id": str(patient),
                "from_gsm": previous["gsm"],
                "to_gsm": current["gsm"],
                "from_stage": previous["clinical_stage"],
                "to_stage": current["clinical_stage"],
                "transition": (
                    f"{previous['clinical_stage']}"
                    f"_to_{current['clinical_stage']}"
                ),
            }

            for metric in metrics:
                row[f"from_{metric}"] = previous[metric]
                row[f"to_{metric}"] = current[metric]
                row[f"delta_{metric}"] = (
                    current[metric] - previous[metric]
                )

                denominator = abs(previous[metric])

                if denominator > 0:
                    row[f"relative_change_{metric}"] = (
                        current[metric] - previous[metric]
                    ) / denominator
                else:
                    row[f"relative_change_{metric}"] = np.nan

            rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Gene alignment and latent representation
# =============================================================================

def align_shared_genes(
    reference: ad.AnnData,
    target: ad.AnnData,
    logger: logging.Logger,
) -> tuple[ad.AnnData, ad.AnnData, list[str]]:
    reference_genes = pd.Index(
        reference.var_names.astype(str)
    )

    target_genes = pd.Index(
        target.var_names.astype(str)
    )

    shared_genes = reference_genes.intersection(
        target_genes,
        sort=False,
    )

    if len(shared_genes) < 5_000:
        raise ValueError(
            "Too few shared genes for reference transfer: "
            f"{len(shared_genes)}"
        )

    logger.info(
        "Shared genes between reference and target: %d",
        len(shared_genes),
    )

    reference_shared = reference[:, shared_genes].copy()
    target_shared = target[:, shared_genes].copy()

    return (
        reference_shared,
        target_shared,
        shared_genes.astype(str).tolist(),
    )


def select_variable_genes(
    reference: ad.AnnData,
    target: ad.AnnData,
    n_variable_genes: int,
    logger: logging.Logger,
) -> list[str]:
    ref_indices = random_sample_indices(
        reference.n_obs,
        MAX_REFERENCE_LATENT_FIT_CELLS,
        RANDOM_SEED,
    )

    target_indices = random_sample_indices(
        target.n_obs,
        MAX_TARGET_LATENT_FIT_CELLS,
        RANDOM_SEED + 1,
    )

    ref_sample = normalize_log1p_sparse(
        ensure_sparse_csr(reference.X[ref_indices, :])
    )

    target_sample = normalize_log1p_sparse(
        ensure_sparse_csr(target.X[target_indices, :])
    )

    combined = sparse.vstack(
        [ref_sample, target_sample],
        format="csr",
    )

    variances = sparse_column_variance(combined)

    n_select = min(
        n_variable_genes,
        combined.shape[1],
    )

    selected_indices = np.argsort(
        variances
    )[-n_select:]

    selected_indices = selected_indices[
        np.argsort(variances[selected_indices])[::-1]
    ]

    selected_genes = (
        reference.var_names[selected_indices]
        .astype(str)
        .tolist()
    )

    logger.info(
        "Selected %d variable genes.",
        len(selected_genes),
    )

    return selected_genes


def fit_shared_latent_space(
    reference: ad.AnnData,
    target: ad.AnnData,
    variable_genes: list[str],
    n_components: int,
    logger: logging.Logger,
) -> tuple[
    np.ndarray,
    np.ndarray,
    TruncatedSVD,
    StandardScaler,
]:
    ref_indices = random_sample_indices(
        reference.n_obs,
        MAX_REFERENCE_LATENT_FIT_CELLS,
        RANDOM_SEED + 2,
    )

    target_indices = random_sample_indices(
        target.n_obs,
        MAX_TARGET_LATENT_FIT_CELLS,
        RANDOM_SEED + 3,
    )

    reference_variable = reference[:, variable_genes]
    target_variable = target[:, variable_genes]

    fit_matrix = sparse.vstack(
        [
            normalize_log1p_sparse(
                ensure_sparse_csr(
                    reference_variable.X[ref_indices, :]
                )
            ),
            normalize_log1p_sparse(
                ensure_sparse_csr(
                    target_variable.X[target_indices, :]
                )
            ),
        ],
        format="csr",
    )

    n_components_actual = min(
        n_components,
        fit_matrix.shape[0] - 1,
        fit_matrix.shape[1] - 1,
    )

    svd = TruncatedSVD(
        n_components=n_components_actual,
        random_state=RANDOM_SEED,
        algorithm="randomized",
    )

    logger.info(
        "Fitting shared SVD latent space: cells=%d genes=%d components=%d",
        fit_matrix.shape[0],
        fit_matrix.shape[1],
        n_components_actual,
    )

    svd.fit(fit_matrix)

    reference_latent = svd.transform(
        normalize_log1p_sparse(
            ensure_sparse_csr(reference_variable.X)
        )
    )

    target_latent = svd.transform(
        normalize_log1p_sparse(
            ensure_sparse_csr(target_variable.X)
        )
    )

    scaler = StandardScaler()
    scaler.fit(
        np.vstack(
            [
                reference_latent[ref_indices],
                target_latent[target_indices],
            ]
        )
    )

    reference_latent = scaler.transform(reference_latent)
    target_latent = scaler.transform(target_latent)

    return (
        reference_latent.astype(np.float32),
        target_latent.astype(np.float32),
        svd,
        scaler,
    )


# =============================================================================
# Reference label preparation
# =============================================================================

def prepare_reference_cell_types(
    reference: ad.AnnData,
) -> pd.Series:
    if "published_cell_type" not in reference.obs.columns:
        raise ValueError(
            "Reference object lacks published_cell_type."
        )

    original = (
        reference.obs["published_cell_type"]
        .astype("string")
        .fillna("Unknown")
    )

    broad = original.map(
        REFERENCE_CELL_TYPE_MAP
    ).fillna("Unknown")

    return broad.astype(str)


def prepare_reference_malignancy(
    reference: ad.AnnData,
) -> pd.Series:
    if "malignant_status" not in reference.obs.columns:
        raise ValueError(
            "Reference object lacks malignant_status."
        )

    labels = (
        reference.obs["malignant_status"]
        .astype(str)
        .str.lower()
    )

    valid = labels.isin(
        ["malignant", "nonmalignant"]
    )

    labels = labels.where(valid, "unknown")

    return labels


# =============================================================================
# Classifier fitting
# =============================================================================

def fit_probabilistic_classifier(
    X: np.ndarray,
    labels: pd.Series,
    task_name: str,
    max_per_class: int,
    min_class_size: int,
    logger: logging.Logger,
) -> tuple[
    LogisticRegression,
    pd.DataFrame,
    np.ndarray,
]:
    labels = labels.astype(str)

    selected_indices = sample_indices_by_class(
        labels=labels,
        max_per_class=max_per_class,
        min_class_size=min_class_size,
        random_seed=RANDOM_SEED,
    )

    if len(selected_indices) == 0:
        raise ValueError(
            f"No eligible reference cells for {task_name}."
        )

    X_selected = X[selected_indices]
    y_selected = labels.iloc[selected_indices].to_numpy()

    class_counts = pd.Series(y_selected).value_counts()

    if len(class_counts) < 2:
        raise ValueError(
            f"{task_name} requires at least two classes."
        )

    stratify = y_selected

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected,
        y_selected,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=stratify,
    )

    classifier = LogisticRegression(
        solver="saga",
        l1_ratio=0.0,
        C=1.0,
        max_iter=3000,
        tol=1e-3,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )

    logger.info(
        "Fitting %s classifier with %d cells and %d classes.",
        task_name,
        len(X_train),
        len(np.unique(y_train)),
    )

    classifier.fit(X_train, y_train)

    predictions = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)

    metrics: list[dict[str, Any]] = [
        {
            "task": task_name,
            "metric": "accuracy",
            "value": accuracy_score(
                y_test,
                predictions,
            ),
        },
        {
            "task": task_name,
            "metric": "balanced_accuracy",
            "value": balanced_accuracy_score(
                y_test,
                predictions,
            ),
        },
        {
            "task": task_name,
            "metric": "macro_f1",
            "value": f1_score(
                y_test,
                predictions,
                average="macro",
            ),
        },
        {
            "task": task_name,
            "metric": "weighted_f1",
            "value": f1_score(
                y_test,
                predictions,
                average="weighted",
            ),
        },
        {
            "task": task_name,
            "metric": "n_train",
            "value": len(X_train),
        },
        {
            "task": task_name,
            "metric": "n_test",
            "value": len(X_test),
        },
        {
            "task": task_name,
            "metric": "n_classes",
            "value": len(classifier.classes_),
        },
    ]

    if len(classifier.classes_) == 2:
        positive_class = classifier.classes_[1]

        y_binary = (
            y_test == positive_class
        ).astype(int)

        metrics.append(
            {
                "task": task_name,
                "metric": (
                    f"roc_auc_positive_{positive_class}"
                ),
                "value": roc_auc_score(
                    y_binary,
                    probabilities[:, 1],
                ),
            }
        )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    for class_name, values in report.items():
        if not isinstance(values, dict):
            continue

        for metric_name in [
            "precision",
            "recall",
            "f1-score",
            "support",
        ]:
            metrics.append(
                {
                    "task": task_name,
                    "metric": (
                        f"{class_name}_{metric_name}"
                    ),
                    "value": values.get(
                        metric_name,
                        np.nan,
                    ),
                }
            )

    return (
        classifier,
        pd.DataFrame(metrics),
        selected_indices,
    )


def predict_with_confidence(
    classifier: LogisticRegression,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probabilities = classifier.predict_proba(X)
    maximum_index = np.argmax(probabilities, axis=1)

    labels = classifier.classes_[maximum_index]
    confidence = probabilities[
        np.arange(len(maximum_index)),
        maximum_index,
    ]

    return labels, confidence, probabilities


# =============================================================================
# Marker scoring
# =============================================================================

def calculate_gene_set_score(
    normalized_matrix: sparse.csr_matrix,
    var_names: pd.Index,
    genes: list[str],
) -> tuple[np.ndarray, list[str]]:
    gene_lookup = {
        str(gene).upper(): i
        for i, gene in enumerate(var_names)
    }

    selected_indices = []
    matched_genes = []

    for gene in genes:
        index = gene_lookup.get(gene.upper())

        if index is not None:
            selected_indices.append(index)
            matched_genes.append(gene)

    if not selected_indices:
        return (
            np.full(
                normalized_matrix.shape[0],
                np.nan,
                dtype=np.float32,
            ),
            [],
        )

    score = np.asarray(
        normalized_matrix[
            :,
            selected_indices,
        ].mean(axis=1)
    ).ravel()

    return score.astype(np.float32), matched_genes


def add_marker_scores(
    target: ad.AnnData,
    logger: logging.Logger,
) -> pd.DataFrame:
    normalized = normalize_log1p_sparse(
        ensure_sparse_csr(target.X)
    )

    marker_records: list[dict[str, Any]] = []

    for cell_type, genes in CELL_TYPE_MARKERS.items():
        score, matched = calculate_gene_set_score(
            normalized,
            pd.Index(target.var_names),
            genes,
        )

        column = f"marker_score_{cell_type}"
        target.obs[column] = score

        marker_records.append(
            {
                "marker_set": cell_type,
                "n_requested_genes": len(genes),
                "n_matched_genes": len(matched),
                "matched_genes": ";".join(matched),
            }
        )

    special_sets = {
        "malignancy_positive": MALIGNANCY_POSITIVE_MARKERS,
        "immune_normal": IMMUNE_NORMAL_MARKERS,
        "stress_immediate_early": STRESS_MARKERS,
        "apoptosis_stress": APOPTOSIS_STRESS_MARKERS,
        "oxidative_stress": OXIDATIVE_STRESS_MARKERS,
    }

    for name, genes in special_sets.items():
        score, matched = calculate_gene_set_score(
            normalized,
            pd.Index(target.var_names),
            genes,
        )

        target.obs[f"marker_score_{name}"] = score

        marker_records.append(
            {
                "marker_set": name,
                "n_requested_genes": len(genes),
                "n_matched_genes": len(matched),
                "matched_genes": ";".join(matched),
            }
        )

    marker_columns = [
        f"marker_score_{name}"
        for name in CELL_TYPE_MARKERS
    ]

    marker_matrix = target.obs[
        marker_columns
    ].to_numpy(dtype=float)

    all_missing = np.all(
        np.isnan(marker_matrix),
        axis=1,
    )

    filled = np.nan_to_num(
        marker_matrix,
        nan=-np.inf,
    )

    best_index = np.argmax(
        filled,
        axis=1,
    )

    marker_names = np.array(
        list(CELL_TYPE_MARKERS.keys()),
        dtype=object,
    )

    best_label = marker_names[best_index]
    best_label[all_missing] = "Unknown"

    sorted_scores = np.sort(
        filled,
        axis=1,
    )

    if sorted_scores.shape[1] >= 2:
        margin = (
            sorted_scores[:, -1]
            - sorted_scores[:, -2]
        )
    else:
        margin = np.full(
            target.n_obs,
            np.nan,
        )

    target.obs[
        "marker_cell_type_best"
    ] = best_label

    target.obs[
        "marker_cell_type_margin"
    ] = margin.astype(np.float32)

    logger.info(
        "Calculated marker scores for %d marker sets.",
        len(marker_records),
    )

    return pd.DataFrame(marker_records)


# =============================================================================
# Annotation integration
# =============================================================================

def add_reference_transfer_annotations(
    reference: ad.AnnData,
    target: ad.AnnData,
    reference_latent: np.ndarray,
    target_latent: np.ndarray,
    logger: logging.Logger,
) -> pd.DataFrame:
    performance_tables = []

    # Cell type
    reference_cell_types = prepare_reference_cell_types(
        reference
    )

    eligible_cell_type = ~reference_cell_types.isin(
        ["Unknown", "nan", "<NA>"]
    )

    cell_type_classifier, performance, _ = (
        fit_probabilistic_classifier(
            X=reference_latent[eligible_cell_type.to_numpy()],
            labels=reference_cell_types[
                eligible_cell_type
            ].reset_index(drop=True),
            task_name="broad_cell_type",
            max_per_class=MAX_REFERENCE_CELLS_PER_CELL_TYPE,
            min_class_size=MIN_REFERENCE_CELLS_PER_CELL_TYPE,
            logger=logger,
        )
    )

    cell_labels, cell_confidence, cell_probabilities = (
        predict_with_confidence(
            cell_type_classifier,
            target_latent,
        )
    )

    target.obs[
        "transferred_cell_type"
    ] = cell_labels

    target.obs[
        "transferred_cell_type_confidence"
    ] = cell_confidence.astype(np.float32)

    for i, class_name in enumerate(
        cell_type_classifier.classes_
    ):
        target.obs[
            f"cell_type_probability_{class_name}"
        ] = cell_probabilities[:, i].astype(np.float32)

    performance_tables.append(performance)

    # Malignancy
    reference_malignancy = prepare_reference_malignancy(
        reference
    )

    eligible_malignancy = reference_malignancy.isin(
        ["malignant", "nonmalignant"]
    )

    malignancy_classifier, performance, _ = (
        fit_probabilistic_classifier(
            X=reference_latent[
                eligible_malignancy.to_numpy()
            ],
            labels=reference_malignancy[
                eligible_malignancy
            ].reset_index(drop=True),
            task_name="malignancy",
            max_per_class=(
                MAX_REFERENCE_CELLS_PER_MALIGNANCY_CLASS
            ),
            min_class_size=100,
            logger=logger,
        )
    )

    malignancy_labels, malignancy_confidence, probabilities = (
        predict_with_confidence(
            malignancy_classifier,
            target_latent,
        )
    )

    target.obs[
        "transferred_malignancy"
    ] = malignancy_labels

    target.obs[
        "transferred_malignancy_confidence"
    ] = malignancy_confidence.astype(np.float32)

    malignant_index = list(
        malignancy_classifier.classes_
    ).index("malignant")

    target.obs[
        "malignant_probability"
    ] = probabilities[
        :,
        malignant_index,
    ].astype(np.float32)

    performance_tables.append(performance)

    return pd.concat(
        performance_tables,
        ignore_index=True,
    )


def integrate_cell_type_calls(
    target: ad.AnnData,
) -> None:
    transferred = (
        target.obs["transferred_cell_type"]
        .astype(str)
    )

    marker = (
        target.obs["marker_cell_type_best"]
        .astype(str)
    )

    confidence = safe_numeric(
        target.obs[
            "transferred_cell_type_confidence"
        ]
    )

    final_labels = []
    evidence = []

    for transfer_label, marker_label, probability in zip(
        transferred,
        marker,
        confidence,
    ):
        if probability >= HIGH_CONFIDENCE_THRESHOLD:
            if transfer_label == marker_label:
                final_labels.append(transfer_label)
                evidence.append(
                    "high_confidence_transfer_marker_agreement"
                )
            else:
                final_labels.append(transfer_label)
                evidence.append(
                    "high_confidence_transfer_marker_disagreement"
                )

        elif probability >= MODERATE_CONFIDENCE_THRESHOLD:
            if transfer_label == marker_label:
                final_labels.append(transfer_label)
                evidence.append(
                    "moderate_transfer_marker_agreement"
                )
            else:
                final_labels.append(
                    f"Uncertain:{transfer_label}|{marker_label}"
                )
                evidence.append(
                    "moderate_transfer_marker_conflict"
                )

        else:
            if marker_label != "Unknown":
                final_labels.append(
                    f"Uncertain:{marker_label}"
                )
                evidence.append(
                    "low_transfer_marker_only"
                )
            else:
                final_labels.append("Uncertain")
                evidence.append(
                    "low_transfer_no_marker_support"
                )

    target.obs[
        "provisional_cell_type"
    ] = final_labels

    target.obs[
        "cell_type_evidence"
    ] = evidence


def integrate_malignancy_calls(
    target: ad.AnnData,
) -> None:
    probability = safe_numeric(
        target.obs["malignant_probability"]
    ).to_numpy()

    malignant_marker = safe_numeric(
        target.obs["marker_score_malignancy_positive"]
    ).to_numpy()

    immune_marker = safe_numeric(
        target.obs["marker_score_immune_normal"]
    ).to_numpy()

    transferred_cell_type = (
        target.obs["transferred_cell_type"]
        .astype(str)
        .to_numpy()
    )

    immune_types = {
        "B_cell",
        "T_cell",
        "NK_cell",
        "Dendritic",
        "Plasma_cell",
    }

    marker_difference = (
        malignant_marker - immune_marker
    )

    # Dataset-relative marker evidence.
    valid_difference = marker_difference[
        np.isfinite(marker_difference)
    ]

    if len(valid_difference) > 0:
        positive_cutoff = np.nanquantile(
            valid_difference,
            0.70,
        )
        negative_cutoff = np.nanquantile(
            valid_difference,
            0.30,
        )
    else:
        positive_cutoff = 0.0
        negative_cutoff = 0.0

    final_calls = []
    evidence = []

    for (
        prob,
        difference,
        cell_type,
    ) in zip(
        probability,
        marker_difference,
        transferred_cell_type,
    ):
        immune_identity = cell_type in immune_types

        if prob >= MALIGNANT_PROBABILITY_HIGH:
            if immune_identity:
                final_calls.append("uncertain")
                evidence.append(
                    "high_malignancy_probability_but_immune_identity"
                )
            elif difference >= positive_cutoff:
                final_calls.append("candidate_malignant")
                evidence.append(
                    "high_probability_and_malignant_marker_support"
                )
            else:
                final_calls.append("candidate_malignant")
                evidence.append(
                    "high_probability_without_strong_marker_support"
                )

        elif prob <= MALIGNANT_PROBABILITY_LOW:
            if immune_identity:
                final_calls.append(
                    "candidate_nonmalignant"
                )
                evidence.append(
                    "low_probability_and_immune_identity"
                )
            elif difference <= negative_cutoff:
                final_calls.append(
                    "candidate_nonmalignant"
                )
                evidence.append(
                    "low_probability_and_normal_marker_support"
                )
            else:
                final_calls.append("uncertain")
                evidence.append(
                    "low_probability_but_ambiguous_marker_support"
                )

        else:
            if immune_identity and prob < 0.50:
                final_calls.append(
                    "candidate_nonmalignant"
                )
                evidence.append(
                    "intermediate_probability_with_immune_identity"
                )
            elif (
                not immune_identity
                and prob >= 0.60
                and difference >= positive_cutoff
            ):
                final_calls.append(
                    "candidate_malignant"
                )
                evidence.append(
                    "moderate_probability_with_marker_support"
                )
            else:
                final_calls.append("uncertain")
                evidence.append(
                    "intermediate_or_conflicting_evidence"
                )

    target.obs[
        "provisional_malignant_status"
    ] = final_calls

    target.obs[
        "malignancy_evidence"
    ] = evidence

    target.obs[
        "malignancy_marker_difference"
    ] = marker_difference.astype(np.float32)


# =============================================================================
# Biological-versus-technical relapse interpretation
# =============================================================================

def build_marker_score_summary(
    target: ad.AnnData,
) -> pd.DataFrame:
    marker_columns = [
        column
        for column in target.obs.columns
        if column.startswith("marker_score_")
    ]

    rows = []

    group_columns = [
        "gsm",
        "analysis_patient_id",
        "clinical_stage",
    ]

    for keys, group in target.obs.groupby(
        group_columns,
        observed=True,
    ):
        gsm, patient, stage = keys

        for marker in marker_columns:
            values = safe_numeric(group[marker])

            rows.append(
                {
                    "gsm": str(gsm),
                    "analysis_patient_id": str(patient),
                    "clinical_stage": str(stage),
                    "marker_score": marker,
                    "mean_score": float(values.mean()),
                    "median_score": float(values.median()),
                    "q25_score": float(values.quantile(0.25)),
                    "q75_score": float(values.quantile(0.75)),
                    "n_cells": int(values.notna().sum()),
                }
            )

    return pd.DataFrame(rows)


def build_relapse_interpretation(
    target: ad.AnnData,
    degradation: pd.DataFrame,
) -> pd.DataFrame:
    obs = target.obs.copy()

    rows = []

    relapse_samples = degradation.loc[
        degradation["clinical_stage"] == "relapse"
    ]

    for _, sample in relapse_samples.iterrows():
        gsm = str(sample["gsm"])
        group = obs.loc[
            obs["gsm"].astype(str) == gsm
        ].copy()

        stress_score = safe_numeric(
            group["marker_score_stress_immediate_early"]
        )

        apoptosis_score = safe_numeric(
            group["marker_score_apoptosis_stress"]
        )

        oxidative_score = safe_numeric(
            group["marker_score_oxidative_stress"]
        )

        mito = safe_numeric(
            group["pct_counts_mito_calculated"]
        )

        genes = safe_numeric(
            group["n_genes_by_counts_calculated"]
        )

        # Correlation helps distinguish coherent biology from simple
        # low-complexity technical damage, but it is not definitive.
        def safe_corr(a: pd.Series, b: pd.Series) -> float:
            valid = a.notna() & b.notna()

            if valid.sum() < 20:
                return np.nan

            if (
                a[valid].std() == 0
                or b[valid].std() == 0
            ):
                return np.nan

            return float(
                np.corrcoef(
                    a[valid],
                    b[valid],
                )[0, 1]
            )

        stress_mito_corr = safe_corr(
            stress_score,
            mito,
        )

        oxidative_mito_corr = safe_corr(
            oxidative_score,
            mito,
        )

        complexity_mito_corr = safe_corr(
            genes,
            mito,
        )

        technical_category = sample[
            "technical_degradation_category"
        ]

        biological_support = 0

        if np.isfinite(stress_mito_corr):
            if stress_mito_corr >= 0.20:
                biological_support += 1

        if np.isfinite(oxidative_mito_corr):
            if oxidative_mito_corr >= 0.20:
                biological_support += 1

        if oxidative_score.median() > 0:
            biological_support += 1

        if stress_score.median() > 0:
            biological_support += 1

        technical_support = 0

        if sample["median_pct_mito"] >= 40:
            technical_support += 2
        elif sample["median_pct_mito"] >= 25:
            technical_support += 1

        if sample["median_genes"] <= 800:
            technical_support += 1

        if sample["fraction_qc_pass"] <= 0.50:
            technical_support += 1

        if (
            np.isfinite(complexity_mito_corr)
            and complexity_mito_corr <= -0.25
        ):
            technical_support += 1

        if (
            technical_support >= 3
            and biological_support >= 2
        ):
            interpretation = (
                "mixed_technical_degradation_and_biological_stress"
            )
        elif technical_support >= 3:
            interpretation = (
                "predominantly_technical_degradation"
            )
        elif biological_support >= 2:
            interpretation = (
                "biological_stress_with_limited_technical_evidence"
            )
        else:
            interpretation = "indeterminate"

        rows.append(
            {
                "gsm": gsm,
                "analysis_patient_id": sample[
                    "analysis_patient_id"
                ],
                "clinical_stage": "relapse",
                "n_cells": len(group),
                "median_pct_mito": sample[
                    "median_pct_mito"
                ],
                "median_genes": sample[
                    "median_genes"
                ],
                "fraction_qc_pass": sample[
                    "fraction_qc_pass"
                ],
                "technical_degradation_category": (
                    technical_category
                ),
                "technical_support_score": technical_support,
                "biological_support_score": biological_support,
                "stress_mito_correlation": stress_mito_corr,
                "oxidative_mito_correlation": (
                    oxidative_mito_corr
                ),
                "genes_mito_correlation": (
                    complexity_mito_corr
                ),
                "median_stress_score": float(
                    stress_score.median()
                ),
                "median_apoptosis_stress_score": float(
                    apoptosis_score.median()
                ),
                "median_oxidative_stress_score": float(
                    oxidative_score.median()
                ),
                "interpretation": interpretation,
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# Summary tables
# =============================================================================

def build_cell_type_summary(
    target: ad.AnnData,
) -> pd.DataFrame:
    return (
        target.obs.groupby(
            [
                "gsm",
                "analysis_patient_id",
                "clinical_stage",
                "provisional_cell_type",
            ],
            observed=True,
        )
        .size()
        .rename("n_cells")
        .reset_index()
        .assign(
            fraction=lambda df: (
                df["n_cells"]
                / df.groupby("gsm")["n_cells"]
                .transform("sum")
            )
        )
    )


def build_malignancy_summary(
    target: ad.AnnData,
) -> pd.DataFrame:
    summary = (
        target.obs.groupby(
            [
                "gsm",
                "analysis_patient_id",
                "clinical_stage",
                "provisional_malignant_status",
            ],
            observed=True,
        )
        .size()
        .rename("n_cells")
        .reset_index()
    )

    summary["fraction"] = (
        summary["n_cells"]
        / summary.groupby("gsm")["n_cells"]
        .transform("sum")
    )

    return summary


# =============================================================================
# Figures
# =============================================================================

def plot_sample_mitochondrial_distribution(
    target: ad.AnnData,
    output_path: Path,
) -> None:
    sample_order = (
        target.obs[
            [
                "gsm",
                "analysis_patient_id",
                "clinical_stage",
                "stage_order",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "analysis_patient_id",
                "stage_order",
            ]
        )
    )

    data = []
    labels = []

    for _, row in sample_order.iterrows():
        mask = (
            target.obs["gsm"].astype(str)
            == str(row["gsm"])
        )

        values = safe_numeric(
            target.obs.loc[
                mask,
                "pct_counts_mito_calculated",
            ]
        ).dropna()

        # Downsample only for plotting.
        if len(values) > 3000:
            values = values.sample(
                n=3000,
                random_state=RANDOM_SEED,
            )

        data.append(values.to_numpy())
        labels.append(
            f"{row['analysis_patient_id']}\n"
            f"{row['clinical_stage']}"
        )

    figure_width = max(12, len(labels) * 0.45)

    plt.figure(
        figsize=(figure_width, 7)
    )

    plt.boxplot(
        data,
        showfliers=False,
    )

    plt.axhline(
        HIGH_MITO_THRESHOLD,
        linestyle="--",
        linewidth=1,
    )

    plt.axhline(
        VERY_HIGH_MITO_THRESHOLD,
        linestyle=":",
        linewidth=1,
    )

    plt.xticks(
        np.arange(1, len(labels) + 1),
        labels,
        rotation=90,
        fontsize=7,
    )

    plt.ylabel("Mitochondrial counts (%)")
    plt.title(
        "GSE235923 mitochondrial-content distribution by sample"
    )
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_qc_pass_fraction(
    sample_qc: pd.DataFrame,
    output_path: Path,
) -> None:
    ordered = sample_qc.sort_values(
        [
            "analysis_patient_id",
            "stage_order",
        ]
    )

    labels = (
        ordered["analysis_patient_id"].astype(str)
        + "\n"
        + ordered["clinical_stage"].astype(str)
    )

    plt.figure(
        figsize=(max(12, len(ordered) * 0.45), 6)
    )

    plt.bar(
        np.arange(len(ordered)),
        ordered["fraction_qc_pass"],
    )

    plt.axhline(
        0.60,
        linestyle="--",
        linewidth=1,
    )

    plt.xticks(
        np.arange(len(ordered)),
        labels,
        rotation=90,
        fontsize=7,
    )

    plt.ylim(0, 1)
    plt.ylabel("Fraction passing conservative QC")
    plt.title(
        "Conservative QC-pass fraction by GSE235923 sample"
    )
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_counts_vs_genes(
    target: ad.AnnData,
    output_path: Path,
) -> None:
    indices = random_sample_indices(
        target.n_obs,
        50_000,
        RANDOM_SEED + 10,
    )

    counts = safe_numeric(
        target.obs.iloc[
            indices
        ]["total_counts_calculated"]
    )

    genes = safe_numeric(
        target.obs.iloc[
            indices
        ]["n_genes_by_counts_calculated"]
    )

    mito = safe_numeric(
        target.obs.iloc[
            indices
        ]["pct_counts_mito_calculated"]
    )

    plt.figure(figsize=(8, 7))

    scatter = plt.scatter(
        counts,
        genes,
        c=mito,
        s=5,
        alpha=0.4,
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Total counts")
    plt.ylabel("Detected genes")
    plt.title(
        "GSE235923 library complexity\n"
        "Point shading represents mitochondrial percentage"
    )

    plt.colorbar(
        scatter,
        label="Mitochondrial counts (%)",
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_relapse_qc_comparison(
    sample_qc: pd.DataFrame,
    output_path: Path,
) -> None:
    relapse = sample_qc.loc[
        sample_qc["clinical_stage"] == "relapse"
    ].copy()

    if relapse.empty:
        return

    metrics = [
        "median_pct_mito",
        "median_genes",
        "fraction_qc_pass",
    ]

    x = np.arange(len(relapse))
    width = 0.25

    normalized = relapse[metrics].copy()

    for metric in metrics:
        maximum = normalized[metric].max()

        if maximum > 0:
            normalized[metric] = (
                normalized[metric] / maximum
            )

    plt.figure(figsize=(9, 6))

    for i, metric in enumerate(metrics):
        plt.bar(
            x + (i - 1) * width,
            normalized[metric],
            width=width,
            label=metric,
        )

    labels = (
        relapse["analysis_patient_id"].astype(str)
        + "\n"
        + relapse["gsm"].astype(str)
    )

    plt.xticks(x, labels)
    plt.ylabel(
        "Metric scaled to maximum across relapse samples"
    )
    plt.title(
        "Relative QC profiles of GSE235923 relapse samples"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_annotation_confidence(
    target: ad.AnnData,
    output_path: Path,
) -> None:
    plt.figure(figsize=(8, 6))

    plt.hist(
        safe_numeric(
            target.obs[
                "transferred_cell_type_confidence"
            ]
        ),
        bins=50,
        alpha=0.6,
        label="Cell type",
    )

    plt.hist(
        safe_numeric(
            target.obs[
                "transferred_malignancy_confidence"
            ]
        ),
        bins=50,
        alpha=0.6,
        label="Malignancy",
    )

    plt.axvline(
        MODERATE_CONFIDENCE_THRESHOLD,
        linestyle="--",
        linewidth=1,
    )

    plt.axvline(
        HIGH_CONFIDENCE_THRESHOLD,
        linestyle=":",
        linewidth=1,
    )

    plt.xlabel("Maximum classifier probability")
    plt.ylabel("Cells")
    plt.title(
        "Reference-transfer annotation confidence"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_composition(
    summary: pd.DataFrame,
    category_column: str,
    output_path: Path,
    title: str,
) -> None:
    pivot = summary.pivot_table(
        index=[
            "analysis_patient_id",
            "clinical_stage",
            "gsm",
        ],
        columns=category_column,
        values="fraction",
        fill_value=0,
        observed=True,
    )

    pivot = pivot.sort_index(
        level=[
            "analysis_patient_id",
            "clinical_stage",
        ]
    )

    axis = pivot.plot(
        kind="bar",
        stacked=True,
        figsize=(
            max(12, len(pivot) * 0.45),
            7,
        ),
    )

    axis.set_ylabel("Cell fraction")
    axis.set_xlabel("Patient, stage, and GSM")
    axis.set_title(title)
    axis.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


# =============================================================================
# Report
# =============================================================================

def write_report(
    output_path: Path,
    reference: ad.AnnData,
    target: ad.AnnData,
    sample_qc: pd.DataFrame,
    degradation: pd.DataFrame,
    classifier_performance: pd.DataFrame,
    relapse_interpretation: pd.DataFrame,
    cell_type_summary: pd.DataFrame,
    malignancy_summary: pd.DataFrame,
    marker_inventory: pd.DataFrame,
) -> None:
    lines = []

    lines.append(
        "# GSE235923 Cell Annotation and Relapse-QC Report"
    )
    lines.append("")

    lines.append("## Dataset scope")
    lines.append("")
    lines.append(
        f"- GSE235063 reference cells: {reference.n_obs:,}"
    )
    lines.append(
        f"- GSE235923 target cells: {target.n_obs:,}"
    )
    lines.append(
        f"- GSE235923 genes: {target.n_vars:,}"
    )
    lines.append("")

    lines.append("## Sample-level QC")
    lines.append("")
    lines.append(
        sample_qc.to_markdown(index=False)
    )
    lines.append("")

    lines.append("## Technical-degradation assessment")
    lines.append("")
    lines.append(
        degradation[
            [
                "gsm",
                "analysis_patient_id",
                "clinical_stage",
                "n_cells",
                "median_counts",
                "median_genes",
                "median_pct_mito",
                "fraction_mito_gt_40",
                "fraction_qc_pass",
                "technical_degradation_score",
                "technical_degradation_category",
            ]
        ].to_markdown(index=False)
    )
    lines.append("")

    lines.append("## Reference-classifier performance")
    lines.append("")
    lines.append(
        classifier_performance.to_markdown(
            index=False
        )
    )
    lines.append("")

    lines.append("## Relapse interpretation")
    lines.append("")

    if relapse_interpretation.empty:
        lines.append(
            "No relapse samples were identified."
        )
    else:
        lines.append(
            relapse_interpretation.to_markdown(
                index=False
            )
        )

    lines.append("")
    lines.append("## Provisional cell-type composition")
    lines.append("")
    lines.append(
        cell_type_summary.to_markdown(index=False)
    )

    lines.append("")
    lines.append("## Provisional malignancy composition")
    lines.append("")
    lines.append(
        malignancy_summary.to_markdown(index=False)
    )

    lines.append("")
    lines.append("## Marker inventory")
    lines.append("")
    lines.append(
        marker_inventory.to_markdown(index=False)
    )

    lines.append("")
    lines.append("## Interpretation rules")
    lines.append("")
    lines.append(
        "- High mitochondrial percentage accompanied by sharply reduced "
        "detected genes and poor QC-pass fraction supports technical "
        "degradation."
    )
    lines.append(
        "- Coordinated immediate-early, oxidative-stress, or apoptosis "
        "programs provide evidence for genuine biological stress."
    )
    lines.append(
        "- A sample may show both technical degradation and biological "
        "stress; these mechanisms are not mutually exclusive."
    )
    lines.append(
        "- GSE235923 cell-type and malignancy labels are provisional "
        "reference-transfer results, not definitive clinical calls."
    )
    lines.append(
        "- Cells with conflicting reference-transfer and marker evidence "
        "remain uncertain."
    )
    lines.append(
        "- The master annotated object retains every original cell."
    )

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    args = parse_arguments()

    project_root = args.project_root.expanduser().resolve()

    reference_path = (
        args.reference.expanduser().resolve()
        if args.reference is not None
        else project_root / REFERENCE_RELATIVE_PATH
    )

    target_path = (
        args.target.expanduser().resolve()
        if args.target is not None
        else project_root / TARGET_RELATIVE_PATH
    )

    processed_dir = project_root / "processed"
    output_dir = project_root / "annotation_qc"
    figure_dir = output_dir / "figures"

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = configure_logging(
        output_dir / "annotation.log"
    )

    logger.info(
        "Reference object: %s",
        reference_path,
    )

    logger.info(
        "Target object: %s",
        target_path,
    )

    if not reference_path.exists():
        logger.error(
            "Reference object does not exist."
        )
        return 1

    if not target_path.exists():
        logger.error(
            "Target object does not exist."
        )
        return 1

    logger.info("Reading reference AnnData.")
    reference = ad.read_h5ad(reference_path)

    logger.info("Reading target AnnData.")
    target = ad.read_h5ad(target_path)

    reference.X = ensure_sparse_csr(reference.X)
    target.X = ensure_sparse_csr(target.X)

    # -------------------------------------------------------------------------
    # QC assessment
    # -------------------------------------------------------------------------

    logger.info("Calculating target QC diagnostics.")

    add_target_qc_flags(target)

    sample_qc = build_sample_qc_diagnostics(
        target
    )

    degradation = build_degradation_assessment(
        sample_qc
    )

    longitudinal_changes = (
        build_matched_longitudinal_changes(
            sample_qc
        )
    )

    sample_qc.to_csv(
        output_dir / "sample_qc_diagnostics.csv",
        index=False,
    )

    degradation.to_csv(
        output_dir
        / "technical_degradation_assessment.csv",
        index=False,
    )

    longitudinal_changes.to_csv(
        output_dir
        / "matched_longitudinal_qc_changes.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Gene alignment and latent space
    # -------------------------------------------------------------------------

    (
        reference_shared,
        target_shared,
        shared_genes,
    ) = align_shared_genes(
        reference,
        target,
        logger,
    )

    variable_genes = select_variable_genes(
        reference_shared,
        target_shared,
        n_variable_genes=args.n_variable_genes,
        logger=logger,
    )

    (
        reference_latent,
        target_latent,
        svd,
        scaler,
    ) = fit_shared_latent_space(
        reference_shared,
        target_shared,
        variable_genes,
        n_components=args.n_components,
        logger=logger,
    )

    target.obsm["X_reference_transfer"] = (
        target_latent
    )

    target.uns["reference_transfer"] = {
        "reference_dataset": "GSE235063",
        "target_dataset": "GSE235923",
        "n_shared_genes": len(shared_genes),
        "n_variable_genes": len(variable_genes),
        "n_svd_components": int(
            target_latent.shape[1]
        ),
        "random_seed": RANDOM_SEED,
    }

    target.uns[
        "reference_transfer_variable_genes"
    ] = variable_genes

    # -------------------------------------------------------------------------
    # Marker scoring
    # -------------------------------------------------------------------------

    marker_inventory = add_marker_scores(
        target,
        logger,
    )

    marker_inventory.to_csv(
        output_dir / "marker_gene_inventory.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Reference-transfer classifiers
    # -------------------------------------------------------------------------

    classifier_performance = (
        add_reference_transfer_annotations(
            reference=reference_shared,
            target=target,
            reference_latent=reference_latent,
            target_latent=target_latent,
            logger=logger,
        )
    )

    classifier_performance.to_csv(
        output_dir
        / "reference_classifier_performance.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Integrated annotations
    # -------------------------------------------------------------------------

    integrate_cell_type_calls(target)
    integrate_malignancy_calls(target)

    cell_type_summary = build_cell_type_summary(
        target
    )

    malignancy_summary = (
        build_malignancy_summary(target)
    )

    marker_score_summary = (
        build_marker_score_summary(target)
    )

    relapse_interpretation = (
        build_relapse_interpretation(
            target,
            degradation,
        )
    )

    cell_type_summary.to_csv(
        output_dir
        / "cell_type_annotation_summary.csv",
        index=False,
    )

    malignancy_summary.to_csv(
        output_dir
        / "malignancy_annotation_summary.csv",
        index=False,
    )

    marker_score_summary.to_csv(
        output_dir / "marker_score_summary.csv",
        index=False,
    )

    relapse_interpretation.to_csv(
        output_dir / "relapse_interpretation.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Figures
    # -------------------------------------------------------------------------

    logger.info("Generating diagnostic figures.")

    plot_sample_mitochondrial_distribution(
        target,
        figure_dir
        / "sample_mitochondrial_distribution.png",
    )

    plot_qc_pass_fraction(
        sample_qc,
        figure_dir
        / "sample_qc_pass_fraction.png",
    )

    plot_counts_vs_genes(
        target,
        figure_dir
        / "sample_counts_vs_genes.png",
    )

    plot_relapse_qc_comparison(
        sample_qc,
        figure_dir
        / "relapse_qc_comparison.png",
    )

    plot_annotation_confidence(
        target,
        figure_dir
        / "annotation_confidence_distribution.png",
    )

    plot_composition(
        summary=cell_type_summary,
        category_column="provisional_cell_type",
        output_path=(
            figure_dir
            / "cell_type_composition_by_sample.png"
        ),
        title=(
            "Provisional broad cell-type composition "
            "in GSE235923"
        ),
    )

    plot_composition(
        summary=malignancy_summary,
        category_column=(
            "provisional_malignant_status"
        ),
        output_path=(
            figure_dir
            / "malignancy_composition_by_sample.png"
        ),
        title=(
            "Provisional malignant-status composition "
            "in GSE235923"
        ),
    )

    # -------------------------------------------------------------------------
    # Write AnnData outputs
    # -------------------------------------------------------------------------

    compression = (
        None
        if args.compression == "none"
        else args.compression
    )

    fix_obs_index_for_h5ad(target)
    sanitize_for_h5ad(target)

    master_path = (
        processed_dir
        / "GSE235923_annotated.h5ad"
    )

    logger.info(
        "Writing annotated target object: %s",
        master_path,
    )

    target.write_h5ad(
        master_path,
        compression=compression,
    )

    malignant_mask = (
        target.obs[
            "provisional_malignant_status"
        ]
        .astype(str)
        .eq("candidate_malignant")
        .to_numpy()
    )

    nonmalignant_mask = (
        target.obs[
            "provisional_malignant_status"
        ]
        .astype(str)
        .eq("candidate_nonmalignant")
        .to_numpy()
    )

    uncertain_mask = (
        target.obs[
            "provisional_malignant_status"
        ]
        .astype(str)
        .eq("uncertain")
        .to_numpy()
    )

    malignant = target[
        malignant_mask
    ].copy()

    nonmalignant = target[
        nonmalignant_mask
    ].copy()

    uncertain = target[
        uncertain_mask
    ].copy()

    malignant_path = (
        processed_dir
        / "GSE235923_candidate_malignant.h5ad"
    )

    nonmalignant_path = (
        processed_dir
        / "GSE235923_candidate_nonmalignant.h5ad"
    )

    uncertain_path = (
        processed_dir
        / "GSE235923_annotation_uncertain.h5ad"
    )

    logger.info(
        "Writing candidate malignant subset: %d cells",
        malignant.n_obs,
    )

    malignant.write_h5ad(
        malignant_path,
        compression=compression,
    )

    logger.info(
        "Writing candidate nonmalignant subset: %d cells",
        nonmalignant.n_obs,
    )

    nonmalignant.write_h5ad(
        nonmalignant_path,
        compression=compression,
    )

    logger.info(
        "Writing uncertain subset: %d cells",
        uncertain.n_obs,
    )

    uncertain.write_h5ad(
        uncertain_path,
        compression=compression,
    )

    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    write_report(
        output_path=(
            output_dir / "annotation_report.md"
        ),
        reference=reference,
        target=target,
        sample_qc=sample_qc,
        degradation=degradation,
        classifier_performance=(
            classifier_performance
        ),
        relapse_interpretation=(
            relapse_interpretation
        ),
        cell_type_summary=cell_type_summary,
        malignancy_summary=malignancy_summary,
        marker_inventory=marker_inventory,
    )

    print("\nAnnotation completed.")

    print("\nTarget cells:")
    print(f"  All:                    {target.n_obs:,}")
    print(
        f"  Candidate malignant:    "
        f"{malignant.n_obs:,}"
    )
    print(
        f"  Candidate nonmalignant: "
        f"{nonmalignant.n_obs:,}"
    )
    print(
        f"  Uncertain:              "
        f"{uncertain.n_obs:,}"
    )

    print("\nRelapse interpretation:")

    if relapse_interpretation.empty:
        print("  No relapse samples found.")
    else:
        print(
            relapse_interpretation[
                [
                    "gsm",
                    "analysis_patient_id",
                    "median_pct_mito",
                    "median_genes",
                    "fraction_qc_pass",
                    "interpretation",
                ]
            ].to_string(index=False)
        )

    print(
        "\nReport:",
        output_dir / "annotation_report.md",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
