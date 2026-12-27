"""
05_score_molecular_modules.py

Project
-------
Mechanistic OU–Lévy–Branching Modeling of Molecular-to-Ecological
Cancer Evolution

Purpose
-------
Calculate mechanistic molecular-program scores in:

1. GSE235063 published malignant and nonmalignant cells
2. GSE235923 provisionally annotated malignant and nonmalignant cells
3. GSE235923 uncertain cells, retained for sensitivity analysis

The analysis implements three GSE235923 quality tiers:

Primary
    Conservative-QC cells, excluding Sample6 relapse.

Sensitivity A
    Conservative-QC cells, including the small QC-passing subset
    from Sample6 relapse.

Sensitivity B
    All Sample5 relapse cells, while excluding Sample6 relapse.
    Other samples remain restricted to conservative-QC cells.

Six core molecular modules
--------------------------
1. Stemness and self-renewal
2. Cell-cycle and proliferative amplification
3. DNA damage and replication stress
4. Apoptosis and cell-death pressure
5. Oxidative and mitochondrial stress
6. Inflammatory and immune-interaction signaling

Important interpretation
------------------------
These module scores are descriptive molecular-state summaries.
They are not direct OU, Lévy, or branching-process parameters.

Inputs
------
processed/GSE235063_harmonized.h5ad
processed/GSE235923_annotated.h5ad

Outputs
-------
processed/GSE235063_molecular_modules.h5ad
processed/GSE235923_molecular_modules.h5ad

molecular_modules/
    module_gene_inventory.csv
    cell_module_scores_GSE235063.parquet
    cell_module_scores_GSE235923.parquet
    sample_module_summary.csv
    patient_stage_module_summary.csv
    compartment_module_summary.csv
    qc_tier_cell_counts.csv
    qc_tier_module_sensitivity.csv
    relapse_module_comparison.csv
    module_score_correlations.csv
    molecular_module_report.md

molecular_modules/figures/
    module_scores_by_stage.png
    module_scores_by_compartment.png
    relapse_module_profiles.png
    sample5_longitudinal_modules.png
    sample6_longitudinal_modules.png
    qc_tier_sensitivity.png
    module_correlation_heatmap.png

Run
---
python -m pip install \
  anndata numpy pandas scipy matplotlib pyarrow tabulate
  
/Molecular_Pathways_OU_Levy_Model

python 05_score_molecular_modules.py --compression lzf

Dependencies
------------
python -m pip install \
    anndata numpy pandas scipy matplotlib pyarrow tabulate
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
from scipy.stats import zscore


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
    "processed/GSE235923_annotated.h5ad"
)

OUTPUT_RELATIVE_DIR = Path("molecular_modules")

RANDOM_SEED = 9391

MIN_MATCHED_GENES = 4

# Dataset-specific score centering is performed after raw mean-expression
# scores are calculated.
NORMALIZATION_TARGET_SUM = 10_000.0

STAGE_ORDER = {
    "diagnosis": 0,
    "end_of_induction": 1,
    "remission": 2,
    "relapse": 3,
    "unknown": 99,
}


# =============================================================================
# Core molecular modules
# =============================================================================

MOLECULAR_MODULES: dict[str, dict[str, Any]] = {
    "stemness_self_renewal": {
        "description": (
            "Hematopoietic stem/progenitor identity, self-renewal, "
            "developmental plasticity, and leukemia-propagating capacity."
        ),
        "mechanistic_axis": (
            "Attractor-state position and phenotypic persistence"
        ),
        "genes": [
            "CD34",
            "KIT",
            "PROM1",
            "MEIS1",
            "HOXA9",
            "HOXA10",
            "HLF",
            "GATA2",
            "LMO2",
            "SOX4",
            "HOPX",
            "BMI1",
            "MYB",
            "MECOM",
            "ERG",
            "RUNX1",
        ],
    },

    "proliferative_amplification": {
        "description": (
            "Cell-cycle progression, DNA synthesis, mitosis, and "
            "proliferative expansion."
        ),
        "mechanistic_axis": (
            "Branching-like proliferative amplification"
        ),
        "genes": [
            "MKI67",
            "TOP2A",
            "PCNA",
            "MCM2",
            "MCM3",
            "MCM4",
            "MCM5",
            "MCM6",
            "MCM7",
            "TYMS",
            "TK1",
            "UBE2C",
            "BIRC5",
            "CDK1",
            "CCNA2",
            "CCNB1",
            "CCNB2",
            "CDC20",
            "CENPF",
            "AURKA",
            "AURKB",
        ],
    },

    "dna_damage_replication_stress": {
        "description": (
            "DNA-damage sensing, replication-fork stress, checkpoint "
            "activation, and repair-associated signaling."
        ),
        "mechanistic_axis": (
            "Molecular perturbation and restoring-selection pressure"
        ),
        "genes": [
            "ATM",
            "ATR",
            "CHEK1",
            "CHEK2",
            "TP53",
            "GADD45A",
            "GADD45B",
            "DDB2",
            "XPC",
            "RAD51",
            "BRCA1",
            "BRCA2",
            "FANCD2",
            "RPA1",
            "RPA2",
            "CLSPN",
            "H2AX",
            "PARP1",
            "MRE11",
            "NBN",
        ],
    },

    "apoptosis_cell_death_pressure": {
        "description": (
            "Intrinsic and extrinsic apoptosis, stress-induced death "
            "signaling, and treatment-associated cell-death pressure."
        ),
        "mechanistic_axis": (
            "Negative selection and restoring pressure"
        ),
        "genes": [
            "BAX",
            "BAK1",
            "BBC3",
            "PMAIP1",
            "BCL2L11",
            "FAS",
            "FADD",
            "CASP3",
            "CASP7",
            "CASP8",
            "CASP9",
            "APAF1",
            "DDIT3",
            "BNIP3",
            "GADD45A",
            "TNFRSF10B",
        ],
    },

    "oxidative_mitochondrial_stress": {
        "description": (
            "Reactive-oxygen-species defense, mitochondrial stress, "
            "redox adaptation, and oxidative damage response."
        ),
        "mechanistic_axis": (
            "Stress-associated displacement and ecological escape pressure"
        ),
        "genes": [
            "HMOX1",
            "NQO1",
            "SOD1",
            "SOD2",
            "GPX1",
            "GPX4",
            "PRDX1",
            "PRDX2",
            "PRDX3",
            "TXN",
            "TXNRD1",
            "GCLC",
            "GCLM",
            "HIF1A",
            "BNIP3",
            "ATF4",
            "DDIT3",
            "SESN2",
        ],
    },

    "inflammatory_immune_interaction": {
        "description": (
            "Interferon response, inflammatory signaling, antigen "
            "presentation, and leukemia–immune ecological interaction."
        ),
        "mechanistic_axis": (
            "Ecological-context coupling and microenvironmental selection"
        ),
        "genes": [
            "STAT1",
            "STAT2",
            "IRF1",
            "IRF7",
            "ISG15",
            "IFIT1",
            "IFIT2",
            "IFIT3",
            "MX1",
            "OAS1",
            "OAS2",
            "CXCL10",
            "CCL2",
            "TNF",
            "NFKB1",
            "RELA",
            "HLA-DRA",
            "HLA-DPA1",
            "HLA-DPB1",
            "B2M",
        ],
    },
}


# Additional diagnostic programs. These are scored but are not part of
# the six principal modules.

DIAGNOSTIC_MODULES: dict[str, dict[str, Any]] = {
    "immediate_early_stress": {
        "description": (
            "Acute immediate-early and heat-shock transcriptional response."
        ),
        "mechanistic_axis": "Technical and biological stress diagnostic",
        "genes": [
            "FOS",
            "JUN",
            "JUNB",
            "DUSP1",
            "ATF3",
            "IER2",
            "HSPA1A",
            "HSPA1B",
            "HSP90AA1",
            "DNAJB1",
        ],
    },

    "anti_apoptotic_survival": {
        "description": (
            "Anti-apoptotic and therapy-tolerant survival signaling."
        ),
        "mechanistic_axis": (
            "Persistence and resistance to negative selection"
        ),
        "genes": [
            "BCL2",
            "BCL2L1",
            "MCL1",
            "BIRC2",
            "BIRC3",
            "BIRC5",
            "XIAP",
            "CFLAR",
            "AKT1",
            "STAT5A",
            "STAT5B",
        ],
    },

    "myeloid_differentiation": {
        "description": (
            "Myeloid lineage maturation and differentiated effector state."
        ),
        "mechanistic_axis": "Lineage-state reference",
        "genes": [
            "SPI1",
            "CEBPA",
            "CEBPB",
            "MPO",
            "ELANE",
            "AZU1",
            "CTSG",
            "LYZ",
            "LST1",
            "FCER1G",
            "TYROBP",
            "S100A8",
            "S100A9",
        ],
    },
}

ALL_MODULES = {
    **MOLECULAR_MODULES,
    **DIAGNOSTIC_MODULES,
}


# =============================================================================
# Logging and arguments
# =============================================================================

def configure_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("score_molecular_modules")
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


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score molecular modules in harmonized GSE235063 "
            "and annotated GSE235923 single-cell data."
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
        help="Optional GSE235063 harmonized H5AD path.",
    )

    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Optional GSE235923 annotated H5AD path.",
    )

    parser.add_argument(
        "--compression",
        choices=["gzip", "lzf", "none"],
        default="lzf",
    )

    parser.add_argument(
        "--skip-cell-parquet",
        action="store_true",
        help=(
            "Do not write cell-level Parquet tables. "
            "H5AD outputs will still contain all scores."
        ),
    )

    return parser.parse_args()


# =============================================================================
# Matrix utilities
# =============================================================================

def ensure_sparse_csr(matrix: Any) -> sparse.csr_matrix:
    if sparse.issparse(matrix):
        return matrix.tocsr()

    return sparse.csr_matrix(matrix)


def normalize_log1p_sparse(
    matrix: sparse.csr_matrix,
    target_sum: float = NORMALIZATION_TARGET_SUM,
) -> sparse.csr_matrix:
    matrix = ensure_sparse_csr(matrix).astype(np.float32)

    totals = np.asarray(
        matrix.sum(axis=1)
    ).ravel()

    scaling = np.divide(
        target_sum,
        totals,
        out=np.zeros_like(
            totals,
            dtype=np.float32,
        ),
        where=totals > 0,
    )

    normalized = sparse.diags(
        scaling
    ).dot(matrix).tocsr()

    normalized.data = np.log1p(
        normalized.data
    )

    return normalized


def get_gene_lookup(
    var_names: pd.Index,
) -> dict[str, int]:
    return {
        str(gene).upper(): index
        for index, gene in enumerate(var_names)
    }


def calculate_module_score(
    normalized_matrix: sparse.csr_matrix,
    gene_lookup: dict[str, int],
    requested_genes: list[str],
) -> tuple[np.ndarray, list[str]]:
    matched_indices = []
    matched_genes = []

    for gene in requested_genes:
        index = gene_lookup.get(
            gene.upper()
        )

        if index is not None:
            matched_indices.append(index)
            matched_genes.append(gene)

    if len(matched_indices) < MIN_MATCHED_GENES:
        score = np.full(
            normalized_matrix.shape[0],
            np.nan,
            dtype=np.float32,
        )

        return score, matched_genes

    score = np.asarray(
        normalized_matrix[
            :,
            matched_indices,
        ].mean(axis=1)
    ).ravel()

    return (
        score.astype(np.float32),
        matched_genes,
    )


def robust_standardize(
    values: np.ndarray,
) -> np.ndarray:
    """
    Median/IQR standardization.

    This is less sensitive than a mean/SD z-score to damaged cells
    and extreme expression values.
    """
    values = np.asarray(
        values,
        dtype=float,
    )

    result = np.full(
        values.shape,
        np.nan,
        dtype=np.float32,
    )

    valid = np.isfinite(values)

    if valid.sum() < 2:
        return result

    median = np.nanmedian(
        values[valid]
    )

    q25, q75 = np.nanquantile(
        values[valid],
        [0.25, 0.75],
    )

    iqr = q75 - q25

    if iqr <= 0:
        standard_deviation = np.nanstd(
            values[valid]
        )

        if standard_deviation <= 0:
            result[valid] = 0.0
            return result

        result[valid] = (
            values[valid] - median
        ) / standard_deviation

        return result

    result[valid] = (
        values[valid] - median
    ) / iqr

    return result


# =============================================================================
# Metadata preparation
# =============================================================================

def normalize_stage_label(
    values: pd.Series,
) -> pd.Series:
    normalized = (
        values.astype("string")
        .fillna("unknown")
        .str.strip()
        .str.lower()
        .str.replace(
            r"[\s\-]+",
            "_",
            regex=True,
        )
    )

    aliases = {
        "dx": "diagnosis",
        "diagnostic": "diagnosis",
        "diagnosis": "diagnosis",
        "eoi": "end_of_induction",
        "end_of_induction": "end_of_induction",
        "end_of_induction_therapy": "end_of_induction",
        "remission": "remission",
        "rel": "relapse",
        "relapse": "relapse",
    }

    return normalized.map(
        aliases
    ).fillna(normalized)


def find_first_available_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    for column in candidates:
        if column in dataframe.columns:
            return column

    return None


def prepare_reference_metadata(
    reference: ad.AnnData,
) -> None:
    reference.obs["dataset"] = "GSE235063"

    stage_column = find_first_available_column(
        reference.obs,
        [
            "clinical_stage",
            "analysis_stage",
            "stage",
            "sample_stage",
        ],
    )

    if stage_column is not None:
        reference.obs["clinical_stage_05"] = (
            normalize_stage_label(
                reference.obs[stage_column]
            )
        )
    else:
        reference.obs[
            "clinical_stage_05"
        ] = "unknown"

    patient_column = find_first_available_column(
        reference.obs,
        [
            "analysis_patient_id",
            "patient_id",
            "Patient_ID",
            "patient",
        ],
    )

    if patient_column is not None:
        reference.obs[
            "analysis_patient_id_05"
        ] = (
            reference.obs[patient_column]
            .astype("string")
            .fillna("unknown")
        )
    else:
        reference.obs[
            "analysis_patient_id_05"
        ] = "unknown"

    sample_column = find_first_available_column(
        reference.obs,
        [
            "gsm",
            "sample_id",
            "sample",
        ],
    )

    if sample_column is not None:
        reference.obs["sample_id_05"] = (
            reference.obs[sample_column]
            .astype("string")
            .fillna("unknown")
        )
    else:
        reference.obs[
            "sample_id_05"
        ] = "unknown"

    if "malignant_status" in reference.obs.columns:
        reference.obs[
            "analysis_compartment"
        ] = (
            reference.obs["malignant_status"]
            .astype("string")
            .fillna("unknown")
            .str.lower()
        )
    else:
        reference.obs[
            "analysis_compartment"
        ] = "unknown"

    reference.obs["qc_tier"] = (
        "published_processed_reference"
    )

    reference.obs["include_primary_05"] = True
    reference.obs[
        "include_sensitivity_a_05"
    ] = True
    reference.obs[
        "include_sensitivity_b_05"
    ] = True


def prepare_target_metadata(
    target: ad.AnnData,
) -> None:
    target.obs["dataset"] = "GSE235923"

    target.obs["clinical_stage_05"] = (
        normalize_stage_label(
            target.obs["clinical_stage"]
        )
    )

    target.obs[
        "analysis_patient_id_05"
    ] = (
        target.obs["analysis_patient_id"]
        .astype("string")
        .fillna("unknown")
    )

    target.obs["sample_id_05"] = (
        target.obs["gsm"]
        .astype("string")
        .fillna("unknown")
    )

    status = (
        target.obs[
            "provisional_malignant_status"
        ]
        .astype("string")
        .fillna("uncertain")
    )

    target.obs[
        "analysis_compartment"
    ] = status.map(
        {
            "candidate_malignant": "malignant",
            "candidate_nonmalignant": "nonmalignant",
            "uncertain": "uncertain",
        }
    ).fillna("uncertain")

    if "qc_pass_04" not in target.obs.columns:
        raise ValueError(
            "GSE235923 target object lacks qc_pass_04. "
            "Run Script 04 first."
        )

    qc_pass = (
        target.obs["qc_pass_04"]
        .astype(bool)
        .to_numpy()
    )

    patient = (
        target.obs[
            "analysis_patient_id_05"
        ]
        .astype(str)
        .to_numpy()
    )

    stage = (
        target.obs[
            "clinical_stage_05"
        ]
        .astype(str)
        .to_numpy()
    )

    is_sample6_relapse = (
        (patient == "Sample6")
        & (stage == "relapse")
    )

    is_sample5_relapse = (
        (patient == "Sample5")
        & (stage == "relapse")
    )

    # Primary:
    # conservative QC and exclusion of Sample6 relapse.
    include_primary = (
        qc_pass
        & ~is_sample6_relapse
    )

    # Sensitivity A:
    # conservative QC everywhere, including Sample6 relapse.
    include_sensitivity_a = qc_pass.copy()

    # Sensitivity B:
    # all Sample5 relapse cells, conservative QC elsewhere,
    # Sample6 relapse excluded.
    include_sensitivity_b = (
        (
            qc_pass
            | is_sample5_relapse
        )
        & ~is_sample6_relapse
    )

    target.obs[
        "include_primary_05"
    ] = include_primary

    target.obs[
        "include_sensitivity_a_05"
    ] = include_sensitivity_a

    target.obs[
        "include_sensitivity_b_05"
    ] = include_sensitivity_b

    tier_labels = np.full(
        target.n_obs,
        "excluded_all_tiers",
        dtype=object,
    )

    tier_labels[
        include_sensitivity_a
    ] = "sensitivity_a"

    tier_labels[
        include_sensitivity_b
    ] = "sensitivity_b"

    tier_labels[
        include_primary
    ] = "primary"

    target.obs["qc_tier"] = tier_labels


# =============================================================================
# Module scoring
# =============================================================================

def score_modules(
    adata: ad.AnnData,
    dataset_name: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info(
        "Normalizing %s expression matrix.",
        dataset_name,
    )

    normalized = normalize_log1p_sparse(
        ensure_sparse_csr(adata.X)
    )

    gene_lookup = get_gene_lookup(
        pd.Index(adata.var_names)
    )

    inventory_rows = []

    for module_name, specification in ALL_MODULES.items():
        score, matched_genes = (
            calculate_module_score(
                normalized_matrix=normalized,
                gene_lookup=gene_lookup,
                requested_genes=specification[
                    "genes"
                ],
            )
        )

        raw_column = (
            f"module_raw_{module_name}"
        )

        standardized_column = (
            f"module_score_{module_name}"
        )

        adata.obs[raw_column] = score

        adata.obs[
            standardized_column
        ] = robust_standardize(score)

        inventory_rows.append(
            {
                "dataset": dataset_name,
                "module": module_name,
                "module_type": (
                    "core"
                    if module_name
                    in MOLECULAR_MODULES
                    else "diagnostic"
                ),
                "description": specification[
                    "description"
                ],
                "mechanistic_axis": specification[
                    "mechanistic_axis"
                ],
                "n_requested_genes": len(
                    specification["genes"]
                ),
                "n_matched_genes": len(
                    matched_genes
                ),
                "fraction_matched": (
                    len(matched_genes)
                    / len(
                        specification[
                            "genes"
                        ]
                    )
                ),
                "matched_genes": ";".join(
                    matched_genes
                ),
                "missing_genes": ";".join(
                    [
                        gene
                        for gene
                        in specification[
                            "genes"
                        ]
                        if gene
                        not in matched_genes
                    ]
                ),
            }
        )

        logger.info(
            "%s | %s: matched %d/%d genes",
            dataset_name,
            module_name,
            len(matched_genes),
            len(specification["genes"]),
        )

    return pd.DataFrame(
        inventory_rows
    )


# =============================================================================
# Cell-level exports
# =============================================================================

def build_cell_score_table(
    adata: ad.AnnData,
) -> pd.DataFrame:
    metadata_columns = [
        "dataset",
        "sample_id_05",
        "analysis_patient_id_05",
        "clinical_stage_05",
        "analysis_compartment",
        "qc_tier",
        "include_primary_05",
        "include_sensitivity_a_05",
        "include_sensitivity_b_05",
    ]

    optional_columns = [
        "gsm",
        "provisional_malignant_status",
        "malignant_probability",
        "provisional_cell_type",
        "qc_pass_04",
        "pct_counts_mito_calculated",
        "n_genes_by_counts_calculated",
        "total_counts_calculated",
    ]

    available_columns = [
        column
        for column in (
            metadata_columns
            + optional_columns
        )
        if column in adata.obs.columns
    ]

    score_columns = [
        column
        for column in adata.obs.columns
        if column.startswith(
            "module_score_"
        )
    ]

    table = adata.obs[
        available_columns
        + score_columns
    ].copy()

    table.insert(
        0,
        "cell_id",
        adata.obs_names.astype(str),
    )

    return table.reset_index(drop=True)


# =============================================================================
# Summary utilities
# =============================================================================

def summarize_scores(
    cell_scores: pd.DataFrame,
    group_columns: list[str],
    tier_name: str,
    inclusion_column: str | None,
) -> pd.DataFrame:
    data = cell_scores.copy()

    if inclusion_column is not None:
        data = data.loc[
            data[inclusion_column].astype(bool)
        ].copy()

    score_columns = [
        column
        for column in data.columns
        if column.startswith(
            "module_score_"
        )
    ]

    rows = []

    for keys, group in data.groupby(
        group_columns,
        observed=True,
        dropna=False,
    ):
        if not isinstance(
            keys,
            tuple,
        ):
            keys = (keys,)

        group_metadata = dict(
            zip(
                group_columns,
                keys,
            )
        )

        for module_column in score_columns:
            values = pd.to_numeric(
                group[module_column],
                errors="coerce",
            )

            valid = values.dropna()

            row = {
                **group_metadata,
                "analysis_tier": tier_name,
                "module": module_column.replace(
                    "module_score_",
                    "",
                ),
                "n_cells_total": int(
                    len(group)
                ),
                "n_cells_scored": int(
                    valid.shape[0]
                ),
                "mean_score": float(
                    valid.mean()
                ) if len(valid) else np.nan,
                "median_score": float(
                    valid.median()
                ) if len(valid) else np.nan,
                "standard_deviation": float(
                    valid.std(ddof=1)
                ) if len(valid) > 1 else np.nan,
                "q25_score": float(
                    valid.quantile(0.25)
                ) if len(valid) else np.nan,
                "q75_score": float(
                    valid.quantile(0.75)
                ) if len(valid) else np.nan,
                "standard_error": (
                    float(
                        valid.std(ddof=1)
                        / np.sqrt(len(valid))
                    )
                    if len(valid) > 1
                    else np.nan
                ),
            }

            rows.append(row)

    return pd.DataFrame(rows)


def build_all_summaries(
    reference_scores: pd.DataFrame,
    target_scores: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    reference_sample = summarize_scores(
        cell_scores=reference_scores,
        group_columns=[
            "dataset",
            "sample_id_05",
            "analysis_patient_id_05",
            "clinical_stage_05",
            "analysis_compartment",
        ],
        tier_name=(
            "published_processed_reference"
        ),
        inclusion_column=None,
    )

    target_sample_tables = []

    tier_definitions = {
        "primary": "include_primary_05",
        "sensitivity_a": (
            "include_sensitivity_a_05"
        ),
        "sensitivity_b": (
            "include_sensitivity_b_05"
        ),
    }

    for tier_name, inclusion_column in tier_definitions.items():
        target_sample_tables.append(
            summarize_scores(
                cell_scores=target_scores,
                group_columns=[
                    "dataset",
                    "sample_id_05",
                    "analysis_patient_id_05",
                    "clinical_stage_05",
                    "analysis_compartment",
                ],
                tier_name=tier_name,
                inclusion_column=(
                    inclusion_column
                ),
            )
        )

    sample_summary = pd.concat(
        [
            reference_sample,
            *target_sample_tables,
        ],
        ignore_index=True,
    )

    patient_stage_tables = []

    for tier_name, inclusion_column in tier_definitions.items():
        patient_stage_tables.append(
            summarize_scores(
                cell_scores=target_scores,
                group_columns=[
                    "dataset",
                    "analysis_patient_id_05",
                    "clinical_stage_05",
                    "analysis_compartment",
                ],
                tier_name=tier_name,
                inclusion_column=(
                    inclusion_column
                ),
            )
        )

    patient_stage_summary = pd.concat(
        patient_stage_tables,
        ignore_index=True,
    )

    compartment_tables = [
        summarize_scores(
            cell_scores=reference_scores,
            group_columns=[
                "dataset",
                "clinical_stage_05",
                "analysis_compartment",
            ],
            tier_name=(
                "published_processed_reference"
            ),
            inclusion_column=None,
        )
    ]

    for tier_name, inclusion_column in tier_definitions.items():
        compartment_tables.append(
            summarize_scores(
                cell_scores=target_scores,
                group_columns=[
                    "dataset",
                    "clinical_stage_05",
                    "analysis_compartment",
                ],
                tier_name=tier_name,
                inclusion_column=(
                    inclusion_column
                ),
            )
        )

    compartment_summary = pd.concat(
        compartment_tables,
        ignore_index=True,
    )

    return (
        sample_summary,
        patient_stage_summary,
        compartment_summary,
    )


# =============================================================================
# QC-tier summaries
# =============================================================================

def build_qc_tier_cell_counts(
    target_scores: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    tier_definitions = {
        "primary": "include_primary_05",
        "sensitivity_a": (
            "include_sensitivity_a_05"
        ),
        "sensitivity_b": (
            "include_sensitivity_b_05"
        ),
    }

    for tier, inclusion_column in tier_definitions.items():
        data = target_scores.loc[
            target_scores[
                inclusion_column
            ].astype(bool)
        ]

        counts = (
            data.groupby(
                [
                    "sample_id_05",
                    "analysis_patient_id_05",
                    "clinical_stage_05",
                    "analysis_compartment",
                ],
                observed=True,
            )
            .size()
            .rename("n_cells")
            .reset_index()
        )

        counts["analysis_tier"] = tier
        rows.append(counts)

    return pd.concat(
        rows,
        ignore_index=True,
    )


def build_qc_tier_sensitivity(
    sample_summary: pd.DataFrame,
) -> pd.DataFrame:
    target = sample_summary.loc[
        sample_summary["dataset"]
        == "GSE235923"
    ].copy()

    index_columns = [
        "sample_id_05",
        "analysis_patient_id_05",
        "clinical_stage_05",
        "analysis_compartment",
        "module",
    ]

    pivot = target.pivot_table(
        index=index_columns,
        columns="analysis_tier",
        values="median_score",
        observed=True,
    ).reset_index()

    for tier in [
        "primary",
        "sensitivity_a",
        "sensitivity_b",
    ]:
        if tier not in pivot.columns:
            pivot[tier] = np.nan

    pivot[
        "delta_sensitivity_a_minus_primary"
    ] = (
        pivot["sensitivity_a"]
        - pivot["primary"]
    )

    pivot[
        "delta_sensitivity_b_minus_primary"
    ] = (
        pivot["sensitivity_b"]
        - pivot["primary"]
    )

    return pivot


# =============================================================================
# Longitudinal relapse comparison
# =============================================================================

def build_relapse_module_comparison(
    patient_stage_summary: pd.DataFrame,
) -> pd.DataFrame:
    data = patient_stage_summary.loc[
        (
            patient_stage_summary[
                "dataset"
            ] == "GSE235923"
        )
        & (
            patient_stage_summary[
                "analysis_compartment"
            ] == "malignant"
        )
    ].copy()

    rows = []

    index_columns = [
        "analysis_patient_id_05",
        "analysis_tier",
        "module",
    ]

    for keys, group in data.groupby(
        index_columns,
        observed=True,
    ):
        patient, tier, module = keys

        stage_values = (
            group.set_index(
                "clinical_stage_05"
            )["median_score"]
            .to_dict()
        )

        diagnosis = stage_values.get(
            "diagnosis",
            np.nan,
        )

        end_of_induction = stage_values.get(
            "end_of_induction",
            np.nan,
        )

        relapse = stage_values.get(
            "relapse",
            np.nan,
        )

        rows.append(
            {
                "analysis_patient_id_05": patient,
                "analysis_tier": tier,
                "module": module,
                "diagnosis_score": diagnosis,
                "end_of_induction_score": (
                    end_of_induction
                ),
                "relapse_score": relapse,
                "delta_eoi_minus_diagnosis": (
                    end_of_induction
                    - diagnosis
                    if np.isfinite(
                        end_of_induction
                    )
                    and np.isfinite(
                        diagnosis
                    )
                    else np.nan
                ),
                "delta_relapse_minus_diagnosis": (
                    relapse
                    - diagnosis
                    if np.isfinite(
                        relapse
                    )
                    and np.isfinite(
                        diagnosis
                    )
                    else np.nan
                ),
                "delta_relapse_minus_eoi": (
                    relapse
                    - end_of_induction
                    if np.isfinite(relapse)
                    and np.isfinite(
                        end_of_induction
                    )
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# Module correlations
# =============================================================================

def build_module_correlations(
    target_scores: pd.DataFrame,
) -> pd.DataFrame:
    data = target_scores.loc[
        target_scores[
            "include_primary_05"
        ].astype(bool)
    ].copy()

    score_columns = [
        f"module_score_{module}"
        for module in MOLECULAR_MODULES
    ]

    rows = []

    for compartment, group in data.groupby(
        "analysis_compartment",
        observed=True,
    ):
        correlation = group[
            score_columns
        ].corr(
            method="spearman"
        )

        for module_a in correlation.index:
            for module_b in correlation.columns:
                rows.append(
                    {
                        "dataset": "GSE235923",
                        "analysis_tier": "primary",
                        "analysis_compartment": (
                            compartment
                        ),
                        "module_a": module_a.replace(
                            "module_score_",
                            "",
                        ),
                        "module_b": module_b.replace(
                            "module_score_",
                            "",
                        ),
                        "spearman_correlation": float(
                            correlation.loc[
                                module_a,
                                module_b,
                            ]
                        ),
                    }
                )

    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================

def save_current_figure(
    output_path: Path,
) -> None:
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_module_scores_by_stage(
    compartment_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    data = compartment_summary.loc[
        (
            compartment_summary[
                "dataset"
            ] == "GSE235923"
        )
        & (
            compartment_summary[
                "analysis_tier"
            ] == "primary"
        )
        & (
            compartment_summary[
                "analysis_compartment"
            ] == "malignant"
        )
        & (
            compartment_summary[
                "module"
            ].isin(
                MOLECULAR_MODULES.keys()
            )
        )
    ].copy()

    if data.empty:
        return

    data["stage_order"] = (
        data["clinical_stage_05"]
        .map(STAGE_ORDER)
        .fillna(99)
    )

    stages = (
        data[
            [
                "clinical_stage_05",
                "stage_order",
            ]
        ]
        .drop_duplicates()
        .sort_values("stage_order")
    )

    stage_names = (
        stages["clinical_stage_05"]
        .tolist()
    )

    modules = list(
        MOLECULAR_MODULES.keys()
    )

    x = np.arange(
        len(stage_names)
    )

    width = 0.12

    plt.figure(figsize=(13, 7))

    for index, module in enumerate(
        modules
    ):
        module_data = (
            data.loc[
                data["module"] == module
            ]
            .set_index(
                "clinical_stage_05"
            )
            .reindex(stage_names)
        )

        offset = (
            index
            - (len(modules) - 1) / 2
        ) * width

        plt.bar(
            x + offset,
            module_data[
                "median_score"
            ].to_numpy(),
            width=width,
            label=module,
        )

    plt.axhline(
        0,
        linewidth=1,
    )

    plt.xticks(
        x,
        stage_names,
        rotation=25,
    )

    plt.ylabel(
        "Median robust-standardized module score"
    )

    plt.title(
        "GSE235923 malignant-cell molecular modules by stage\n"
        "Primary QC tier"
    )

    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    save_current_figure(
        output_path
    )


def plot_module_scores_by_compartment(
    compartment_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    data = compartment_summary.loc[
        (
            compartment_summary[
                "dataset"
            ] == "GSE235923"
        )
        & (
            compartment_summary[
                "analysis_tier"
            ] == "primary"
        )
        & (
            compartment_summary[
                "module"
            ].isin(
                MOLECULAR_MODULES.keys()
            )
        )
    ].copy()

    if data.empty:
        return

    aggregate = (
        data.groupby(
            [
                "analysis_compartment",
                "module",
            ],
            observed=True,
        )["median_score"]
        .median()
        .reset_index()
    )

    pivot = aggregate.pivot(
        index="module",
        columns="analysis_compartment",
        values="median_score",
    )

    axis = pivot.plot(
        kind="bar",
        figsize=(12, 7),
    )

    axis.axhline(
        0,
        linewidth=1,
    )

    axis.set_ylabel(
        "Median module score across stages"
    )

    axis.set_xlabel(
        "Molecular module"
    )

    axis.set_title(
        "Molecular modules by provisional cellular compartment"
    )

    plt.xticks(
        rotation=35,
        ha="right",
    )

    save_current_figure(
        output_path
    )


def plot_relapse_module_profiles(
    relapse_comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    data = relapse_comparison.loc[
        (
            relapse_comparison[
                "analysis_tier"
            ] == "primary"
        )
        & (
            relapse_comparison[
                "analysis_patient_id_05"
            ].isin(
                ["Sample5", "Sample6"]
            )
        )
        & (
            relapse_comparison[
                "module"
            ].isin(
                MOLECULAR_MODULES.keys()
            )
        )
    ].copy()

    if data.empty:
        return

    pivot = data.pivot(
        index="module",
        columns="analysis_patient_id_05",
        values="delta_relapse_minus_eoi",
    )

    axis = pivot.plot(
        kind="bar",
        figsize=(12, 7),
    )

    axis.axhline(
        0,
        linewidth=1,
    )

    axis.set_ylabel(
        "Relapse minus end-of-induction median score"
    )

    axis.set_xlabel(
        "Molecular module"
    )

    axis.set_title(
        "Longitudinal molecular change at relapse"
    )

    plt.xticks(
        rotation=35,
        ha="right",
    )

    save_current_figure(
        output_path
    )


def plot_patient_longitudinal_modules(
    patient_stage_summary: pd.DataFrame,
    patient: str,
    output_path: Path,
) -> None:
    data = patient_stage_summary.loc[
        (
            patient_stage_summary[
                "dataset"
            ] == "GSE235923"
        )
        & (
            patient_stage_summary[
                "analysis_patient_id_05"
            ] == patient
        )
        & (
            patient_stage_summary[
                "analysis_tier"
            ] == "primary"
        )
        & (
            patient_stage_summary[
                "analysis_compartment"
            ] == "malignant"
        )
        & (
            patient_stage_summary[
                "module"
            ].isin(
                MOLECULAR_MODULES.keys()
            )
        )
    ].copy()

    if data.empty:
        return

    data["stage_order"] = (
        data["clinical_stage_05"]
        .map(STAGE_ORDER)
        .fillna(99)
    )

    plt.figure(figsize=(10, 7))

    for module, group in data.groupby(
        "module",
        observed=True,
    ):
        group = group.sort_values(
            "stage_order"
        )

        plt.plot(
            group["clinical_stage_05"],
            group["median_score"],
            marker="o",
            label=module,
        )

    plt.axhline(
        0,
        linewidth=1,
    )

    plt.ylabel(
        "Median malignant-cell module score"
    )

    plt.xlabel(
        "Clinical stage"
    )

    plt.title(
        f"{patient} longitudinal molecular-module profile\n"
        "Primary QC tier"
    )

    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    save_current_figure(
        output_path
    )


def plot_qc_tier_sensitivity(
    sensitivity: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Generate one QC-tier sensitivity figure per relapse patient.

    Missing tier values are not plotted as zero. They are annotated
    as excluded or unavailable.
    """
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for patient in ["Sample5", "Sample6"]:
        data = sensitivity.loc[
            (
                sensitivity[
                    "analysis_patient_id_05"
                ] == patient
            )
            & (
                sensitivity[
                    "analysis_compartment"
                ] == "malignant"
            )
            & (
                sensitivity[
                    "clinical_stage_05"
                ] == "relapse"
            )
            & (
                sensitivity[
                    "module"
                ].isin(
                    MOLECULAR_MODULES.keys()
                )
            )
        ].copy()

        if data.empty:
            continue

        module_order = list(
            MOLECULAR_MODULES.keys()
        )

        data["module"] = pd.Categorical(
            data["module"],
            categories=module_order,
            ordered=True,
        )

        data = data.sort_values(
            "module"
        )

        x = np.arange(len(data))
        width = 0.25

        plt.figure(
            figsize=(12, 7)
        )

        tier_specs = [
            ("primary", -width, "Primary"),
            (
                "sensitivity_a",
                0,
                "Sensitivity A",
            ),
            (
                "sensitivity_b",
                width,
                "Sensitivity B",
            ),
        ]

        for column, offset, label in tier_specs:
            values = pd.to_numeric(
                data[column],
                errors="coerce",
            ).to_numpy()

            valid = np.isfinite(values)

            plt.bar(
                x[valid] + offset,
                values[valid],
                width=width,
                label=label,
            )

            missing = ~valid

            for x_position in x[missing] + offset:
                plt.text(
                    x_position,
                    0.02,
                    "excluded",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

        plt.axhline(
            0,
            linewidth=1,
        )

        plt.xticks(
            x,
            [
                str(module).replace(
                    "_",
                    "\n",
                )
                for module in data["module"]
            ],
            rotation=0,
            fontsize=8,
        )

        plt.ylabel(
            "Median malignant-cell module score"
        )

        plt.title(
            f"{patient} relapse molecular scores across QC tiers"
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            output_dir
            / (
                f"{patient.lower()}_"
                "qc_tier_sensitivity.png"
            ),
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


def plot_module_correlation_heatmap(
    correlations: pd.DataFrame,
    output_path: Path,
) -> None:
    data = correlations.loc[
        correlations[
            "analysis_compartment"
        ] == "malignant"
    ].copy()

    if data.empty:
        return

    matrix = data.pivot(
        index="module_a",
        columns="module_b",
        values="spearman_correlation",
    )

    plt.figure(figsize=(9, 8))

    image = plt.imshow(
        matrix.to_numpy(),
        aspect="auto",
        vmin=-1,
        vmax=1,
    )

    plt.colorbar(
        image,
        label="Spearman correlation",
    )

    plt.xticks(
        np.arange(len(matrix.columns)),
        matrix.columns,
        rotation=90,
        fontsize=8,
    )

    plt.yticks(
        np.arange(len(matrix.index)),
        matrix.index,
        fontsize=8,
    )

    plt.title(
        "Core molecular-module correlations\n"
        "GSE235923 candidate malignant cells, primary tier"
    )

    save_current_figure(
        output_path
    )


# =============================================================================
# H5AD writing utilities
# =============================================================================

def sanitize_for_h5ad(
    adata: ad.AnnData,
) -> None:
    adata.obs_names = (
        adata.obs_names.astype(str)
    )

    index_name = adata.obs_names.name

    if (
        index_name is not None
        and index_name
        in adata.obs.columns
    ):
        column_values = (
            adata.obs[index_name]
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
                columns=[index_name]
            )
        else:
            adata.obs = adata.obs.rename(
                columns={
                    index_name:
                    f"{index_name}_original_column"
                }
            )

    for column in adata.obs.columns:
        if (
            adata.obs[column].dtype
            == object
        ):
            adata.obs[column] = (
                adata.obs[column]
                .astype("string")
            )

    for column in adata.var.columns:
        if (
            adata.var[column].dtype
            == object
        ):
            adata.var[column] = (
                adata.var[column]
                .astype("string")
            )


# =============================================================================
# Report
# =============================================================================

def write_report(
    output_path: Path,
    reference: ad.AnnData,
    target: ad.AnnData,
    inventory: pd.DataFrame,
    tier_counts: pd.DataFrame,
    relapse_comparison: pd.DataFrame,
    compartment_summary: pd.DataFrame,
) -> None:
    lines = []

    lines.append(
        "# Molecular Module Scoring Report"
    )
    lines.append("")

    lines.append("## Dataset scope")
    lines.append("")
    lines.append(
        f"- GSE235063 cells: {reference.n_obs:,}"
    )
    lines.append(
        f"- GSE235923 cells: {target.n_obs:,}"
    )
    lines.append("")

    lines.append("## Core molecular modules")
    lines.append("")

    for module, specification in MOLECULAR_MODULES.items():
        lines.append(
            f"### {module}"
        )
        lines.append("")
        lines.append(
            specification["description"]
        )
        lines.append("")
        lines.append(
            "**Mechanistic interpretation:** "
            + specification[
                "mechanistic_axis"
            ]
        )
        lines.append("")

    lines.append("## Module gene coverage")
    lines.append("")
    lines.append(
        inventory.to_markdown(
            index=False
        )
    )
    lines.append("")

    lines.append("## GSE235923 QC-tier cell counts")
    lines.append("")
    lines.append(
        tier_counts.to_markdown(
            index=False
        )
    )
    lines.append("")

    lines.append(
        "## Malignant-compartment relapse comparisons"
    )
    lines.append("")

    selected_relapse = relapse_comparison.loc[
        relapse_comparison[
            "analysis_patient_id_05"
        ].isin(
            ["Sample5", "Sample6"]
        )
    ]

    lines.append(
        selected_relapse.to_markdown(
            index=False
        )
    )
    lines.append("")

    lines.append(
        "## Primary-tier stage and compartment summary"
    )
    lines.append("")

    selected_compartment = (
        compartment_summary.loc[
            (
                compartment_summary[
                    "dataset"
                ] == "GSE235923"
            )
            & (
                compartment_summary[
                    "analysis_tier"
                ] == "primary"
            )
            & (
                compartment_summary[
                    "module"
                ].isin(
                    MOLECULAR_MODULES.keys()
                )
            )
        ]
    )

    lines.append(
        selected_compartment.to_markdown(
            index=False
        )
    )
    lines.append("")

    lines.append("## Analysis policy")
    lines.append("")
    lines.append(
        "- Primary: conservative-QC cells with Sample6 relapse excluded."
    )
    lines.append(
        "- Sensitivity A: conservative-QC cells including the "
        "small Sample6 relapse QC-passing subset."
    )
    lines.append(
        "- Sensitivity B: all Sample5 relapse cells, conservative-QC "
        "cells elsewhere, and Sample6 relapse excluded."
    )
    lines.append(
        "- Candidate malignant and nonmalignant compartments are analyzed "
        "separately."
    )
    lines.append(
        "- Uncertain cells are retained in the annotated object but should "
        "not be used in primary mechanistic parameter estimation."
    )
    lines.append(
        "- Module scores summarize expression programs and should not be "
        "interpreted as direct OU, Lévy, birth, death, or branching rates."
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

    project_root = (
        args.project_root
        .expanduser()
        .resolve()
    )

    reference_path = (
        args.reference
        .expanduser()
        .resolve()
        if args.reference is not None
        else (
            project_root
            / REFERENCE_RELATIVE_PATH
        )
    )

    target_path = (
        args.target
        .expanduser()
        .resolve()
        if args.target is not None
        else (
            project_root
            / TARGET_RELATIVE_PATH
        )
    )

    processed_dir = (
        project_root / "processed"
    )

    output_dir = (
        project_root
        / OUTPUT_RELATIVE_DIR
    )

    figure_dir = (
        output_dir / "figures"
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
        output_dir
        / "molecular_module_scoring.log"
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
            "Reference H5AD does not exist."
        )
        return 1

    if not target_path.exists():
        logger.error(
            "Target H5AD does not exist."
        )
        return 1

    logger.info(
        "Reading GSE235063 reference."
    )

    reference = ad.read_h5ad(
        reference_path
    )

    logger.info(
        "Reading GSE235923 annotated target."
    )

    target = ad.read_h5ad(
        target_path
    )

    reference.X = ensure_sparse_csr(
        reference.X
    )

    target.X = ensure_sparse_csr(
        target.X
    )

    prepare_reference_metadata(
        reference
    )

    prepare_target_metadata(
        target
    )

    logger.info(
        "Scoring GSE235063 modules."
    )

    reference_inventory = (
        score_modules(
            adata=reference,
            dataset_name="GSE235063",
            logger=logger,
        )
    )

    logger.info(
        "Scoring GSE235923 modules."
    )

    target_inventory = (
        score_modules(
            adata=target,
            dataset_name="GSE235923",
            logger=logger,
        )
    )

    inventory = pd.concat(
        [
            reference_inventory,
            target_inventory,
        ],
        ignore_index=True,
    )

    inventory.to_csv(
        output_dir
        / "module_gene_inventory.csv",
        index=False,
    )

    logger.info(
        "Constructing cell-level score tables."
    )

    reference_scores = (
        build_cell_score_table(
            reference
        )
    )

    target_scores = (
        build_cell_score_table(
            target
        )
    )

    if not args.skip_cell_parquet:
        reference_scores.to_parquet(
            output_dir
            / (
                "cell_module_scores_"
                "GSE235063.parquet"
            ),
            index=False,
        )

        target_scores.to_parquet(
            output_dir
            / (
                "cell_module_scores_"
                "GSE235923.parquet"
            ),
            index=False,
        )

    (
        sample_summary,
        patient_stage_summary,
        compartment_summary,
    ) = build_all_summaries(
        reference_scores=reference_scores,
        target_scores=target_scores,
    )

    sample_summary.to_csv(
        output_dir
        / "sample_module_summary.csv",
        index=False,
    )

    patient_stage_summary.to_csv(
        output_dir
        / "patient_stage_module_summary.csv",
        index=False,
    )

    compartment_summary.to_csv(
        output_dir
        / "compartment_module_summary.csv",
        index=False,
    )

    tier_counts = (
        build_qc_tier_cell_counts(
            target_scores
        )
    )

    tier_counts.to_csv(
        output_dir
        / "qc_tier_cell_counts.csv",
        index=False,
    )

    sensitivity = (
        build_qc_tier_sensitivity(
            sample_summary
        )
    )

    sensitivity.to_csv(
        output_dir
        / "qc_tier_module_sensitivity.csv",
        index=False,
    )

    relapse_comparison = (
        build_relapse_module_comparison(
            patient_stage_summary
        )
    )

    relapse_comparison.to_csv(
        output_dir
        / "relapse_module_comparison.csv",
        index=False,
    )

    correlations = (
        build_module_correlations(
            target_scores
        )
    )

    correlations.to_csv(
        output_dir
        / "module_score_correlations.csv",
        index=False,
    )

    logger.info(
        "Generating figures."
    )

    plot_module_scores_by_stage(
        compartment_summary,
        figure_dir
        / "module_scores_by_stage.png",
    )

    plot_module_scores_by_compartment(
        compartment_summary,
        figure_dir
        / "module_scores_by_compartment.png",
    )

    plot_relapse_module_profiles(
        relapse_comparison,
        figure_dir
        / "relapse_module_profiles.png",
    )

    plot_patient_longitudinal_modules(
        patient_stage_summary,
        patient="Sample5",
        output_path=(
            figure_dir
            / "sample5_longitudinal_modules.png"
        ),
    )

    plot_patient_longitudinal_modules(
        patient_stage_summary,
        patient="Sample6",
        output_path=(
            figure_dir
            / "sample6_longitudinal_modules.png"
        ),
    )

    plot_qc_tier_sensitivity(
        sensitivity,
        figure_dir / "qc_tier_sensitivity.png",
    )

    plot_module_correlation_heatmap(
        correlations,
        figure_dir
        / "module_correlation_heatmap.png",
    )

    compression = (
        None
        if args.compression == "none"
        else args.compression
    )

    reference.uns[
        "molecular_module_scoring"
    ] = {
        "script": (
            "05_score_molecular_modules.py"
        ),
        "normalization": (
            "library_size_10000_log1p"
        ),
        "standardization": (
            "dataset_specific_median_IQR"
        ),
        "core_modules": list(
            MOLECULAR_MODULES.keys()
        ),
        "diagnostic_modules": list(
            DIAGNOSTIC_MODULES.keys()
        ),
    }

    target.uns[
        "molecular_module_scoring"
    ] = {
        "script": (
            "05_score_molecular_modules.py"
        ),
        "normalization": (
            "library_size_10000_log1p"
        ),
        "standardization": (
            "dataset_specific_median_IQR"
        ),
        "core_modules": list(
            MOLECULAR_MODULES.keys()
        ),
        "diagnostic_modules": list(
            DIAGNOSTIC_MODULES.keys()
        ),
        "primary_tier": (
            "qc_pass_04 and exclude "
            "Sample6 relapse"
        ),
        "sensitivity_a": (
            "qc_pass_04 including "
            "Sample6 relapse"
        ),
        "sensitivity_b": (
            "all Sample5 relapse; "
            "qc_pass elsewhere; "
            "exclude Sample6 relapse"
        ),
    }

    sanitize_for_h5ad(
        reference
    )

    sanitize_for_h5ad(
        target
    )

    reference_output = (
        processed_dir
        / (
            "GSE235063_"
            "molecular_modules.h5ad"
        )
    )

    target_output = (
        processed_dir
        / (
            "GSE235923_"
            "molecular_modules.h5ad"
        )
    )

    logger.info(
        "Writing reference molecular-module object: %s",
        reference_output,
    )

    reference.write_h5ad(
        reference_output,
        compression=compression,
    )

    logger.info(
        "Writing target molecular-module object: %s",
        target_output,
    )

    target.write_h5ad(
        target_output,
        compression=compression,
    )

    write_report(
        output_path=(
            output_dir
            / "molecular_module_report.md"
        ),
        reference=reference,
        target=target,
        inventory=inventory,
        tier_counts=tier_counts,
        relapse_comparison=(
            relapse_comparison
        ),
        compartment_summary=(
            compartment_summary
        ),
    )

    print(
        "\nMolecular-module scoring completed."
    )

    print(
        f"\nGSE235063 cells: "
        f"{reference.n_obs:,}"
    )

    print(
        f"GSE235923 cells: "
        f"{target.n_obs:,}"
    )

    print(
        "\nCore molecular modules:"
    )

    for module in MOLECULAR_MODULES:
        print(f"  - {module}")

    print(
        "\nGSE235923 tier counts:"
    )

    tier_total = (
        tier_counts.groupby(
            "analysis_tier",
            observed=True,
        )["n_cells"]
        .sum()
        .sort_index()
    )

    print(
        tier_total.to_string()
    )

    print(
        "\nRelapse malignant-cell comparisons:"
    )

    relapse_selected = (
        relapse_comparison.loc[
            relapse_comparison[
                "analysis_patient_id_05"
            ].isin(
                ["Sample5", "Sample6"]
            )
        ]
    )

    if relapse_selected.empty:
        print(
            "  No eligible relapse malignant-cell "
            "comparisons were generated."
        )
    else:
        print(
            relapse_selected[
                [
                    "analysis_patient_id_05",
                    "analysis_tier",
                    "module",
                    "diagnosis_score",
                    "end_of_induction_score",
                    "relapse_score",
                    "delta_relapse_minus_eoi",
                ]
            ].to_string(
                index=False
            )
        )

    print(
        "\nReport:",
        output_dir
        / "molecular_module_report.md",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
