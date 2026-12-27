"""
12_score_GSE116256_pathway_activities.py

Score molecular pathway activities in GSE116256 adult AML using the corrected
malignant-cell annotations from Script 11.

This script produces three complementary pathway-score datasets:

1. Malignant-only pathway activity
   - Primary adult AML tumor-intrinsic analysis
   - Includes minimum malignant-cell thresholds of 5, 10, 20, and 50 cells

2. Primitive malignant pathway activity
   - Sensitivity analysis focused on HSC-like, Prog-like, and GMP-like cells
   - Includes minimum primitive-cell thresholds of 5, 10, 20, and 50 cells

3. All-cell pathway activity
   - Ecological treatment-response analysis
   - Must not be interpreted as tumor-intrinsic evolution

For each patient-time-point-pathway combination, the script reports:
- mean pathway activity
- median pathway activity
- standard deviation
- standard error
- bootstrap mean
- bootstrap standard error
- bootstrap 95% interval
- cell count
- threshold eligibility flags
- diagnosis-standardized z score

Input
-----
outputs/11_malignant_cells/GSE116256_adult_AML_malignant_annotated.h5ad

Required gene-set input
-----------------------
A GMT file supplied with --gmt.

Use the same GMT file used for pediatric AML so that adult-versus-pediatric
constraint spectra are directly comparable.

Outputs
-------
outputs/12_pathway_scores/
├── GSE116256_pathway_gene_coverage.csv
├── GSE116256_malignant_cell_pathway_scores.csv.gz
├── GSE116256_malignant_sample_pathway_scores.csv
├── GSE116256_primitive_cell_pathway_scores.csv.gz
├── GSE116256_primitive_sample_pathway_scores.csv
├── GSE116256_all_cell_pathway_scores.csv.gz
├── GSE116256_all_cell_sample_pathway_scores.csv
├── GSE116256_pathway_scoring_sample_support.csv
├── GSE116256_pathway_scoring_compartment_summary.csv
└── GSE116256_pathway_scored.h5ad

Run
---
conda activate molecular_bayes

python 12_score_GSE116256_pathway_activities.py \
  --gmt /Molecular_Pathways_OU_Levy_Model/config/pathway_gene_sets.gmt

Optional faster test run
------------------------
python 12_score_GSE116256_pathway_activities.py \
  --gmt /path/to/pathway_gene_sets.gmt \
  --bootstrap-replicates 200
"""

from __future__ import annotations

from pathlib import Path
import argparse
import re
import sys
import warnings

import numpy as np
import pandas as pd
import scanpy as sc


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model/GSE116256"
)

INPUT_H5AD = (
    ROOT
    / "outputs"
    / "11_malignant_cells"
    / "GSE116256_adult_AML_malignant_annotated.h5ad"
)

OUT_DIR = ROOT / "outputs" / "12_pathway_scores"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------

DEFAULT_MIN_GENES_PER_PATHWAY = 5
DEFAULT_BOOTSTRAP_REPLICATES = 500
DEFAULT_RANDOM_SEED = 20260728

CELL_THRESHOLDS = (5, 10, 20, 50)

COMPARTMENTS = {
    "malignant": "is_malignant",
    "primitive": "is_primitive_malignant",
    "all_cells": None,
}


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def sanitize_pathway_name(name: str) -> str:
    """
    Convert a GMT pathway name to a safe column identifier.
    """
    cleaned = re.sub(
        r"[^A-Za-z0-9_]+",
        "_",
        str(name).strip(),
    )

    cleaned = re.sub(
        r"_+",
        "_",
        cleaned,
    ).strip("_")

    if not cleaned:
        cleaned = "UNNAMED_PATHWAY"

    return cleaned


def read_gmt(path: Path) -> dict[str, list[str]]:
    """
    Read a standard GMT file.

    Format:
    pathway_name <tab> description <tab> gene1 <tab> gene2 ...
    """
    gene_sets: dict[str, list[str]] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.rstrip("\n")

            if not line.strip():
                continue

            fields = line.split("\t")

            if len(fields) < 3:
                warnings.warn(
                    f"Skipping GMT line {line_number}: fewer than 3 fields."
                )
                continue

            pathway_name = sanitize_pathway_name(
                fields[0]
            )

            genes = [
                str(gene).strip().upper()
                for gene in fields[2:]
                if str(gene).strip()
            ]

            genes = list(
                dict.fromkeys(genes)
            )

            if not genes:
                continue

            if pathway_name in gene_sets:
                warnings.warn(
                    f"Duplicate pathway name after sanitization: "
                    f"{pathway_name}. Merging genes."
                )

                gene_sets[pathway_name] = list(
                    dict.fromkeys(
                        gene_sets[pathway_name]
                        + genes
                    )
                )
            else:
                gene_sets[pathway_name] = genes

    if not gene_sets:
        raise ValueError(
            f"No valid gene sets were read from: {path}"
        )

    return gene_sets


def bootstrap_summary(
    values: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """
    Bootstrap the sample mean.

    Uses direct resampling for small samples and vectorized batches for larger
    samples to avoid excessive memory use.
    """
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    n = values.size

    if n == 0:
        return {
            "bootstrap_mean": np.nan,
            "bootstrap_se": np.nan,
            "bootstrap_ci_lower": np.nan,
            "bootstrap_ci_upper": np.nan,
        }

    if n == 1:
        value = float(values[0])

        return {
            "bootstrap_mean": value,
            "bootstrap_se": 0.0,
            "bootstrap_ci_lower": value,
            "bootstrap_ci_upper": value,
        }

    bootstrap_means = np.empty(
        n_bootstrap,
        dtype=float,
    )

    batch_size = min(
        100,
        n_bootstrap,
    )

    start = 0

    while start < n_bootstrap:
        stop = min(
            start + batch_size,
            n_bootstrap,
        )

        indices = rng.integers(
            0,
            n,
            size=(stop - start, n),
        )

        bootstrap_means[start:stop] = (
            values[indices].mean(axis=1)
        )

        start = stop

    return {
        "bootstrap_mean": float(
            np.mean(bootstrap_means)
        ),
        "bootstrap_se": float(
            np.std(
                bootstrap_means,
                ddof=1,
            )
        ),
        "bootstrap_ci_lower": float(
            np.quantile(
                bootstrap_means,
                0.025,
            )
        ),
        "bootstrap_ci_upper": float(
            np.quantile(
                bootstrap_means,
                0.975,
            )
        ),
    }


def summarize_compartment(
    cell_score_table: pd.DataFrame,
    compartment: str,
    score_columns: list[str],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """
    Aggregate cell-level pathway scores to patient-time-point-pathway summaries.
    """
    id_columns = [
        "cell_id",
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "time_years",
        "stage",
    ]

    long_table = cell_score_table.melt(
        id_vars=id_columns,
        value_vars=score_columns,
        var_name="pathway_column",
        value_name="activity",
    )

    long_table["pathway"] = (
        long_table["pathway_column"]
        .str.replace(
            "PATHWAY__",
            "",
            regex=False,
        )
    )

    group_columns = [
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "time_years",
        "stage",
        "pathway",
    ]

    grouped = long_table.groupby(
        group_columns,
        observed=True,
        sort=False,
    )

    standard_summary = (
        grouped["activity"]
        .agg(
            mean_activity="mean",
            median_activity="median",
            activity_sd="std",
            n_cells="size",
            min_activity="min",
            max_activity="max",
        )
        .reset_index()
    )

    standard_summary["activity_se"] = (
        standard_summary["activity_sd"]
        / np.sqrt(
            standard_summary["n_cells"].clip(lower=1)
        )
    )

    bootstrap_rows: list[dict] = []

    rng = np.random.default_rng(seed)

    for keys, group in grouped:
        bootstrap_stats = bootstrap_summary(
            group["activity"].to_numpy(),
            n_bootstrap=n_bootstrap,
            rng=rng,
        )

        row = dict(
            zip(
                group_columns,
                keys,
            )
        )

        row.update(
            bootstrap_stats
        )

        bootstrap_rows.append(
            row
        )

    bootstrap_table = pd.DataFrame(
        bootstrap_rows
    )

    summary = standard_summary.merge(
        bootstrap_table,
        on=group_columns,
        how="left",
    )

    summary.insert(
        0,
        "compartment",
        compartment,
    )

    for threshold in CELL_THRESHOLDS:
        summary[
            f"eligible_n_cells_ge_{threshold}"
        ] = (
            summary["n_cells"]
            >= threshold
        )

    return summary


def add_diagnosis_standardization(
    table: pd.DataFrame,
) -> pd.DataFrame:
    """
    Standardize each pathway against diagnosis samples within the compartment.
    """
    diagnosis_reference = (
        table.loc[
            table["day"].eq(0)
        ]
        .groupby(
            [
                "compartment",
                "pathway",
            ],
            observed=True,
        )["mean_activity"]
        .agg(
            diagnosis_mean="mean",
            diagnosis_sd="std",
            diagnosis_n_samples="size",
        )
        .reset_index()
    )

    diagnosis_reference[
        "diagnosis_sd"
    ] = diagnosis_reference[
        "diagnosis_sd"
    ].replace(
        0,
        np.nan,
    )

    table = table.merge(
        diagnosis_reference,
        on=[
            "compartment",
            "pathway",
        ],
        how="left",
    )

    table["activity_z_diagnosis"] = (
        (
            table["mean_activity"]
            - table["diagnosis_mean"]
        )
        / table["diagnosis_sd"]
    )

    table["bootstrap_ci_width"] = (
        table["bootstrap_ci_upper"]
        - table["bootstrap_ci_lower"]
    )

    table["relative_bootstrap_uncertainty"] = np.where(
        np.abs(table["bootstrap_mean"]) > 1e-8,
        table["bootstrap_se"]
        / np.abs(table["bootstrap_mean"]),
        np.nan,
    )

    return table


# ---------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description=(
        "Score pathway activities in malignant, primitive malignant, "
        "and all-cell compartments for GSE116256."
    )
)

parser.add_argument(
    "--gmt",
    type=Path,
    required=True,
    help="Path to the pathway GMT file.",
)

parser.add_argument(
    "--input",
    type=Path,
    default=INPUT_H5AD,
    help="Input malignant-annotated h5ad file.",
)

parser.add_argument(
    "--min-genes-per-pathway",
    type=int,
    default=DEFAULT_MIN_GENES_PER_PATHWAY,
)

parser.add_argument(
    "--bootstrap-replicates",
    type=int,
    default=DEFAULT_BOOTSTRAP_REPLICATES,
)

parser.add_argument(
    "--random-seed",
    type=int,
    default=DEFAULT_RANDOM_SEED,
)

parser.add_argument(
    "--skip-cell-level-output",
    action="store_true",
    help="Do not write large cell-level pathway-score CSV files.",
)

args = parser.parse_args()


# ---------------------------------------------------------------------
# Validate inputs
# ---------------------------------------------------------------------

if not args.input.exists():
    sys.exit(
        f"ERROR: Input h5ad was not found:\n{args.input}\n"
        "Run Script 11 first."
    )

if not args.gmt.exists():
    sys.exit(
        f"ERROR: GMT file was not found:\n{args.gmt}"
    )

if args.bootstrap_replicates < 10:
    sys.exit(
        "ERROR: Use at least 10 bootstrap replicates."
    )


# ---------------------------------------------------------------------
# Load data and prepare normalized expression
# ---------------------------------------------------------------------

print("=" * 72)
print("GSE116256 PATHWAY ACTIVITY SCORING")
print("=" * 72)
print(f"Input h5ad:              {args.input}")
print(f"GMT file:                {args.gmt}")
print(f"Bootstrap replicates:    {args.bootstrap_replicates}")
print(f"Minimum pathway genes:   {args.min_genes_per_pathway}")

adata = sc.read_h5ad(
    args.input
)

required_obs_columns = {
    "patient_id",
    "sample_id",
    "day",
    "time_months",
    "time_years",
    "stage",
    "is_malignant",
    "is_primitive_malignant",
}

missing_obs_columns = required_obs_columns.difference(
    adata.obs.columns
)

if missing_obs_columns:
    sys.exit(
        "ERROR: Required annotations are missing from adata.obs:\n"
        + ", ".join(
            sorted(missing_obs_columns)
        )
    )

if "counts" not in adata.layers:
    warnings.warn(
        "adata.layers['counts'] was not found. "
        "Using adata.X as the expression source."
    )
else:
    adata.X = adata.layers["counts"].copy()

# Normalize and log-transform once for all compartments.
sc.pp.normalize_total(
    adata,
    target_sum=1e4,
)

sc.pp.log1p(
    adata,
)

# Use uppercase symbols for matching.
if "gene_symbol" in adata.var.columns:
    gene_symbols = (
        adata.var["gene_symbol"]
        .astype(str)
        .str.upper()
    )
else:
    gene_symbols = (
        adata.var_names
        .astype(str)
        .str.upper()
    )

adata.var["pathway_gene_symbol"] = (
    gene_symbols.to_numpy()
)

# Aggregate duplicate gene symbols by retaining the first occurrence.
duplicate_gene_symbols = (
    adata.var["pathway_gene_symbol"]
    .duplicated(keep="first")
)

if duplicate_gene_symbols.any():
    print(
        f"Removing {int(duplicate_gene_symbols.sum()):,} duplicate "
        "gene-symbol entries for pathway scoring."
    )

    adata = adata[
        :,
        ~duplicate_gene_symbols.to_numpy()
    ].copy()

adata.var_names = (
    adata.var["pathway_gene_symbol"]
    .astype(str)
)

adata.var_names_make_unique()

# Avoid AnnData/HDF5 conflict when the var index name matches a column name
# whose values differ after var_names_make_unique().
adata.var.index.name = "gene_id"

available_genes = set(
    adata.var_names
)


# ---------------------------------------------------------------------
# Read GMT and calculate pathway coverage
# ---------------------------------------------------------------------

gene_sets = read_gmt(
    args.gmt
)

coverage_rows: list[dict] = []
eligible_gene_sets: dict[str, list[str]] = {}

for pathway, genes in gene_sets.items():
    present = [
        gene
        for gene in genes
        if gene in available_genes
    ]

    coverage_rows.append(
        {
            "pathway": pathway,
            "n_genes_in_gmt": len(genes),
            "n_genes_present": len(present),
            "coverage_fraction": (
                len(present)
                / max(
                    len(genes),
                    1,
                )
            ),
            "passes_minimum_gene_count": (
                len(present)
                >= args.min_genes_per_pathway
            ),
            "genes_present": ";".join(
                present
            ),
            "genes_missing": ";".join(
                [
                    gene
                    for gene in genes
                    if gene not in available_genes
                ]
            ),
        }
    )

    if len(present) >= args.min_genes_per_pathway:
        eligible_gene_sets[pathway] = present

coverage = pd.DataFrame(
    coverage_rows
).sort_values(
    [
        "passes_minimum_gene_count",
        "n_genes_present",
    ],
    ascending=[
        False,
        False,
    ],
)

coverage_path = (
    OUT_DIR
    / "GSE116256_pathway_gene_coverage.csv"
)

coverage.to_csv(
    coverage_path,
    index=False,
)

if not eligible_gene_sets:
    sys.exit(
        "ERROR: No pathways passed the minimum gene-count requirement."
    )

print(
    f"Pathways in GMT:         {len(gene_sets)}"
)
print(
    f"Pathways retained:       {len(eligible_gene_sets)}"
)


# ---------------------------------------------------------------------
# Score pathways in the full AnnData object
# ---------------------------------------------------------------------

score_columns: list[str] = []

for index, (pathway, genes) in enumerate(
    eligible_gene_sets.items(),
    start=1,
):
    score_column = f"PATHWAY__{pathway}"

    print(
        f"[{index:03d}/{len(eligible_gene_sets):03d}] "
        f"Scoring {pathway} ({len(genes)} genes)"
    )

    sc.tl.score_genes(
        adata,
        gene_list=genes,
        score_name=score_column,
        ctrl_size=min(
            50,
            max(
                10,
                len(genes),
            ),
        ),
        n_bins=25,
        random_state=args.random_seed,
        use_raw=False,
    )

    score_columns.append(
        score_column
    )


# ---------------------------------------------------------------------
# Compartment-specific outputs
# ---------------------------------------------------------------------

base_obs_columns = [
    "patient_id",
    "sample_id",
    "day",
    "time_months",
    "time_years",
    "stage",
    "malignant_status",
    "malignant_state_class",
    "is_malignant",
    "is_primitive_malignant",
    "is_differentiated_malignant",
    "is_other_malignant",
]

all_sample_summaries: list[pd.DataFrame] = []
support_rows: list[dict] = []
compartment_summary_rows: list[dict] = []

for compartment_index, (
    compartment,
    flag_column,
) in enumerate(
    COMPARTMENTS.items(),
    start=1,
):
    if flag_column is None:
        mask = np.ones(
            adata.n_obs,
            dtype=bool,
        )
    else:
        mask = (
            adata.obs[flag_column]
            .astype(bool)
            .to_numpy()
        )

    compartment_adata = adata[
        mask
    ].copy()

    print()
    print("-" * 72)
    print(
        f"Compartment: {compartment} "
        f"({compartment_adata.n_obs:,} cells)"
    )

    if compartment_adata.n_obs == 0:
        warnings.warn(
            f"No cells found for compartment: {compartment}"
        )
        continue

    cell_scores = (
        compartment_adata.obs[
            base_obs_columns
            + score_columns
        ]
        .copy()
        .reset_index(
            names="cell_id"
        )
    )

    if not args.skip_cell_level_output:
        cell_output_path = (
            OUT_DIR
            / f"GSE116256_{compartment}_cell_pathway_scores.csv.gz"
        )

        cell_scores.to_csv(
            cell_output_path,
            index=False,
            compression="gzip",
        )

    sample_summary = summarize_compartment(
        cell_score_table=cell_scores[
            [
                "cell_id",
                "patient_id",
                "sample_id",
                "day",
                "time_months",
                "time_years",
                "stage",
            ]
            + score_columns
        ],
        compartment=compartment,
        score_columns=score_columns,
        n_bootstrap=args.bootstrap_replicates,
        seed=(
            args.random_seed
            + compartment_index
        ),
    )

    sample_summary = add_diagnosis_standardization(
        sample_summary
    )

    sample_output_path = (
        OUT_DIR
        / f"GSE116256_{compartment}_sample_pathway_scores.csv"
    )

    sample_summary.to_csv(
        sample_output_path,
        index=False,
    )

    all_sample_summaries.append(
        sample_summary
    )

    # One row per sample for cell support.
    sample_support = (
        cell_scores.groupby(
            [
                "patient_id",
                "sample_id",
                "day",
                "time_months",
                "stage",
            ],
            observed=True,
        )
        .size()
        .rename("n_cells")
        .reset_index()
    )

    sample_support.insert(
        0,
        "compartment",
        compartment,
    )

    for threshold in CELL_THRESHOLDS:
        sample_support[
            f"eligible_n_cells_ge_{threshold}"
        ] = (
            sample_support["n_cells"]
            >= threshold
        )

    support_rows.extend(
        sample_support.to_dict(
            "records"
        )
    )

    compartment_summary_rows.append(
        {
            "compartment": compartment,
            "n_cells": compartment_adata.n_obs,
            "n_samples_with_any_cells": (
                sample_support["sample_id"].nunique()
            ),
            "n_patients_with_any_cells": (
                sample_support["patient_id"].nunique()
            ),
            "n_pathways_scored": len(score_columns),
            **{
                f"n_samples_ge_{threshold}_cells": int(
                    (
                        sample_support["n_cells"]
                        >= threshold
                    ).sum()
                )
                for threshold in CELL_THRESHOLDS
            },
        }
    )


# ---------------------------------------------------------------------
# Combined summary outputs
# ---------------------------------------------------------------------

if not all_sample_summaries:
    sys.exit(
        "ERROR: No compartment-level pathway summaries were generated."
    )

combined_summary = pd.concat(
    all_sample_summaries,
    ignore_index=True,
)

combined_summary_path = (
    OUT_DIR
    / "GSE116256_all_compartments_sample_pathway_scores.csv"
)

combined_summary.to_csv(
    combined_summary_path,
    index=False,
)

support_table = pd.DataFrame(
    support_rows
).sort_values(
    [
        "compartment",
        "patient_id",
        "day",
    ]
)

support_path = (
    OUT_DIR
    / "GSE116256_pathway_scoring_sample_support.csv"
)

support_table.to_csv(
    support_path,
    index=False,
)

compartment_summary = pd.DataFrame(
    compartment_summary_rows
)

compartment_summary_path = (
    OUT_DIR
    / "GSE116256_pathway_scoring_compartment_summary.csv"
)

compartment_summary.to_csv(
    compartment_summary_path,
    index=False,
)


# ---------------------------------------------------------------------
# Save scored AnnData
# ---------------------------------------------------------------------

adata.uns["pathway_scoring"] = {
    "gmt_file": str(
        args.gmt.resolve()
    ),
    "n_pathways_in_gmt": len(gene_sets),
    "n_pathways_scored": len(
        eligible_gene_sets
    ),
    "minimum_genes_per_pathway": (
        args.min_genes_per_pathway
    ),
    "bootstrap_replicates": (
        args.bootstrap_replicates
    ),
    "random_seed": (
        args.random_seed
    ),
    "cell_thresholds": list(
        CELL_THRESHOLDS
    ),
    "compartments": list(
        COMPARTMENTS.keys()
    ),
}

scored_h5ad_path = (
    OUT_DIR
    / "GSE116256_pathway_scored.h5ad"
)

adata.write_h5ad(
    scored_h5ad_path,
    compression="gzip",
)


# ---------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------

print()
print("=" * 72)
print("GSE116256 PATHWAY SCORING COMPLETE")
print("=" * 72)
print(
    f"Pathways scored:              {len(score_columns)}"
)
print(
    f"Total cells scored:           {adata.n_obs:,}"
)
print()
print("Compartment summary:")
print(
    compartment_summary.to_string(
        index=False
    )
)
print()
print("Saved outputs:")
print(f"  {coverage_path}")
print(f"  {combined_summary_path}")
print(f"  {support_path}")
print(f"  {compartment_summary_path}")
print(f"  {scored_h5ad_path}")
print()
print(
    "Primary malignant-only modeling threshold: "
    "eligible_n_cells_ge_10"
)
print(
    "High-confidence sensitivity threshold: "
    "eligible_n_cells_ge_20"
)
print(
    "All-cell pathway scores are ecological treatment-response summaries "
    "and must not be interpreted as malignant-intrinsic evolution."
)
print("=" * 72)
