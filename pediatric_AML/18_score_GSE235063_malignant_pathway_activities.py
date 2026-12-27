"""
18_score_GSE235063_malignant_pathway_activities.py

Construct a malignant-cell AnnData object from GSE235063 pediatric AML
diagnosis and relapse samples, score the same 59 molecular pathways used in
adult AML, aggregate cell-level scores by sample, and standardize each pathway
against the pediatric diagnosis distribution.

Primary comparison workflow
---------------------------
raw counts
→ normalize_total(target_sum=1e4)
→ log1p
→ scanpy.tl.score_genes
→ sample-level mean activity
→ diagnosis-standardized activity z score

Inputs
------
GSE235063_RAW/
    longitudinal_cohort_manifest_processed.csv
    *_processed_barcodes.tsv.gz
    *_processed_genes.tsv.gz
    *_processed_matrix.mtx.gz
    *_processed_metadata.tsv.gz

Project config:
    config/pathway_gene_sets.gmt
    config/pathway_metadata.csv

Outputs
-------
outputs/18_GSE235063_pathway_scores/
    GSE235063_pathway_gene_coverage.csv
    GSE235063_malignant_cell_pathway_scores.csv.gz
    GSE235063_malignant_sample_pathway_scores.csv
    GSE235063_pathway_scoring_sample_support.csv
    GSE235063_pathway_scoring_compartment_summary.csv
    GSE235063_malignant_pathway_scored.h5ad
    GSE235063_pathway_scoring_manifest.csv
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.io import mmread


PROJECT_ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model"
)

DEFAULT_RAW_DIR = Path(
    "Ecotype_OU_Branching/GSE235063/GSE235063_RAW"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "GSE235063"
    / "outputs"
    / "18_GSE235063_pathway_scores"
)

DEFAULT_GMT = (
    PROJECT_ROOT
    / "config"
    / "pathway_gene_sets.gmt"
)

DEFAULT_PATHWAY_METADATA = (
    PROJECT_ROOT
    / "config"
    / "pathway_metadata.csv"
)

DEFAULT_BOOTSTRAP_REPLICATES = 500
DEFAULT_RANDOM_SEED = 20260728
DEFAULT_MIN_GENES_PER_PATHWAY = 5

CELL_THRESHOLDS = (5, 10, 20, 50, 100)
DAYS_PER_MONTH = 30.4375
DAYS_PER_YEAR = 365.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score molecular pathways in malignant pediatric AML "
            "cells from GSE235063."
        )
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--gmt",
        type=Path,
        default=DEFAULT_GMT,
    )

    parser.add_argument(
        "--pathway-metadata",
        type=Path,
        default=DEFAULT_PATHWAY_METADATA,
    )

    parser.add_argument(
        "--manifest",
        type=str,
        default="longitudinal_cohort_manifest_processed.csv",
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
        "--min-genes-per-pathway",
        type=int,
        default=DEFAULT_MIN_GENES_PER_PATHWAY,
    )

    parser.add_argument(
        "--skip-cell-level-output",
        action="store_true",
        help="Skip the large cell-level score CSV.",
    )

    return parser.parse_args()


def sanitize_pathway_name(name: str) -> str:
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

    return cleaned or "UNNAMED_PATHWAY"


def read_gmt(path: Path) -> dict[str, list[str]]:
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

            pathway = sanitize_pathway_name(fields[0])

            genes = [
                str(gene).strip().upper()
                for gene in fields[2:]
                if str(gene).strip()
            ]

            genes = list(dict.fromkeys(genes))

            if not genes:
                continue

            if pathway in gene_sets:
                gene_sets[pathway] = list(
                    dict.fromkeys(
                        gene_sets[pathway] + genes
                    )
                )
            else:
                gene_sets[pathway] = genes

    if not gene_sets:
        raise ValueError(
            f"No valid gene sets read from {path}"
        )

    return gene_sets


def read_single_column_tsv(path: Path) -> pd.Series:
    table = pd.read_csv(
        path,
        sep="\t",
        header=None,
        compression="gzip",
        dtype=str,
    )

    if table.shape[1] != 1:
        raise ValueError(
            f"Expected one column in {path}; found {table.shape[1]}"
        )

    return table.iloc[:, 0].astype(str)


def read_sparse_matrix(path: Path) -> sparse.csr_matrix:
    with gzip.open(path, "rb") as handle:
        matrix = mmread(handle)

    return sparse.csr_matrix(
        matrix,
        dtype=np.float32,
    )


def first_nonmissing(
    frame: pd.DataFrame,
    column: str,
) -> Any:
    if column not in frame.columns:
        return None

    values = frame[column].dropna()

    if values.empty:
        return None

    return values.iloc[0]


def numeric_first_nonmissing(
    frame: pd.DataFrame,
    column: str,
) -> float:
    value = first_nonmissing(frame, column)

    if value is None:
        return np.nan

    return float(
        pd.to_numeric(
            value,
            errors="coerce",
        )
    )


def bootstrap_summary(
    values: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, float]:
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


def add_diagnosis_standardization(
    table: pd.DataFrame,
) -> pd.DataFrame:
    diagnosis_reference = (
        table.loc[
            table["stage"].eq("diagnosis")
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

    diagnosis_reference["diagnosis_sd"] = (
        diagnosis_reference["diagnosis_sd"]
        .where(
            diagnosis_reference["diagnosis_sd"]
            .abs()
            .gt(1e-12),
            np.nan,
        )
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


def build_combined_malignant_anndata(
    manifest: pd.DataFrame,
    raw_dir: Path,
) -> tuple[ad.AnnData, pd.DataFrame]:
    sample_objects: list[ad.AnnData] = []
    processing_rows: list[dict[str, Any]] = []

    selected = manifest.loc[
        manifest["clinical_timepoint_coarse"]
        .isin(["DX", "REL"])
    ].copy()

    selected = selected.sort_values(
        [
            "patient_id",
            "clinical_timepoint_coarse",
        ]
    ).reset_index(drop=True)

    for index, row in selected.iterrows():
        sample_id = str(row["sample_id"])
        patient_id = str(row["patient_id"])
        timepoint = str(
            row["clinical_timepoint_coarse"]
        )

        print(
            f"[{index + 1:02d}/{len(selected):02d}] "
            f"Loading {sample_id}"
        )

        paths = {
            "genes": raw_dir / str(row["genes_file"]),
            "barcodes": raw_dir / str(row["barcodes_file"]),
            "matrix": raw_dir / str(row["matrix_file"]),
            "metadata": raw_dir / str(row["metadata_file"]),
        }

        missing = [
            str(path)
            for path in paths.values()
            if not path.exists()
        ]

        if missing:
            processing_rows.append(
                {
                    "sample_id": sample_id,
                    "status": "missing_input",
                    "message": "; ".join(missing),
                }
            )
            continue

        genes = (
            read_single_column_tsv(paths["genes"])
            .str.strip()
            .str.upper()
        )

        barcodes = read_single_column_tsv(
            paths["barcodes"]
        )

        matrix = read_sparse_matrix(
            paths["matrix"]
        )

        metadata = pd.read_csv(
            paths["metadata"],
            sep="\t",
            compression="gzip",
            low_memory=False,
        )

        if matrix.shape[0] != len(genes):
            raise ValueError(
                f"{sample_id}: matrix rows do not match genes"
            )

        if matrix.shape[1] != len(barcodes):
            raise ValueError(
                f"{sample_id}: matrix columns do not match barcodes"
            )

        if len(metadata) != len(barcodes):
            raise ValueError(
                f"{sample_id}: metadata rows do not match barcodes"
            )

        exact_match = (
            barcodes.reset_index(drop=True)
            == metadata["Cell_Barcode"]
            .astype(str)
            .reset_index(drop=True)
        )

        if not bool(exact_match.all()):
            raise ValueError(
                f"{sample_id}: barcode order mismatch"
            )

        malignant_mask = (
            metadata["Malignant"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("malignant")
            .to_numpy()
        )

        n_total = int(len(metadata))
        n_malignant = int(
            malignant_mask.sum()
        )

        if n_malignant == 0:
            print("  excluded: zero malignant cells")

            processing_rows.append(
                {
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "timepoint": timepoint,
                    "n_total_cells": n_total,
                    "n_malignant_cells": 0,
                    "status": "excluded_zero_malignant",
                    "message": "",
                }
            )
            continue

        malignant_matrix = (
            matrix[:, malignant_mask]
            .T
            .tocsr()
        )

        malignant_metadata = (
            metadata.loc[
                malignant_mask
            ]
            .copy()
            .reset_index(drop=True)
        )

        disease_free_days = (
            numeric_first_nonmissing(
                metadata,
                "Disease_free_days",
            )
        )

        if timepoint == "DX":
            day = 0.0
            stage = "diagnosis"
        else:
            day = disease_free_days
            stage = "relapse"

        obs = pd.DataFrame(
            index=[
                f"{sample_id}__{barcode}"
                for barcode in barcodes[
                    malignant_mask
                ]
            ]
        )

        obs.index.name = "cell_id"
        obs["patient_id"] = patient_id
        obs["sample_id"] = sample_id
        obs["day"] = day
        obs["time_months"] = (
            day / DAYS_PER_MONTH
            if np.isfinite(day)
            else np.nan
        )
        obs["time_years"] = (
            day / DAYS_PER_YEAR
            if np.isfinite(day)
            else np.nan
        )
        obs["stage"] = stage
        obs["compartment"] = "malignant"
        obs["is_malignant"] = True
        obs["n_total_cells_in_sample"] = n_total
        obs["n_malignant_cells_in_sample"] = n_malignant
        obs["malignant_fraction"] = (
            n_malignant / n_total
            if n_total > 0
            else np.nan
        )

        for column in [
            "Classified_Celltype",
            "Seurat_Cluster",
            "Patient_ID",
            "Biopsy_Origin",
            "Age_Months",
            "Disease_free_days",
            "Clinical_Blast_Percent",
            "Expected_Driving_Aberration",
            "Subgroup",
            "Treatment_Outcome",
        ]:
            if column in malignant_metadata.columns:
                obs[column] = (
                    malignant_metadata[column]
                    .to_numpy()
                )

        var = pd.DataFrame(
            {
                "gene_symbol": genes.to_numpy(),
            },
            index=pd.Index(
                genes.to_numpy(),
                name="gene_id",
            ),
        )

        sample_adata = ad.AnnData(
            X=malignant_matrix,
            obs=obs,
            var=var,
        )

        sample_adata.layers["counts"] = (
            malignant_matrix.copy()
        )

        duplicate_mask = (
            sample_adata.var["gene_symbol"]
            .duplicated(keep="first")
            .to_numpy()
        )

        if duplicate_mask.any():
            sample_adata = sample_adata[
                :,
                ~duplicate_mask
            ].copy()

        sample_adata.var_names = (
            sample_adata.var["gene_symbol"]
            .astype(str)
        )

        sample_adata.var_names_make_unique()

        sample_objects.append(
            sample_adata
        )

        processing_rows.append(
            {
                "sample_id": sample_id,
                "patient_id": patient_id,
                "timepoint": timepoint,
                "n_total_cells": n_total,
                "n_malignant_cells": n_malignant,
                "status": "retained",
                "message": "",
            }
        )

        print(
            f"  retained: {n_malignant:,} malignant cells, "
            f"{sample_adata.n_vars:,} genes"
        )

    if not sample_objects:
        raise RuntimeError(
            "No malignant-cell samples were retained."
        )

    print("\nCombining samples using outer gene join...")

    combined = ad.concat(
        sample_objects,
        axis=0,
        join="outer",
        merge="first",
        label=None,
        index_unique=None,
        fill_value=0,
    )

    combined.X = sparse.csr_matrix(
        combined.X,
        dtype=np.float32,
    )

    if "counts" in combined.layers:
        combined.layers["counts"] = sparse.csr_matrix(
            combined.layers["counts"],
            dtype=np.float32,
        )
    else:
        combined.layers["counts"] = (
            combined.X.copy()
        )

    combined.var_names = (
        combined.var_names
        .astype(str)
        .str.upper()
    )

    combined.var_names_make_unique()
    combined.var.index.name = "gene_id"
    combined.var["gene_symbol"] = (
        combined.var_names.to_numpy()
    )

    return (
        combined,
        pd.DataFrame(processing_rows),
    )


def main() -> None:
    args = parse_args()

    raw_dir = args.raw_dir.expanduser().resolve()
    output_dir = (
        args.output_dir
        .expanduser()
        .resolve()
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    gmt_path = args.gmt.expanduser().resolve()
    pathway_metadata_path = (
        args.pathway_metadata
        .expanduser()
        .resolve()
    )

    manifest_path = (
        raw_dir / args.manifest
    )

    for required_path in [
        manifest_path,
        gmt_path,
        pathway_metadata_path,
    ]:
        if not required_path.exists():
            sys.exit(
                f"ERROR: Required input not found:\n{required_path}"
            )

    if args.bootstrap_replicates < 10:
        sys.exit(
            "ERROR: Use at least 10 bootstrap replicates."
        )

    manifest = pd.read_csv(
        manifest_path
    )

    print("=" * 88)
    print("GSE235063 PEDIATRIC AML PATHWAY ACTIVITY SCORING")
    print("=" * 88)
    print(f"Raw directory:           {raw_dir}")
    print(f"Manifest:                {manifest_path}")
    print(f"GMT:                     {gmt_path}")
    print(f"Output directory:        {output_dir}")
    print(
        f"Bootstrap replicates:    "
        f"{args.bootstrap_replicates}"
    )

    adata, processing_log = (
        build_combined_malignant_anndata(
            manifest=manifest,
            raw_dir=raw_dir,
        )
    )

    print("\nCombined malignant-cell object:")
    print(f"  cells: {adata.n_obs:,}")
    print(f"  genes: {adata.n_vars:,}")
    print(
        f"  samples: "
        f"{adata.obs['sample_id'].nunique():,}"
    )

    # Reproduce adult normalization exactly.
    adata.X = adata.layers[
        "counts"
    ].copy()

    sc.pp.normalize_total(
        adata,
        target_sum=1e4,
    )

    sc.pp.log1p(
        adata,
    )

    # Frozen pathway inventory.
    gene_sets = read_gmt(
        gmt_path
    )

    available_genes = set(
        adata.var_names.astype(str)
    )

    coverage_rows: list[dict[str, Any]] = []
    eligible_gene_sets: dict[str, list[str]] = {}

    for pathway, genes in gene_sets.items():
        present = [
            gene
            for gene in genes
            if gene in available_genes
        ]

        missing = [
            gene
            for gene in genes
            if gene not in available_genes
        ]

        coverage_rows.append(
            {
                "pathway": pathway,
                "n_genes_in_gmt": len(genes),
                "n_genes_present": len(present),
                "coverage_fraction": (
                    len(present)
                    / max(len(genes), 1)
                ),
                "passes_minimum_gene_count": (
                    len(present)
                    >= args.min_genes_per_pathway
                ),
                "genes_present": ";".join(present),
                "genes_missing": ";".join(missing),
            }
        )

        if (
            len(present)
            >= args.min_genes_per_pathway
        ):
            eligible_gene_sets[
                pathway
            ] = present

    coverage = pd.DataFrame(
        coverage_rows
    )

    pathway_metadata = pd.read_csv(
        pathway_metadata_path
    )

    coverage = coverage.merge(
        pathway_metadata[
            [
                "pathway_order",
                "pathway",
                "category",
                "description",
                "color",
            ]
        ],
        on="pathway",
        how="left",
    )

    coverage = coverage.sort_values(
        "pathway_order"
    )

    coverage_path = (
        output_dir
        / "GSE235063_pathway_gene_coverage.csv"
    )

    coverage.to_csv(
        coverage_path,
        index=False,
    )

    if not eligible_gene_sets:
        raise RuntimeError(
            "No pathways passed minimum gene coverage."
        )

    print(
        f"\nPathways in GMT:      {len(gene_sets)}"
    )
    print(
        f"Pathways retained:    {len(eligible_gene_sets)}"
    )

    score_columns: list[str] = []

    for index, (
        pathway,
        genes,
    ) in enumerate(
        eligible_gene_sets.items(),
        start=1,
    ):
        score_column = (
            f"PATHWAY__{pathway}"
        )

        print(
            f"[{index:02d}/{len(eligible_gene_sets):02d}] "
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

    base_obs_columns = [
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "time_years",
        "stage",
        "n_total_cells_in_sample",
        "n_malignant_cells_in_sample",
        "malignant_fraction",
    ]

    cell_scores = (
        adata.obs[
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
            output_dir
            / "GSE235063_malignant_cell_pathway_scores.csv.gz"
        )

        cell_scores.to_csv(
            cell_output_path,
            index=False,
            compression="gzip",
        )

    long_table = cell_scores.melt(
        id_vars=[
            "cell_id",
            *base_obs_columns,
        ],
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

    sample_summary = (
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

    sample_summary.insert(
        0,
        "compartment",
        "malignant",
    )

    sample_summary["activity_se"] = (
        sample_summary["activity_sd"]
        / np.sqrt(
            sample_summary["n_cells"]
            .clip(lower=1)
        )
    )

    rng = np.random.default_rng(
        args.random_seed
    )

    bootstrap_rows: list[dict[str, Any]] = []

    for keys, group in grouped:
        stats = bootstrap_summary(
            group["activity"].to_numpy(),
            n_bootstrap=(
                args.bootstrap_replicates
            ),
            rng=rng,
        )

        row = dict(
            zip(
                group_columns,
                keys,
            )
        )

        row.update(stats)
        bootstrap_rows.append(row)

    bootstrap_table = pd.DataFrame(
        bootstrap_rows
    )

    sample_summary = (
        sample_summary.merge(
            bootstrap_table,
            on=group_columns,
            how="left",
        )
    )

    for threshold in CELL_THRESHOLDS:
        sample_summary[
            f"eligible_n_cells_ge_{threshold}"
        ] = (
            sample_summary["n_cells"]
            >= threshold
        )

    sample_summary = (
        add_diagnosis_standardization(
            sample_summary
        )
    )

    sample_summary = sample_summary.merge(
        pathway_metadata[
            [
                "pathway_order",
                "pathway",
                "category",
                "description",
                "color",
            ]
        ],
        on="pathway",
        how="left",
    )

    sample_summary = sample_summary.sort_values(
        [
            "pathway_order",
            "patient_id",
            "day",
            "sample_id",
        ]
    ).reset_index(drop=True)

    sample_output_path = (
        output_dir
        / "GSE235063_malignant_sample_pathway_scores.csv"
    )

    sample_summary.to_csv(
        sample_output_path,
        index=False,
    )

    sample_support = (
        adata.obs.groupby(
            [
                "patient_id",
                "sample_id",
                "day",
                "time_months",
                "time_years",
                "stage",
            ],
            observed=True,
        )
        .size()
        .rename("n_cells")
        .reset_index()
    )

    for threshold in CELL_THRESHOLDS:
        sample_support[
            f"eligible_n_cells_ge_{threshold}"
        ] = (
            sample_support["n_cells"]
            >= threshold
        )

    sample_support_path = (
        output_dir
        / "GSE235063_pathway_scoring_sample_support.csv"
    )

    sample_support.to_csv(
        sample_support_path,
        index=False,
    )

    compartment_summary = pd.DataFrame(
        [
            {
                "compartment": "malignant",
                "n_cells": int(adata.n_obs),
                "n_samples": int(
                    adata.obs[
                        "sample_id"
                    ].nunique()
                ),
                "n_patients": int(
                    adata.obs[
                        "patient_id"
                    ].nunique()
                ),
                "n_diagnosis_samples": int(
                    sample_support[
                        "stage"
                    ]
                    .eq("diagnosis")
                    .sum()
                ),
                "n_relapse_samples": int(
                    sample_support[
                        "stage"
                    ]
                    .eq("relapse")
                    .sum()
                ),
                "n_pathways": int(
                    len(eligible_gene_sets)
                ),
            }
        ]
    )

    compartment_summary_path = (
        output_dir
        / "GSE235063_pathway_scoring_compartment_summary.csv"
    )

    compartment_summary.to_csv(
        compartment_summary_path,
        index=False,
    )

    processing_log_path = (
        output_dir
        / "GSE235063_pathway_scoring_processing_log.csv"
    )

    processing_log.to_csv(
        processing_log_path,
        index=False,
    )

    adata.uns[
        "pathway_scoring"
    ] = {
        "dataset": "GSE235063",
        "compartment": "malignant",
        "normalization": (
            "normalize_total(target_sum=1e4) followed by log1p"
        ),
        "scoring_method": "scanpy.tl.score_genes",
        "gmt_file": str(gmt_path),
        "n_pathways_in_gmt": int(
            len(gene_sets)
        ),
        "n_pathways_retained": int(
            len(eligible_gene_sets)
        ),
        "bootstrap_replicates": int(
            args.bootstrap_replicates
        ),
        "random_seed": int(
            args.random_seed
        ),
    }

    h5ad_path = (
        output_dir
        / "GSE235063_malignant_pathway_scored.h5ad"
    )

    adata.write_h5ad(
        h5ad_path,
        compression="gzip",
    )

    manifest_rows = [
        {
            "key": "dataset",
            "value": "GSE235063",
        },
        {
            "key": "input_manifest",
            "value": str(manifest_path),
        },
        {
            "key": "gmt_file",
            "value": str(gmt_path),
        },
        {
            "key": "normalization",
            "value": (
                "normalize_total target_sum=1e4; log1p"
            ),
        },
        {
            "key": "scoring_method",
            "value": "scanpy.tl.score_genes",
        },
        {
            "key": "n_cells",
            "value": int(adata.n_obs),
        },
        {
            "key": "n_samples",
            "value": int(
                adata.obs["sample_id"].nunique()
            ),
        },
        {
            "key": "n_genes_union",
            "value": int(adata.n_vars),
        },
        {
            "key": "n_pathways_retained",
            "value": int(
                len(eligible_gene_sets)
            ),
        },
        {
            "key": "bootstrap_replicates",
            "value": int(
                args.bootstrap_replicates
            ),
        },
    ]

    manifest_output = (
        output_dir
        / "GSE235063_pathway_scoring_manifest.csv"
    )

    pd.DataFrame(
        manifest_rows
    ).to_csv(
        manifest_output,
        index=False,
    )

    print("\n" + "=" * 88)
    print("GSE235063 PATHWAY SCORING COMPLETE")
    print("=" * 88)
    print(f"Malignant cells:         {adata.n_obs:,}")
    print(
        f"Samples:                 "
        f"{adata.obs['sample_id'].nunique():,}"
    )
    print(
        f"Patients:                "
        f"{adata.obs['patient_id'].nunique():,}"
    )
    print(f"Genes in union:          {adata.n_vars:,}")
    print(
        f"Pathways retained:       "
        f"{len(eligible_gene_sets):,}"
    )

    print("\nSample support by stage:")
    print(
        sample_support.groupby(
            "stage"
        )["sample_id"]
        .nunique()
        .to_string()
    )

    print("\nEligible samples:")
    for threshold in CELL_THRESHOLDS:
        column = (
            f"eligible_n_cells_ge_{threshold}"
        )

        print(
            f"  malignant >= {threshold}: "
            f"{int(sample_support[column].sum())}"
        )

    print("\nOutputs:")
    for path in [
        coverage_path,
        sample_output_path,
        sample_support_path,
        compartment_summary_path,
        processing_log_path,
        h5ad_path,
        manifest_output,
    ]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
