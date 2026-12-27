"""
Build malignant-cell pseudobulk expression profiles for longitudinal
pediatric AML diagnosis-to-relapse samples from GSE235063.

Inputs
------
GSE235063_RAW/
    longitudinal_cohort_manifest_processed.csv
    *_processed_barcodes.tsv.gz
    *_processed_genes.tsv.gz
    *_processed_matrix.mtx.gz
    *_processed_metadata.tsv.gz

Outputs
-------
outputs/17_GSE235063_DX_REL_pseudobulk/
    gse235063_dx_rel_malignant_counts_samples_by_genes.tsv.gz
    gse235063_dx_rel_malignant_log2cpm_samples_by_genes.tsv.gz
    gse235063_dx_rel_sample_metadata.csv
    gse235063_dx_rel_gene_qc.csv
    gse235063_dx_rel_processing_log.csv
    gse235063_dx_rel_pseudobulk_manifest.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


DAYS_PER_MONTH = 30.4375


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build malignant-cell DX–REL pseudobulk profiles "
            "for GSE235063 pediatric AML."
        )
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(
            "Ecotype_OU_Branching/GSE235063/GSE235063_RAW"
        ),
        help="Directory containing GSE235063 processed 10x files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "Molecular_Pathways_OU_Levy_Model/GSE235063/"
            "outputs/17_GSE235063_DX_REL_pseudobulk"
        ),
        help="Output directory.",
    )

    parser.add_argument(
        "--manifest",
        type=str,
        default="longitudinal_cohort_manifest_processed.csv",
        help="Longitudinal manifest filename inside raw directory.",
    )

    parser.add_argument(
        "--min-total-counts",
        type=float,
        default=1.0,
        help=(
            "Minimum malignant pseudobulk library size required "
            "to retain a sample."
        ),
    )

    return parser.parse_args()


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
            f"Expected one column in {path}, found {table.shape[1]}"
        )

    return table.iloc[:, 0].astype(str)


def read_sparse_matrix(path: Path) -> sparse.csr_matrix:
    with gzip.open(path, "rb") as handle:
        matrix = mmread(handle)

    return sparse.csr_matrix(matrix, dtype=np.float64)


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

    return float(pd.to_numeric(value, errors="coerce"))


def validate_paths(
    raw_dir: Path,
    row: pd.Series,
) -> dict[str, Path]:
    paths = {
        "barcodes": raw_dir / str(row["barcodes_file"]),
        "genes": raw_dir / str(row["genes_file"]),
        "matrix": raw_dir / str(row["matrix_file"]),
        "metadata": raw_dir / str(row["metadata_file"]),
    }

    missing = [
        str(path)
        for path in paths.values()
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n"
            + "\n".join(missing)
        )

    return paths


def collapse_duplicate_genes(
    counts: np.ndarray,
    genes: pd.Series,
) -> tuple[np.ndarray, pd.Index, pd.DataFrame]:
    gene_frame = pd.DataFrame(
        {
            "gene": genes.astype(str).str.strip(),
            "count": counts,
        }
    )

    gene_frame = gene_frame[
        gene_frame["gene"].notna()
        & gene_frame["gene"].ne("")
    ].copy()

    duplicate_counts = (
        gene_frame.groupby("gene", sort=False)
        .size()
        .rename("n_input_rows")
        .reset_index()
    )

    collapsed = (
        gene_frame.groupby("gene", sort=False)["count"]
        .sum()
    )

    qc = duplicate_counts.copy()
    qc["duplicated_symbol"] = (
        qc["n_input_rows"] > 1
    )

    return (
        collapsed.to_numpy(dtype=np.float64),
        collapsed.index,
        qc,
    )


def main() -> None:
    args = parse_args()

    raw_dir = args.raw_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = raw_dir / args.manifest

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    manifest = pd.read_csv(manifest_path)

    required_columns = {
        "gsm",
        "sample_id",
        "patient_id",
        "clinical_timepoint_raw",
        "clinical_timepoint_coarse",
        "barcodes_file",
        "genes_file",
        "matrix_file",
        "metadata_file",
    }

    missing_columns = required_columns.difference(
        manifest.columns
    )

    if missing_columns:
        raise ValueError(
            "Manifest is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    manifest = manifest[
        manifest["clinical_timepoint_coarse"]
        .isin(["DX", "REL"])
    ].copy()

    manifest = manifest.sort_values(
        ["patient_id", "clinical_timepoint_coarse"]
    ).reset_index(drop=True)

    pseudobulk_series: list[pd.Series] = []
    metadata_rows: list[dict[str, Any]] = []
    processing_rows: list[dict[str, Any]] = []
    gene_qc_frames: list[pd.DataFrame] = []

    print("=" * 100)
    print("GSE235063 DX–REL malignant pseudobulk construction")
    print("=" * 100)
    print(f"Raw directory: {raw_dir}")
    print(f"Output directory: {output_dir}")
    print(f"DX/REL samples in manifest: {len(manifest)}")

    for index, row in manifest.iterrows():
        sample_id = str(row["sample_id"])
        patient_id = str(row["patient_id"])
        timepoint = str(row["clinical_timepoint_coarse"])

        print(
            f"\n[{index + 1}/{len(manifest)}] "
            f"{sample_id}"
        )

        try:
            paths = validate_paths(raw_dir, row)

            genes = read_single_column_tsv(
                paths["genes"]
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
                    f"{sample_id}: matrix rows "
                    f"{matrix.shape[0]} != genes {len(genes)}"
                )

            if matrix.shape[1] != len(barcodes):
                raise ValueError(
                    f"{sample_id}: matrix columns "
                    f"{matrix.shape[1]} != barcodes "
                    f"{len(barcodes)}"
                )

            if len(metadata) != len(barcodes):
                raise ValueError(
                    f"{sample_id}: metadata rows "
                    f"{len(metadata)} != barcodes "
                    f"{len(barcodes)}"
                )

            if "Cell_Barcode" not in metadata.columns:
                raise ValueError(
                    f"{sample_id}: metadata missing "
                    "Cell_Barcode"
                )

            barcode_match = (
                barcodes.reset_index(drop=True)
                == metadata["Cell_Barcode"]
                .astype(str)
                .reset_index(drop=True)
            )

            if not bool(barcode_match.all()):
                mismatch_count = int(
                    (~barcode_match).sum()
                )
                raise ValueError(
                    f"{sample_id}: barcode order mismatch "
                    f"for {mismatch_count} cells"
                )

            if "Malignant" not in metadata.columns:
                raise ValueError(
                    f"{sample_id}: metadata missing "
                    "Malignant column"
                )

            malignant_mask = (
                metadata["Malignant"]
                .astype(str)
                .str.strip()
                .str.lower()
                .eq("malignant")
                .to_numpy()
            )

            n_total_cells = int(len(metadata))
            n_malignant_cells = int(
                malignant_mask.sum()
            )

            malignant_fraction = (
                n_malignant_cells / n_total_cells
                if n_total_cells > 0
                else np.nan
            )

            if n_malignant_cells == 0:
                processing_rows.append(
                    {
                        "sample_id": sample_id,
                        "patient_id": patient_id,
                        "timepoint": timepoint,
                        "status": "excluded_zero_malignant",
                        "n_total_cells": n_total_cells,
                        "n_malignant_cells": 0,
                        "message": (
                            "No cells labeled Malignant"
                        ),
                    }
                )

                print(
                    "  excluded: zero malignant cells"
                )
                continue

            malignant_matrix = matrix[
                :,
                malignant_mask
            ]

            pseudobulk_counts = np.asarray(
                malignant_matrix.sum(axis=1)
            ).ravel()

            (
                collapsed_counts,
                collapsed_genes,
                gene_qc,
            ) = collapse_duplicate_genes(
                pseudobulk_counts,
                genes,
            )

            library_size = float(
                collapsed_counts.sum()
            )

            if library_size < args.min_total_counts:
                processing_rows.append(
                    {
                        "sample_id": sample_id,
                        "patient_id": patient_id,
                        "timepoint": timepoint,
                        "status": (
                            "excluded_low_library_size"
                        ),
                        "n_total_cells": n_total_cells,
                        "n_malignant_cells": (
                            n_malignant_cells
                        ),
                        "library_size": library_size,
                        "message": (
                            "Malignant pseudobulk library "
                            "size below threshold"
                        ),
                    }
                )

                print(
                    "  excluded: low pseudobulk "
                    f"library size {library_size:.0f}"
                )
                continue

            sample_series = pd.Series(
                collapsed_counts,
                index=collapsed_genes,
                name=sample_id,
                dtype=np.float64,
            )

            pseudobulk_series.append(sample_series)

            disease_free_days = (
                numeric_first_nonmissing(
                    metadata,
                    "Disease_free_days",
                )
            )

            delta_time_months = (
                disease_free_days / DAYS_PER_MONTH
                if (
                    timepoint == "REL"
                    and np.isfinite(
                        disease_free_days
                    )
                    and disease_free_days > 0
                )
                else 0.0
            )

            metadata_rows.append(
                {
                    "gsm": str(row["gsm"]),
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "timepoint": timepoint,
                    "clinical_timepoint_raw": str(
                        row[
                            "clinical_timepoint_raw"
                        ]
                    ),
                    "disease_free_days": (
                        disease_free_days
                    ),
                    "delta_time_months": (
                        delta_time_months
                    ),
                    "n_total_cells": n_total_cells,
                    "n_malignant_cells": (
                        n_malignant_cells
                    ),
                    "malignant_fraction": (
                        malignant_fraction
                    ),
                    "library_size_counts": (
                        library_size
                    ),
                    "age_months": (
                        numeric_first_nonmissing(
                            metadata,
                            "Age_Months",
                        )
                    ),
                    "clinical_patient_id": (
                        first_nonmissing(
                            metadata,
                            "Patient_ID",
                        )
                    ),
                    "subgroup": (
                        first_nonmissing(
                            metadata,
                            "Subgroup",
                        )
                    ),
                    "expected_driving_aberration": (
                        first_nonmissing(
                            metadata,
                            (
                                "Expected_Driving_"
                                "Aberration"
                            ),
                        )
                    ),
                    "treatment_outcome": (
                        first_nonmissing(
                            metadata,
                            "Treatment_Outcome",
                        )
                    ),
                    "biopsy_origin": (
                        first_nonmissing(
                            metadata,
                            "Biopsy_Origin",
                        )
                    ),
                    "clinical_blast_percent": (
                        numeric_first_nonmissing(
                            metadata,
                            (
                                "Clinical_Blast_"
                                "Percent"
                            ),
                        )
                    ),
                    "eligible_ge10": (
                        n_malignant_cells >= 10
                    ),
                    "eligible_ge20": (
                        n_malignant_cells >= 20
                    ),
                    "eligible_ge50": (
                        n_malignant_cells >= 50
                    ),
                    "eligible_ge100": (
                        n_malignant_cells >= 100
                    ),
                }
            )

            gene_qc = gene_qc.copy()
            gene_qc["sample_id"] = sample_id
            gene_qc_frames.append(gene_qc)

            processing_rows.append(
                {
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "timepoint": timepoint,
                    "status": "retained",
                    "n_total_cells": n_total_cells,
                    "n_malignant_cells": (
                        n_malignant_cells
                    ),
                    "malignant_fraction": (
                        malignant_fraction
                    ),
                    "library_size": library_size,
                    "n_input_gene_rows": len(genes),
                    "n_unique_genes": (
                        len(collapsed_genes)
                    ),
                    "n_duplicate_gene_rows": int(
                        len(genes)
                        - len(collapsed_genes)
                    ),
                    "message": "success",
                }
            )

            print(
                f"  retained: "
                f"{n_malignant_cells:,} malignant cells, "
                f"{library_size:,.0f} total counts, "
                f"{len(collapsed_genes):,} unique genes"
            )

        except Exception as exc:
            processing_rows.append(
                {
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "timepoint": timepoint,
                    "status": "error",
                    "message": str(exc),
                }
            )

            print(f"  ERROR: {exc}")

    if not pseudobulk_series:
        raise RuntimeError(
            "No samples were successfully processed."
        )

    counts = pd.concat(
        pseudobulk_series,
        axis=1,
        join="outer",
    ).fillna(0.0)

    counts = counts.T
    counts.index.name = "sample_id"

    counts = counts.loc[
        :,
        counts.sum(axis=0) > 0
    ]

    library_sizes = counts.sum(axis=1)

    cpm = counts.div(
        library_sizes,
        axis=0,
    ) * 1_000_000.0

    log2cpm = np.log2(cpm + 1.0)

    sample_metadata = pd.DataFrame(
        metadata_rows
    )

    sample_metadata = sample_metadata.sort_values(
        ["patient_id", "timepoint"]
    ).reset_index(drop=True)

    processing_log = pd.DataFrame(
        processing_rows
    )

    counts_path = (
        output_dir
        / (
            "gse235063_dx_rel_malignant_counts_"
            "samples_by_genes.tsv.gz"
        )
    )

    log2cpm_path = (
        output_dir
        / (
            "gse235063_dx_rel_malignant_log2cpm_"
            "samples_by_genes.tsv.gz"
        )
    )

    metadata_path = (
        output_dir
        / "gse235063_dx_rel_sample_metadata.csv"
    )

    processing_log_path = (
        output_dir
        / "gse235063_dx_rel_processing_log.csv"
    )

    gene_qc_path = (
        output_dir
        / "gse235063_dx_rel_gene_qc.csv"
    )

    manifest_json_path = (
        output_dir
        / "gse235063_dx_rel_pseudobulk_manifest.json"
    )

    counts.to_csv(
        counts_path,
        sep="\t",
        compression="gzip",
    )

    log2cpm.to_csv(
        log2cpm_path,
        sep="\t",
        compression="gzip",
    )

    sample_metadata.to_csv(
        metadata_path,
        index=False,
    )

    processing_log.to_csv(
        processing_log_path,
        index=False,
    )

    if gene_qc_frames:
        gene_qc_all = pd.concat(
            gene_qc_frames,
            ignore_index=True,
        )

        gene_qc_summary = (
            gene_qc_all.groupby("gene")
            .agg(
                max_input_rows=(
                    "n_input_rows",
                    "max",
                ),
                duplicated_in_any_sample=(
                    "duplicated_symbol",
                    "max",
                ),
                n_samples_observed=(
                    "sample_id",
                    "nunique",
                ),
            )
            .reset_index()
        )

        gene_qc_summary.to_csv(
            gene_qc_path,
            index=False,
        )

    pair_summary_rows = []

    for threshold in [10, 20, 50, 100]:
        eligible_column = f"eligible_ge{threshold}"

        eligible = sample_metadata[
            sample_metadata[eligible_column]
        ].copy()

        pair_counts = (
            eligible.groupby("patient_id")[
                "timepoint"
            ]
            .nunique()
        )

        n_pairs = int(
            (pair_counts >= 2).sum()
        )

        pair_summary_rows.append(
            {
                "threshold": threshold,
                "eligible_dx_rel_pairs": n_pairs,
            }
        )

    manifest_json = {
        "script": (
            "17_build_GSE235063_DX_REL_"
            "malignant_pseudobulk.py"
        ),
        "raw_directory": str(raw_dir),
        "manifest_input": str(manifest_path),
        "output_directory": str(output_dir),
        "normalization": (
            "log2(CPM + 1), calculated from summed "
            "malignant-cell raw counts"
        ),
        "malignant_definition": (
            "metadata column Malignant equals "
            "'Malignant', case-insensitive"
        ),
        "n_manifest_dx_rel_samples": int(
            len(manifest)
        ),
        "n_retained_samples": int(
            counts.shape[0]
        ),
        "n_output_genes": int(
            counts.shape[1]
        ),
        "pair_summary": pair_summary_rows,
        "days_per_month": DAYS_PER_MONTH,
        "outputs": {
            "counts": str(counts_path),
            "log2cpm": str(log2cpm_path),
            "sample_metadata": str(metadata_path),
            "gene_qc": str(gene_qc_path),
            "processing_log": str(
                processing_log_path
            ),
        },
    }

    with open(
        manifest_json_path,
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            manifest_json,
            handle,
            indent=2,
        )

    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)
    print(
        f"Retained samples: {counts.shape[0]}"
    )
    print(
        f"Output genes: {counts.shape[1]}"
    )

    print("\nTimepoint counts:")
    print(
        sample_metadata["timepoint"]
        .value_counts()
        .to_string()
    )

    print("\nEligible paired patients:")
    for row in pair_summary_rows:
        print(
            f"  malignant >= "
            f"{row['threshold']}: "
            f"{row['eligible_dx_rel_pairs']}"
        )

    print("\nOutputs:")
    for path in [
        counts_path,
        log2cpm_path,
        metadata_path,
        gene_qc_path,
        processing_log_path,
        manifest_json_path,
    ]:
        print(f"  {path}")

    print("\nCompleted successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"\nFATAL ERROR: {exc}",
            file=sys.stderr,
        )
        raise
