"""
24_score_GSE116256_59_pathways.py

Extract and validate the 59 previously calculated pathway scores for the
harmonized GSE116256 adult AML diagnosis-to-follow-up sample set.

The pathway scores were generated previously and stored in:

    outputs/12_pathway_scores/GSE116256_pathway_scored.h5ad

This script does not redefine or recalculate the pathways. It:

1. Reads the selected pairs from Script 23.
2. Identifies the ten selected diagnosis/follow-up samples.
3. Restricts the AnnData object to malignant cells.
4. Locates the existing pathway-score matrix.
5. Verifies that 59 pathways are available.
6. Calculates sample-level pathway states using the mean malignant-cell score.
7. Calculates within-sample measurement variance and standard error.
8. Writes long- and wide-format harmonized pathway tables.
9. Writes an audit table documenting sample and pathway coverage.

Important interpretation
------------------------
GSE116256 endpoints are treatment-associated follow-up samples and are not
documented relapse samples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(
    "Molecular_Pathways_OU_Levy_Model/GSE116256"
)

INPUT_H5AD = (
    BASE_DIR
    / "outputs"
    / "12_pathway_scores"
    / "GSE116256_pathway_scored.h5ad"
)

PAIR_FILE = (
    BASE_DIR
    / "outputs"
    / "23_harmonized_pairs"
    / "GSE116256_harmonized_diagnosis_followup_pairs_malignant_ge10.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "24_harmonized_pathway_scores"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_LONG = (
    OUTPUT_DIR
    / "GSE116256_harmonized_59_pathway_scores_long_malignant_ge10.csv"
)

OUTPUT_WIDE = (
    OUTPUT_DIR
    / "GSE116256_harmonized_59_pathway_scores_wide_malignant_ge10.csv"
)

OUTPUT_CELL_LEVEL = (
    OUTPUT_DIR
    / "GSE116256_harmonized_59_pathway_scores_cell_level_malignant_ge10.csv.gz"
)

OUTPUT_SAMPLE_AUDIT = (
    OUTPUT_DIR
    / "GSE116256_harmonized_59_pathway_sample_audit.csv"
)

OUTPUT_PATHWAY_AUDIT = (
    OUTPUT_DIR
    / "GSE116256_harmonized_59_pathway_audit.csv"
)

OUTPUT_SELECTED_H5AD = (
    OUTPUT_DIR
    / "GSE116256_harmonized_selected_malignant_pathway_scored.h5ad"
)

EXPECTED_N_PATHWAYS = 59
MIN_MALIGNANT_CELLS = 10
DAYS_PER_MONTH = 30.4375

WRITE_CELL_LEVEL_TABLE = True
WRITE_SELECTED_H5AD = True


# ---------------------------------------------------------------------
# Candidate metadata columns
# ---------------------------------------------------------------------

SAMPLE_COLUMN_CANDIDATES = (
    "sample_id",
    "sample",
    "sample_name",
    "orig.ident",
    "library_id",
)

PATIENT_COLUMN_CANDIDATES = (
    "patient_id",
    "patient",
    "subject_id",
    "donor_id",
)

DAY_COLUMN_CANDIDATES = (
    "day",
    "time_days",
    "days",
    "sampling_day",
    "timepoint_day",
)

STAGE_COLUMN_CANDIDATES = (
    "stage",
    "clinical_stage",
    "disease_stage",
    "sample_stage",
    "timepoint_type",
    "treatment_stage",
)

MALIGNANT_COLUMN_CANDIDATES = (
    "is_malignant",
    "malignant",
    "malignant_status",
    "cell_malignancy",
)

# Common locations used by pathway-scoring scripts.
PATHWAY_OBSM_CANDIDATES = (
    "pathway_scores",
    "pathway_activity",
    "pathway_activities",
    "molecular_module_scores",
    "module_scores",
)

PATHWAY_NAME_UNS_CANDIDATES = (
    "pathway_names",
    "pathways",
    "pathway_score_names",
    "molecular_module_names",
    "module_names",
)

# Common prefixes when scores were stored directly in adata.obs.
PATHWAY_OBS_PREFIXES = (
    "pathway_",
    "PATHWAY_",
    "module_",
    "MODULE_",
    "score_",
)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def find_column(
    columns: Iterable[str],
    candidates: Iterable[str],
    required: bool = True,
) -> str | None:
    """Find a metadata column using exact and case-insensitive matching."""

    columns = [str(column) for column in columns]
    exact = set(columns)
    lower_lookup = {column.lower(): column for column in columns}

    for candidate in candidates:
        if candidate in exact:
            return candidate

        if candidate.lower() in lower_lookup:
            return lower_lookup[candidate.lower()]

    if required:
        raise KeyError(
            "Required column not found.\n"
            f"Candidates: {list(candidates)}\n"
            f"Available columns: {columns}"
        )

    return None


def clean_string_series(series: pd.Series) -> pd.Series:
    """Convert values to clean nullable strings."""

    result = series.astype("string").str.strip()

    return result.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA,
            "<NA>": pd.NA,
        }
    )


def normalize_boolean(series: pd.Series) -> pd.Series:
    """Convert common Boolean encodings to a Boolean series."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        return values.fillna(0).ne(0)

    text = clean_string_series(series).str.lower()

    true_values = {
        "true",
        "t",
        "yes",
        "y",
        "1",
        "malignant",
        "leukemic",
        "leukaemic",
        "aml",
        "blast",
        "tumor",
        "tumour",
    }

    false_values = {
        "false",
        "f",
        "no",
        "n",
        "0",
        "normal",
        "nonmalignant",
        "non-malignant",
        "healthy",
    }

    unresolved = (
        text.notna()
        & ~text.isin(true_values)
        & ~text.isin(false_values)
    )

    if unresolved.any():
        unresolved_values = sorted(
            text.loc[unresolved].dropna().unique().tolist()
        )

        raise ValueError(
            "Unrecognized values in malignant-status column:\n"
            f"{unresolved_values}"
        )

    return text.isin(true_values)


def to_dense_array(matrix: object) -> np.ndarray:
    """Convert dense or sparse matrix-like objects to NumPy arrays."""

    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    array = np.asarray(matrix)

    if array.ndim != 2:
        raise ValueError(
            "The pathway-score matrix must be two-dimensional. "
            f"Observed shape: {array.shape}"
        )

    return array


def clean_pathway_names(names: Iterable[object]) -> list[str]:
    """Return unique, nonempty pathway names."""

    cleaned = [str(name).strip() for name in names]

    if any(name == "" for name in cleaned):
        raise ValueError("One or more pathway names are empty.")

    duplicates = (
        pd.Series(cleaned)
        .loc[pd.Series(cleaned).duplicated()]
        .unique()
        .tolist()
    )

    if duplicates:
        raise ValueError(
            "Duplicated pathway names were found:\n"
            f"{duplicates}"
        )

    return cleaned


# ---------------------------------------------------------------------
# Pathway-score discovery
# ---------------------------------------------------------------------

def pathway_names_from_uns(
    adata: ad.AnnData,
    expected_columns: int,
) -> tuple[list[str] | None, str | None]:
    """Try to retrieve pathway names from adata.uns."""

    for key in PATHWAY_NAME_UNS_CANDIDATES:
        if key not in adata.uns:
            continue

        value = adata.uns[key]

        if isinstance(value, pd.DataFrame):
            if value.shape[1] == 1:
                names = value.iloc[:, 0].tolist()
            else:
                names = value.index.tolist()
        elif isinstance(value, pd.Series):
            names = value.tolist()
        elif isinstance(value, dict):
            names = list(value.keys())
        else:
            names = list(np.asarray(value).ravel())

        names = clean_pathway_names(names)

        if len(names) == expected_columns:
            return names, key

    return None, None


def extract_pathway_matrix(
    adata: ad.AnnData,
) -> tuple[pd.DataFrame, str]:
    """
    Locate pathway scores in adata.obsm or adata.obs.

    Supported storage patterns
    --------------------------
    1. adata.obsm[key] as a pandas DataFrame.
    2. adata.obsm[key] as an array plus names in adata.uns.
    3. Exactly 59 numeric adata.obs columns with a recognized prefix.
    """

    # Prefer explicit obsm score matrices.
    for key in PATHWAY_OBSM_CANDIDATES:
        if key not in adata.obsm:
            continue

        matrix = adata.obsm[key]

        if isinstance(matrix, pd.DataFrame):
            pathway_df = matrix.copy()
            pathway_df.index = adata.obs_names
            pathway_df.columns = clean_pathway_names(pathway_df.columns)

            return pathway_df, f"obsm[{key!r}]"

        array = to_dense_array(matrix)

        names, uns_key = pathway_names_from_uns(
            adata,
            expected_columns=array.shape[1],
        )

        if names is None:
            if array.shape[1] == EXPECTED_N_PATHWAYS:
                raise KeyError(
                    f"Found {array.shape[1]} pathway-score columns in "
                    f"adata.obsm[{key!r}], but their names could not be "
                    "identified in adata.uns.\n\n"
                    "Available adata.uns keys:\n"
                    f"{list(adata.uns.keys())}"
                )

            continue

        pathway_df = pd.DataFrame(
            array,
            index=adata.obs_names,
            columns=names,
        )

        return pathway_df, f"obsm[{key!r}] + uns[{uns_key!r}]"

    # Fall back to score columns stored directly in obs.
    prefixed_columns: list[str] = []

    for column in adata.obs.columns:
        column_text = str(column)

        if any(
            column_text.startswith(prefix)
            for prefix in PATHWAY_OBS_PREFIXES
        ):
            if pd.api.types.is_numeric_dtype(adata.obs[column]):
                prefixed_columns.append(column_text)

    if len(prefixed_columns) == EXPECTED_N_PATHWAYS:
        pathway_df = adata.obs[prefixed_columns].copy()

        return pathway_df, "obs prefixed score columns"

    # A final diagnostic: inspect all numeric columns.
    numeric_columns = [
        str(column)
        for column in adata.obs.columns
        if pd.api.types.is_numeric_dtype(adata.obs[column])
    ]

    raise KeyError(
        "Could not locate the previously calculated pathway-score matrix.\n\n"
        f"Available adata.obsm keys:\n{list(adata.obsm.keys())}\n\n"
        f"Available adata.uns keys:\n{list(adata.uns.keys())}\n\n"
        f"Recognized prefixed numeric obs columns: "
        f"{len(prefixed_columns)}\n"
        f"All numeric obs columns:\n{numeric_columns}\n\n"
        "Update PATHWAY_OBSM_CANDIDATES, "
        "PATHWAY_NAME_UNS_CANDIDATES, or PATHWAY_OBS_PREFIXES to match "
        "the storage convention used by Script 12."
    )


# ---------------------------------------------------------------------
# Selected-sample metadata
# ---------------------------------------------------------------------

def build_selected_sample_metadata(
    pair_table: pd.DataFrame,
) -> pd.DataFrame:
    """Convert the pair table into one row per selected sample."""

    required_columns = {
        "patient_id",
        "diagnosis_sample_id",
        "endpoint_sample_id",
        "diagnosis_day",
        "endpoint_day",
        "dt_days",
        "dt_months",
        "diagnosis_n_malignant_cells",
        "endpoint_n_malignant_cells",
    }

    missing = required_columns.difference(pair_table.columns)

    if missing:
        raise KeyError(
            "The Script 23 pair table is missing required columns:\n"
            f"{sorted(missing)}"
        )

    diagnosis = pair_table[
        [
            "patient_id",
            "diagnosis_sample_id",
            "diagnosis_day",
            "diagnosis_n_malignant_cells",
            "dt_days",
            "dt_months",
        ]
    ].copy()

    diagnosis = diagnosis.rename(
        columns={
            "diagnosis_sample_id": "sample_id",
            "diagnosis_day": "time_days",
            "diagnosis_n_malignant_cells":
                "expected_n_malignant_cells",
        }
    )

    diagnosis["harmonized_stage"] = "diagnosis"
    diagnosis["transition_order"] = 0

    endpoint = pair_table[
        [
            "patient_id",
            "endpoint_sample_id",
            "endpoint_day",
            "endpoint_n_malignant_cells",
            "dt_days",
            "dt_months",
        ]
    ].copy()

    endpoint = endpoint.rename(
        columns={
            "endpoint_sample_id": "sample_id",
            "endpoint_day": "time_days",
            "endpoint_n_malignant_cells":
                "expected_n_malignant_cells",
        }
    )

    endpoint["harmonized_stage"] = "followup"
    endpoint["transition_order"] = 1

    metadata = pd.concat(
        [diagnosis, endpoint],
        ignore_index=True,
    )

    metadata["time_months"] = (
        metadata["time_days"] / DAYS_PER_MONTH
    )

    metadata = metadata.sort_values(
        ["patient_id", "transition_order"]
    ).reset_index(drop=True)

    duplicated = metadata["sample_id"].duplicated(keep=False)

    if duplicated.any():
        duplicate_samples = sorted(
            metadata.loc[duplicated, "sample_id"].unique()
        )

        raise ValueError(
            "Selected sample IDs are not unique:\n"
            f"{duplicate_samples}"
        )

    return metadata


# ---------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------

def aggregate_sample_pathway_scores(
    cell_metadata: pd.DataFrame,
    pathway_scores: pd.DataFrame,
    selected_metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate sample-level pathway means and measurement uncertainty."""

    pathway_names = pathway_scores.columns.tolist()

    combined = pd.concat(
        [
            cell_metadata[
                [
                    "patient_id",
                    "sample_id",
                    "time_days",
                    "source_stage",
                ]
            ],
            pathway_scores,
        ],
        axis=1,
    )

    selected_lookup = selected_metadata.set_index("sample_id")

    long_parts: list[pd.DataFrame] = []
    cell_parts: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []

    for sample_id, selected_row in selected_lookup.iterrows():
        sample_cells = combined.loc[
            combined["sample_id"].eq(sample_id)
        ].copy()

        observed_n = len(sample_cells)
        expected_n = int(
            selected_row["expected_n_malignant_cells"]
        )

        audit_rows.append(
            {
                "patient_id": selected_row["patient_id"],
                "sample_id": sample_id,
                "harmonized_stage":
                    selected_row["harmonized_stage"],
                "time_days": selected_row["time_days"],
                "expected_n_malignant_cells": expected_n,
                "observed_n_malignant_cells": observed_n,
                "count_matches_script23":
                    observed_n == expected_n,
                "n_pathways": len(pathway_names),
            }
        )

        if observed_n < MIN_MALIGNANT_CELLS:
            raise ValueError(
                f"Selected sample {sample_id} has only {observed_n} "
                "malignant cells in the pathway-scored AnnData object; "
                f"at least {MIN_MALIGNANT_CELLS} were expected."
            )

        pathway_values = sample_cells[pathway_names].apply(
            pd.to_numeric,
            errors="coerce",
        )

        means = pathway_values.mean(axis=0, skipna=True)
        variances = pathway_values.var(
            axis=0,
            ddof=1,
            skipna=True,
        )
        counts = pathway_values.notna().sum(axis=0)

        standard_errors = np.sqrt(
            variances / counts.replace(0, np.nan)
        )

        # Variance of the estimated sample mean. This is the natural
        # measurement-variance input for the transition likelihood.
        measurement_variances = (
            variances / counts.replace(0, np.nan)
        )

        summary = pd.DataFrame(
            {
                "pathway": pathway_names,
                "pathway_score": means.reindex(
                    pathway_names
                ).to_numpy(),
                "cell_level_variance": variances.reindex(
                    pathway_names
                ).to_numpy(),
                "measurement_variance":
                    measurement_variances.reindex(
                        pathway_names
                    ).to_numpy(),
                "standard_error": standard_errors.reindex(
                    pathway_names
                ).to_numpy(),
                "n_scored_cells": counts.reindex(
                    pathway_names
                ).to_numpy(),
            }
        )

        summary.insert(
            0,
            "sample_id",
            sample_id,
        )
        summary.insert(
            0,
            "patient_id",
            selected_row["patient_id"],
        )

        summary["harmonized_stage"] = (
            selected_row["harmonized_stage"]
        )
        summary["transition_order"] = (
            selected_row["transition_order"]
        )
        summary["time_days"] = selected_row["time_days"]
        summary["time_months"] = selected_row["time_months"]
        summary["dt_days"] = selected_row["dt_days"]
        summary["dt_months"] = selected_row["dt_months"]
        summary["n_malignant_cells"] = observed_n
        summary["malignant_threshold"] = (
            MIN_MALIGNANT_CELLS
        )
        summary["endpoint_interpretation"] = np.where(
            summary["harmonized_stage"].eq("followup"),
            "treatment_associated_followup",
            "diagnosis",
        )

        long_parts.append(summary)

        if WRITE_CELL_LEVEL_TABLE:
            cell_output = sample_cells.copy()
            cell_output.insert(
                0,
                "cell_id",
                cell_output.index.astype(str),
            )
            cell_output["harmonized_stage"] = (
                selected_row["harmonized_stage"]
            )
            cell_output["transition_order"] = (
                selected_row["transition_order"]
            )
            cell_parts.append(cell_output)

    long_table = pd.concat(
        long_parts,
        ignore_index=True,
    )

    audit_table = pd.DataFrame(audit_rows)

    if WRITE_CELL_LEVEL_TABLE:
        cell_table = pd.concat(
            cell_parts,
            ignore_index=True,
        )
    else:
        cell_table = pd.DataFrame()

    return long_table, audit_table, cell_table


def build_wide_table(long_table: pd.DataFrame) -> pd.DataFrame:
    """Create one row per patient/sample and one column per pathway."""

    index_columns = [
        "patient_id",
        "sample_id",
        "harmonized_stage",
        "transition_order",
        "time_days",
        "time_months",
        "dt_days",
        "dt_months",
        "n_malignant_cells",
    ]

    wide = (
        long_table.pivot(
            index=index_columns,
            columns="pathway",
            values="pathway_score",
        )
        .reset_index()
    )

    wide.columns.name = None

    return wide.sort_values(
        ["patient_id", "transition_order"]
    ).reset_index(drop=True)


def build_pathway_audit(
    long_table: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize pathway completeness across the selected sample set."""

    audit = (
        long_table.groupby(
            "pathway",
            observed=True,
        )
        .agg(
            n_samples=("sample_id", "nunique"),
            n_patients=("patient_id", "nunique"),
            n_nonmissing_scores=(
                "pathway_score",
                lambda x: int(x.notna().sum()),
            ),
            minimum_scored_cells=("n_scored_cells", "min"),
            maximum_scored_cells=("n_scored_cells", "max"),
            mean_score=("pathway_score", "mean"),
            sd_score=("pathway_score", "std"),
        )
        .reset_index()
    )

    audit["complete_across_selected_samples"] = (
        audit["n_nonmissing_scores"]
        == long_table["sample_id"].nunique()
    )

    return audit.sort_values("pathway").reset_index(drop=True)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("GSE116256 harmonized 59-pathway score extraction")
    print("=" * 78)

    if not INPUT_H5AD.exists():
        raise FileNotFoundError(
            f"Pathway-scored AnnData file not found:\n{INPUT_H5AD}"
        )

    if not PAIR_FILE.exists():
        raise FileNotFoundError(
            f"Script 23 pair table not found:\n{PAIR_FILE}"
        )

    print(f"Input AnnData: {INPUT_H5AD}")
    print(f"Selected-pair table: {PAIR_FILE}")

    adata = ad.read_h5ad(INPUT_H5AD)
    pair_table = pd.read_csv(PAIR_FILE)

    print(f"AnnData cells: {adata.n_obs:,}")
    print(f"AnnData genes: {adata.n_vars:,}")
    print(f"Selected transitions: {len(pair_table)}")

    sample_column = find_column(
        adata.obs.columns,
        SAMPLE_COLUMN_CANDIDATES,
    )
    patient_column = find_column(
        adata.obs.columns,
        PATIENT_COLUMN_CANDIDATES,
    )
    day_column = find_column(
        adata.obs.columns,
        DAY_COLUMN_CANDIDATES,
    )
    stage_column = find_column(
        adata.obs.columns,
        STAGE_COLUMN_CANDIDATES,
        required=False,
    )
    malignant_column = find_column(
        adata.obs.columns,
        MALIGNANT_COLUMN_CANDIDATES,
    )

    print("\nResolved metadata columns")
    print("-" * 78)
    print(f"sample: {sample_column}")
    print(f"patient: {patient_column}")
    print(f"day: {day_column}")
    print(f"stage: {stage_column or 'not available'}")
    print(f"malignant: {malignant_column}")

    obs = adata.obs.copy()
    obs["sample_id"] = clean_string_series(obs[sample_column])
    obs["patient_id"] = clean_string_series(obs[patient_column])
    obs["time_days"] = pd.to_numeric(
        obs[day_column],
        errors="coerce",
    )

    if stage_column is not None:
        obs["source_stage"] = clean_string_series(
            obs[stage_column]
        )
    else:
        obs["source_stage"] = pd.Series(
            pd.NA,
            index=obs.index,
            dtype="string",
        )

    obs["is_malignant"] = normalize_boolean(
        obs[malignant_column]
    )

    if obs[
        ["sample_id", "patient_id", "time_days"]
    ].isna().any().any():
        raise ValueError(
            "Missing sample, patient, or sampling-day metadata "
            "were found in the pathway-scored AnnData object."
        )

    pathway_df, pathway_source = extract_pathway_matrix(
        adata
    )

    print("\nPathway-score matrix")
    print("-" * 78)
    print(f"Source: {pathway_source}")
    print(f"Shape: {pathway_df.shape}")

    if pathway_df.shape[0] != adata.n_obs:
        raise ValueError(
            "The pathway-score matrix row count does not equal "
            "adata.n_obs."
        )

    if pathway_df.shape[1] != EXPECTED_N_PATHWAYS:
        raise ValueError(
            f"Expected exactly {EXPECTED_N_PATHWAYS} pathways, "
            f"but found {pathway_df.shape[1]}."
        )

    pathway_df = pathway_df.apply(
        pd.to_numeric,
        errors="coerce",
    )

    all_nan_pathways = pathway_df.columns[
        pathway_df.isna().all(axis=0)
    ].tolist()

    if all_nan_pathways:
        raise ValueError(
            "Pathways containing no finite scores:\n"
            f"{all_nan_pathways}"
        )

    selected_metadata = build_selected_sample_metadata(
        pair_table
    )

    selected_sample_ids = set(
        selected_metadata["sample_id"]
    )

    available_sample_ids = set(
        obs["sample_id"].dropna()
    )

    missing_samples = sorted(
        selected_sample_ids.difference(available_sample_ids)
    )

    if missing_samples:
        raise KeyError(
            "Selected samples are absent from the pathway-scored "
            "AnnData object:\n"
            f"{missing_samples}"
        )

    selected_malignant_mask = (
        obs["sample_id"].isin(selected_sample_ids)
        & obs["is_malignant"]
    )

    selected_adata = adata[
        selected_malignant_mask
    ].copy()

    selected_obs = obs.loc[
        selected_malignant_mask
    ].copy()

    selected_pathway_df = pathway_df.loc[
        selected_malignant_mask
    ].copy()

    print("\nSelected malignant-cell subset")
    print("-" * 78)
    print(f"Samples: {selected_obs['sample_id'].nunique()}")
    print(f"Patients: {selected_obs['patient_id'].nunique()}")
    print(f"Malignant cells: {len(selected_obs):,}")
    print(f"Pathways: {selected_pathway_df.shape[1]}")

    (
        long_table,
        sample_audit,
        cell_table,
    ) = aggregate_sample_pathway_scores(
        cell_metadata=selected_obs,
        pathway_scores=selected_pathway_df,
        selected_metadata=selected_metadata,
    )

    wide_table = build_wide_table(long_table)
    pathway_audit = build_pathway_audit(long_table)

    expected_rows = (
        len(pair_table)
        * 2
        * EXPECTED_N_PATHWAYS
    )

    if len(long_table) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} sample-pathway rows, "
            f"but generated {len(long_table)}."
        )

    if not sample_audit[
        "count_matches_script23"
    ].all():
        mismatches = sample_audit.loc[
            ~sample_audit["count_matches_script23"]
        ]

        raise ValueError(
            "Malignant-cell counts disagree between Scripts 23 and 24:\n"
            f"{mismatches.to_string(index=False)}"
        )

    if long_table["pathway_score"].isna().any():
        missing_score_rows = long_table.loc[
            long_table["pathway_score"].isna(),
            ["patient_id", "sample_id", "pathway"],
        ]

        raise ValueError(
            "Missing sample-level pathway scores were generated:\n"
            f"{missing_score_rows.to_string(index=False)}"
        )

    long_table = long_table.sort_values(
        [
            "pathway",
            "patient_id",
            "transition_order",
        ]
    ).reset_index(drop=True)

    long_table.to_csv(
        OUTPUT_LONG,
        index=False,
    )

    wide_table.to_csv(
        OUTPUT_WIDE,
        index=False,
    )

    sample_audit.to_csv(
        OUTPUT_SAMPLE_AUDIT,
        index=False,
    )

    pathway_audit.to_csv(
        OUTPUT_PATHWAY_AUDIT,
        index=False,
    )

    if WRITE_CELL_LEVEL_TABLE:
        cell_table.to_csv(
            OUTPUT_CELL_LEVEL,
            index=False,
            compression="gzip",
        )

    if WRITE_SELECTED_H5AD:
        selected_adata.obsm[
            "harmonized_pathway_scores"
        ] = selected_pathway_df.copy()

        selected_adata.uns[
            "harmonized_pathway_names"
        ] = selected_pathway_df.columns.tolist()

        selected_adata.uns[
            "harmonized_analysis"
        ] = {
            "dataset": "GSE116256",
            "transition": "diagnosis_to_treatment_followup",
            "documented_relapse": False,
            "malignant_threshold": MIN_MALIGNANT_CELLS,
            "n_patients": int(
                selected_metadata["patient_id"].nunique()
            ),
            "n_samples": int(
                selected_metadata["sample_id"].nunique()
            ),
            "n_pathways": EXPECTED_N_PATHWAYS,
            "pathway_score_source": pathway_source,
        }

        selected_adata.write_h5ad(
            OUTPUT_SELECTED_H5AD
        )

    print("\nOutput summary")
    print("-" * 78)
    print(
        f"Patients: "
        f"{long_table['patient_id'].nunique()}"
    )
    print(
        f"Samples: "
        f"{long_table['sample_id'].nunique()}"
    )
    print(
        f"Pathways: "
        f"{long_table['pathway'].nunique()}"
    )
    print(
        f"Sample-pathway rows: "
        f"{len(long_table)}"
    )

    print("\nSelected sample coverage")
    print("-" * 78)
    print(
        sample_audit[
            [
                "patient_id",
                "sample_id",
                "harmonized_stage",
                "time_days",
                "observed_n_malignant_cells",
                "count_matches_script23",
            ]
        ].to_string(index=False)
    )

    incomplete_pathways = pathway_audit.loc[
        ~pathway_audit[
            "complete_across_selected_samples"
        ],
        "pathway",
    ].tolist()

    print("\nPathway completeness")
    print("-" * 78)

    if incomplete_pathways:
        print(
            "Incomplete pathways:\n"
            + "\n".join(incomplete_pathways)
        )
    else:
        print(
            f"All {EXPECTED_N_PATHWAYS} pathways have scores "
            "for all selected samples."
        )

    print("\nOutputs")
    print("-" * 78)
    print(OUTPUT_LONG)
    print(OUTPUT_WIDE)
    print(OUTPUT_SAMPLE_AUDIT)
    print(OUTPUT_PATHWAY_AUDIT)

    if WRITE_CELL_LEVEL_TABLE:
        print(OUTPUT_CELL_LEVEL)

    if WRITE_SELECTED_H5AD:
        print(OUTPUT_SELECTED_H5AD)

    print("\nImportant interpretation")
    print("-" * 78)
    print(
        "The adult endpoints are treatment-associated follow-up "
        "samples, not documented relapse samples. The resulting "
        "pathway states support a harmonized sensitivity analysis "
        "rather than a direct diagnosis-to-relapse replication."
    )


if __name__ == "__main__":
    main()
