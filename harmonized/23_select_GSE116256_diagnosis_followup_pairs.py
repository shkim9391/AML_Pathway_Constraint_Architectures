"""
23_select_GSE116256_diagnosis_followup_pairs.py

Select one harmonized diagnosis-to-follow-up transition per patient from
GSE116256 adult AML.

Selection rules
---------------
1. Include adult AML patients only.
2. Select one diagnosis sample at day 0.
3. Select one post-diagnosis follow-up sample.
4. Require at least MIN_MALIGNANT_CELLS malignant cells at both endpoints.
5. When multiple eligible follow-up samples exist, select the latest one.
6. Preserve the actual endpoint label. Do not call an endpoint "relapse"
   unless relapse is explicitly documented in the source metadata.

Primary output
--------------
GSE116256_harmonized_diagnosis_followup_pairs_malignant_ge10.csv

Audit outputs
-------------
GSE116256_sample_malignant_counts.csv
GSE116256_pair_selection_audit.csv
GSE116256_excluded_patients.csv
"""

from __future__ import annotations

import re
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

H5AD_PATH = (
    BASE_DIR
    / "outputs"
    / "11_malignant_cells"
    / "GSE116256_adult_AML_malignant_annotated.h5ad"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "23_harmonized_pairs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_MALIGNANT_CELLS = 10

OUTPUT_PAIR_FILE = (
    OUTPUT_DIR
    / "GSE116256_harmonized_diagnosis_followup_pairs_malignant_ge10.csv"
)

OUTPUT_SAMPLE_COUNTS = (
    OUTPUT_DIR / "GSE116256_sample_malignant_counts.csv"
)

OUTPUT_AUDIT = (
    OUTPUT_DIR / "GSE116256_pair_selection_audit.csv"
)

OUTPUT_EXCLUDED = (
    OUTPUT_DIR / "GSE116256_excluded_patients.csv"
)


# Candidate column names. The first matching column is used.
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

TIME_DAY_COLUMN_CANDIDATES = (
    "time_days",
    "day",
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
    "cell_type_malignancy",
)

CELL_TYPE_COLUMN_CANDIDATES = (
    "cell_type",
    "celltype",
    "predicted_cell_type",
    "cell_type_annotation",
    "annotation",
    "cell_annotation",
)


# Values interpreted as malignant when a Boolean malignant column is absent.
MALIGNANT_LABEL_PATTERNS = (
    r"\bmalignant\b",
    r"\bleukemic\b",
    r"\bleukaemic\b",
    r"\baml[-_ ]?like\b",
    r"\baml\b",
    r"\bblast\b",
    r"\btumou?r\b",
)


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def find_column(
    columns: Iterable[str],
    candidates: Iterable[str],
    required: bool = True,
) -> str | None:
    """Return the first candidate column present in columns."""

    available = {str(column): str(column) for column in columns}
    lower_lookup = {
        str(column).lower(): str(column)
        for column in columns
    }

    for candidate in candidates:
        if candidate in available:
            return available[candidate]

        candidate_lower = candidate.lower()
        if candidate_lower in lower_lookup:
            return lower_lookup[candidate_lower]

    if required:
        raise KeyError(
            "Could not identify a required column.\n"
            f"Candidates: {list(candidates)}\n"
            f"Available columns: {list(columns)}"
        )

    return None


def clean_string_series(series: pd.Series) -> pd.Series:
    """Convert a series to stripped strings while preserving missingness."""

    result = series.astype("string").str.strip()

    result = result.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA,
            "<NA>": pd.NA,
        }
    )

    return result


def parse_day_from_sample_id(sample_id: object) -> float:
    """
    Extract day from identifiers such as:
        AML328-D0
        AML328_D29
        AML707B-D113
        D171

    Returns NaN when no day can be identified.
    """

    if pd.isna(sample_id):
        return np.nan

    text = str(sample_id).strip()

    match = re.search(
        r"(?:^|[-_])D(?:AY)?[-_ ]?(\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        return float(match.group(1))

    return np.nan


def parse_patient_from_sample_id(sample_id: object) -> str | pd.NA:
    """
    Derive patient ID from sample IDs such as AML328-D29.

    This is used only when no explicit patient column exists.
    """

    if pd.isna(sample_id):
        return pd.NA

    text = str(sample_id).strip()

    cleaned = re.sub(
        r"[-_]D(?:AY)?[-_ ]?\d+(?:\.\d+)?$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return cleaned if cleaned else pd.NA


def normalize_boolean(series: pd.Series) -> pd.Series:
    """Normalize common Boolean and malignant-status encodings."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        return numeric.fillna(0).ne(0)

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
        "tumor",
        "tumour",
        "aml",
    }

    false_values = {
        "false",
        "f",
        "no",
        "n",
        "0",
        "nonmalignant",
        "non-malignant",
        "normal",
        "healthy",
    }

    result = pd.Series(False, index=series.index, dtype=bool)

    result.loc[text.isin(true_values)] = True
    result.loc[text.isin(false_values)] = False

    unresolved = ~text.isin(true_values | false_values) & text.notna()

    if unresolved.any():
        malignant_regex = "|".join(MALIGNANT_LABEL_PATTERNS)
        result.loc[unresolved] = (
            text.loc[unresolved]
            .str.contains(
                malignant_regex,
                regex=True,
                na=False,
                case=False,
            )
        )

    return result


def infer_malignant_cells(obs: pd.DataFrame) -> tuple[pd.Series, str]:
    """
    Identify malignant cells.

    Preference:
    1. Explicit malignant-status column.
    2. Cell-type annotation containing malignant/AML/blast labels.
    """

    malignant_column = find_column(
        obs.columns,
        MALIGNANT_COLUMN_CANDIDATES,
        required=False,
    )

    if malignant_column is not None:
        malignant = normalize_boolean(obs[malignant_column])

        return malignant, malignant_column

    cell_type_column = find_column(
        obs.columns,
        CELL_TYPE_COLUMN_CANDIDATES,
        required=False,
    )

    if cell_type_column is None:
        raise KeyError(
            "No malignant-status or cell-type column was identified.\n"
            "Add the relevant column name to "
            "MALIGNANT_COLUMN_CANDIDATES or "
            "CELL_TYPE_COLUMN_CANDIDATES."
        )

    labels = clean_string_series(obs[cell_type_column])
    malignant_regex = "|".join(MALIGNANT_LABEL_PATTERNS)

    malignant = labels.str.contains(
        malignant_regex,
        regex=True,
        case=False,
        na=False,
    )

    return malignant.astype(bool), cell_type_column


def summarize_samples(obs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Construct one summary row per sample."""

    sample_column = find_column(
        obs.columns,
        SAMPLE_COLUMN_CANDIDATES,
        required=True,
    )

    patient_column = find_column(
        obs.columns,
        PATIENT_COLUMN_CANDIDATES,
        required=False,
    )

    day_column = find_column(
        obs.columns,
        TIME_DAY_COLUMN_CANDIDATES,
        required=False,
    )

    stage_column = find_column(
        obs.columns,
        STAGE_COLUMN_CANDIDATES,
        required=False,
    )

    malignant, malignant_source = infer_malignant_cells(obs)

    work = obs.copy()
    work["_sample_id"] = clean_string_series(work[sample_column])
    work["_is_malignant"] = malignant

    if patient_column is not None:
        work["_patient_id"] = clean_string_series(work[patient_column])
    else:
        work["_patient_id"] = work["_sample_id"].map(
            parse_patient_from_sample_id
        )

    if day_column is not None:
        work["_time_days"] = pd.to_numeric(
            work[day_column],
            errors="coerce",
        )
    else:
        work["_time_days"] = np.nan

    parsed_days = work["_sample_id"].map(parse_day_from_sample_id)

    work["_time_days"] = work["_time_days"].fillna(parsed_days)

    if stage_column is not None:
        work["_source_stage"] = clean_string_series(work[stage_column])
    else:
        work["_source_stage"] = pd.Series(
            pd.NA,
            index=work.index,
            dtype="string",
        )

    missing_required = (
        work["_sample_id"].isna()
        | work["_patient_id"].isna()
        | work["_time_days"].isna()
    )

    if missing_required.any():
        problem = work.loc[
            missing_required,
            [
                "_sample_id",
                "_patient_id",
                "_time_days",
            ],
        ].drop_duplicates()

        raise ValueError(
            "Some cells lack a usable sample ID, patient ID, or time day.\n"
            f"Problematic records:\n{problem.head(30).to_string(index=False)}"
        )

    sample_summary = (
        work.groupby(
            [
                "_patient_id",
                "_sample_id",
                "_time_days",
                "_source_stage",
            ],
            dropna=False,
            observed=True,
        )
        .agg(
            n_cells=("_is_malignant", "size"),
            n_malignant_cells=("_is_malignant", "sum"),
        )
        .reset_index()
        .rename(
            columns={
                "_patient_id": "patient_id",
                "_sample_id": "sample_id",
                "_time_days": "time_days",
                "_source_stage": "source_stage",
            }
        )
    )

    sample_summary["time_months"] = (
        sample_summary["time_days"] / 30.4375
    )

    sample_summary["malignant_fraction"] = (
        sample_summary["n_malignant_cells"]
        / sample_summary["n_cells"]
    )

    sample_summary["harmonized_stage"] = np.where(
        sample_summary["time_days"].eq(0),
        "diagnosis",
        "followup",
    )

    sample_summary["meets_malignant_threshold"] = (
        sample_summary["n_malignant_cells"]
        >= MIN_MALIGNANT_CELLS
    )

    sample_summary = sample_summary.sort_values(
        ["patient_id", "time_days", "sample_id"]
    ).reset_index(drop=True)

    source_columns = {
        "sample_column": sample_column,
        "patient_column": patient_column or "parsed_from_sample_id",
        "day_column": day_column or "parsed_from_sample_id",
        "stage_column": stage_column or "not_available",
        "malignant_source": malignant_source,
    }

    return sample_summary, source_columns


def choose_single_diagnosis(
    patient_samples: pd.DataFrame,
) -> tuple[pd.Series | None, str]:
    """Select one eligible diagnosis sample."""

    diagnoses = patient_samples.loc[
        patient_samples["time_days"].eq(0)
    ].copy()

    if diagnoses.empty:
        return None, "no_day0_diagnosis_sample"

    eligible = diagnoses.loc[
        diagnoses["meets_malignant_threshold"]
    ].copy()

    if eligible.empty:
        maximum = int(diagnoses["n_malignant_cells"].max())

        return (
            None,
            "diagnosis_below_malignant_threshold"
            f"_max_{maximum}",
        )

    # Prefer the diagnosis sample with the most malignant cells.
    eligible = eligible.sort_values(
        ["n_malignant_cells", "n_cells", "sample_id"],
        ascending=[False, False, True],
    )

    return eligible.iloc[0], "selected"


def choose_single_followup(
    patient_samples: pd.DataFrame,
) -> tuple[pd.Series | None, str]:
    """Select the latest eligible post-diagnosis sample."""

    followups = patient_samples.loc[
        patient_samples["time_days"].gt(0)
    ].copy()

    if followups.empty:
        return None, "no_post_diagnosis_sample"

    eligible = followups.loc[
        followups["meets_malignant_threshold"]
    ].copy()

    if eligible.empty:
        maximum = int(followups["n_malignant_cells"].max())

        return (
            None,
            "followup_below_malignant_threshold"
            f"_max_{maximum}",
        )

    # Latest eligible endpoint is the primary rule.
    # Malignant-cell count breaks ties between samples on the same day.
    eligible = eligible.sort_values(
        ["time_days", "n_malignant_cells", "n_cells", "sample_id"],
        ascending=[False, False, False, True],
    )

    return eligible.iloc[0], "selected"


def build_pair_table(
    sample_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select diagnosis-to-follow-up pairs and produce audit tables."""

    pair_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    excluded_rows: list[dict[str, object]] = []

    for patient_id, patient_samples in sample_summary.groupby(
        "patient_id",
        sort=True,
        observed=True,
    ):
        diagnosis, diagnosis_reason = choose_single_diagnosis(
            patient_samples
        )

        followup, followup_reason = choose_single_followup(
            patient_samples
        )

        included = diagnosis is not None and followup is not None

        audit_rows.append(
            {
                "patient_id": patient_id,
                "n_patient_samples": len(patient_samples),
                "n_day0_samples": int(
                    patient_samples["time_days"].eq(0).sum()
                ),
                "n_followup_samples": int(
                    patient_samples["time_days"].gt(0).sum()
                ),
                "n_eligible_samples": int(
                    patient_samples[
                        "meets_malignant_threshold"
                    ].sum()
                ),
                "diagnosis_selection": diagnosis_reason,
                "followup_selection": followup_reason,
                "included": included,
            }
        )

        if not included:
            exclusion_reasons = []

            if diagnosis is None:
                exclusion_reasons.append(diagnosis_reason)

            if followup is None:
                exclusion_reasons.append(followup_reason)

            excluded_rows.append(
                {
                    "patient_id": patient_id,
                    "exclusion_reason": ";".join(exclusion_reasons),
                    "available_samples": "|".join(
                        patient_samples["sample_id"].astype(str)
                    ),
                    "available_days": "|".join(
                        patient_samples["time_days"]
                        .astype(str)
                    ),
                    "malignant_counts": "|".join(
                        patient_samples["n_malignant_cells"]
                        .astype(str)
                    ),
                }
            )

            continue

        dt_days = (
            float(followup["time_days"])
            - float(diagnosis["time_days"])
        )

        if dt_days <= 0:
            raise ValueError(
                f"Nonpositive transition interval for {patient_id}: "
                f"{dt_days}"
            )

        pair_rows.append(
            {
                "patient_id": patient_id,
                "diagnosis_sample_id": diagnosis["sample_id"],
                "endpoint_sample_id": followup["sample_id"],
                "diagnosis_stage": "diagnosis",
                "endpoint_stage": "followup_during_treatment",
                "diagnosis_source_stage": diagnosis["source_stage"],
                "endpoint_source_stage": followup["source_stage"],
                "diagnosis_day": float(diagnosis["time_days"]),
                "endpoint_day": float(followup["time_days"]),
                "dt_days": dt_days,
                "dt_months": dt_days / 30.4375,
                "diagnosis_n_cells": int(diagnosis["n_cells"]),
                "endpoint_n_cells": int(followup["n_cells"]),
                "diagnosis_n_malignant_cells": int(
                    diagnosis["n_malignant_cells"]
                ),
                "endpoint_n_malignant_cells": int(
                    followup["n_malignant_cells"]
                ),
                "diagnosis_malignant_fraction": float(
                    diagnosis["malignant_fraction"]
                ),
                "endpoint_malignant_fraction": float(
                    followup["malignant_fraction"]
                ),
                "malignant_threshold": MIN_MALIGNANT_CELLS,
                "pair_definition": (
                    "day0_to_latest_eligible_followup"
                ),
                "documented_relapse_transition": False,
            }
        )

    pair_table = pd.DataFrame(pair_rows)
    audit_table = pd.DataFrame(audit_rows)
    excluded_table = pd.DataFrame(excluded_rows)

    if not pair_table.empty:
        pair_table = pair_table.sort_values(
            ["patient_id"]
        ).reset_index(drop=True)

    if not audit_table.empty:
        audit_table = audit_table.sort_values(
            ["patient_id"]
        ).reset_index(drop=True)

    if not excluded_table.empty:
        excluded_table = excluded_table.sort_values(
            ["patient_id"]
        ).reset_index(drop=True)

    return pair_table, audit_table, excluded_table


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("GSE116256 harmonized diagnosis-to-follow-up pair selection")
    print("=" * 78)

    if not H5AD_PATH.exists():
        raise FileNotFoundError(
            f"AnnData file not found:\n{H5AD_PATH}\n\n"
            "Update H5AD_PATH to the AnnData file generated by "
            "10_build_GSE116256_anndata.py."
        )

    print(f"Input AnnData: {H5AD_PATH}")
    print(f"Malignant threshold: >= {MIN_MALIGNANT_CELLS} cells")

    adata = ad.read_h5ad(H5AD_PATH)

    print(f"Cells: {adata.n_obs:,}")
    print(f"Genes: {adata.n_vars:,}")

    sample_summary, source_columns = summarize_samples(adata.obs)

    pair_table, audit_table, excluded_table = build_pair_table(
        sample_summary
    )

    sample_summary.to_csv(
        OUTPUT_SAMPLE_COUNTS,
        index=False,
    )

    pair_table.to_csv(
        OUTPUT_PAIR_FILE,
        index=False,
    )

    audit_table.to_csv(
        OUTPUT_AUDIT,
        index=False,
    )

    excluded_table.to_csv(
        OUTPUT_EXCLUDED,
        index=False,
    )

    print("\nResolved source columns")
    print("-" * 78)

    for key, value in source_columns.items():
        print(f"{key}: {value}")

    print("\nSample summary")
    print("-" * 78)
    print(f"Patients: {sample_summary['patient_id'].nunique()}")
    print(f"Samples: {len(sample_summary)}")
    print(
        "Samples meeting malignant threshold: "
        f"{sample_summary['meets_malignant_threshold'].sum()}"
    )

    print("\nPair-selection summary")
    print("-" * 78)
    print(f"Selected transitions: {len(pair_table)}")
    print(f"Excluded patients: {len(excluded_table)}")

    if not pair_table.empty:
        print(
            "Median interval, days: "
            f"{pair_table['dt_days'].median():.1f}"
        )
        print(
            "Interval range, days: "
            f"{pair_table['dt_days'].min():.1f}"
            "–"
            f"{pair_table['dt_days'].max():.1f}"
        )

        print("\nSelected pairs")
        print(
            pair_table[
                [
                    "patient_id",
                    "diagnosis_sample_id",
                    "endpoint_sample_id",
                    "dt_days",
                    "diagnosis_n_malignant_cells",
                    "endpoint_n_malignant_cells",
                ]
            ].to_string(index=False)
        )
    else:
        print(
            "\nWARNING: No patients satisfied the complete "
            "pair-selection criteria."
        )

    if not excluded_table.empty:
        print("\nExclusions")
        print(
            excluded_table[
                [
                    "patient_id",
                    "exclusion_reason",
                ]
            ].to_string(index=False)
        )

    print("\nOutputs")
    print("-" * 78)
    print(OUTPUT_SAMPLE_COUNTS)
    print(OUTPUT_PAIR_FILE)
    print(OUTPUT_AUDIT)
    print(OUTPUT_EXCLUDED)

    print("\nImportant interpretation")
    print("-" * 78)
    print(
        "GSE116256 endpoints are treatment-associated follow-up samples, "
        "not documented relapse samples. These transitions must not be "
        "reported as diagnosis-to-relapse transitions."
    )


if __name__ == "__main__":
    main()
