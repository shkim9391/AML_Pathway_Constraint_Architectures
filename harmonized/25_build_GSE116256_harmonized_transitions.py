"""
25_build_GSE116256_harmonized_transitions.py

Build one diagnosis-to-treatment-follow-up transition per patient and
pathway from the harmonized GSE116256 sample-level pathway-score table.

Input
-----
outputs/24_harmonized_pathway_scores/
    GSE116256_harmonized_59_pathway_scores_long_malignant_ge10.csv

Expected input dimensions
-------------------------
5 patients × 2 samples × 59 pathways = 590 rows.

Primary output
--------------
outputs/25_harmonized_transitions/
    GSE116256_harmonized_transitions_malignant_ge10.csv

Expected output dimensions
--------------------------
5 patients × 59 pathways = 295 transition rows.

For each patient and pathway:

    x_diagnosis = diagnosis sample mean pathway score
    x_followup  = follow-up sample mean pathway score

    transition_measurement_variance
        = diagnosis_measurement_variance
        + followup_measurement_variance

Important interpretation
------------------------
The GSE116256 endpoints are treatment-associated follow-up samples rather
than documented relapse samples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(
    "Molecular_Pathways_OU_Levy_Model/GSE116256"
)

INPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "24_harmonized_pathway_scores"
    / "GSE116256_harmonized_59_pathway_scores_long_malignant_ge10.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "25_harmonized_transitions"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_TRANSITIONS = (
    OUTPUT_DIR
    / "GSE116256_harmonized_transitions_malignant_ge10.csv"
)

OUTPUT_AUDIT = (
    OUTPUT_DIR
    / "GSE116256_harmonized_transition_audit_malignant_ge10.csv"
)

OUTPUT_PATHWAY_SUMMARY = (
    OUTPUT_DIR
    / "GSE116256_harmonized_transition_pathway_summary_malignant_ge10.csv"
)

OUTPUT_PATIENT_SUMMARY = (
    OUTPUT_DIR
    / "GSE116256_harmonized_transition_patient_summary_malignant_ge10.csv"
)

EXPECTED_N_PATIENTS = 5
EXPECTED_N_PATHWAYS = 59
EXPECTED_N_SAMPLE_ROWS = (
    EXPECTED_N_PATIENTS
    * EXPECTED_N_PATHWAYS
    * 2
)
EXPECTED_N_TRANSITIONS = (
    EXPECTED_N_PATIENTS
    * EXPECTED_N_PATHWAYS
)

MIN_MALIGNANT_CELLS = 10
DAYS_PER_MONTH = 30.4375
NUMERIC_TOLERANCE = 1e-8


# ---------------------------------------------------------------------
# Required input columns
# ---------------------------------------------------------------------

REQUIRED_COLUMNS = (
    "patient_id",
    "sample_id",
    "pathway",
    "pathway_score",
    "cell_level_variance",
    "measurement_variance",
    "standard_error",
    "n_scored_cells",
    "harmonized_stage",
    "transition_order",
    "time_days",
    "time_months",
    "dt_days",
    "dt_months",
    "n_malignant_cells",
    "malignant_threshold",
    "endpoint_interpretation",
)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def require_columns(
    table: pd.DataFrame,
    required_columns: Iterable[str],
) -> None:
    """Raise an informative error when required columns are absent."""

    missing = [
        column
        for column in required_columns
        if column not in table.columns
    ]

    if missing:
        raise KeyError(
            "The Script 24 long-format table is missing required "
            f"columns:\n{missing}\n\n"
            f"Available columns:\n{list(table.columns)}"
        )


def clean_string_series(
    series: pd.Series,
) -> pd.Series:
    """Convert values to stripped nullable strings."""

    result = series.astype("string").str.strip()

    return result.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA,
            "<NA>": pd.NA,
        }
    )


def validate_numeric_column(
    table: pd.DataFrame,
    column: str,
    allow_zero: bool = True,
    allow_negative: bool = False,
) -> None:
    """Validate that a numeric column contains finite valid values."""

    values = pd.to_numeric(
        table[column],
        errors="coerce",
    )

    invalid = values.isna() | ~np.isfinite(values)

    if invalid.any():
        problematic = table.loc[
            invalid,
            [
                "patient_id",
                "sample_id",
                "pathway",
                column,
            ],
        ]

        raise ValueError(
            f"Column {column!r} contains missing or nonfinite values:\n"
            f"{problematic.head(30).to_string(index=False)}"
        )

    if not allow_negative and (values < 0).any():
        problematic = table.loc[
            values < 0,
            [
                "patient_id",
                "sample_id",
                "pathway",
                column,
            ],
        ]

        raise ValueError(
            f"Column {column!r} contains negative values:\n"
            f"{problematic.head(30).to_string(index=False)}"
        )

    if not allow_zero and (values <= 0).any():
        problematic = table.loc[
            values <= 0,
            [
                "patient_id",
                "sample_id",
                "pathway",
                column,
            ],
        ]

        raise ValueError(
            f"Column {column!r} must be strictly positive:\n"
            f"{problematic.head(30).to_string(index=False)}"
        )


def values_are_close(
    left: float,
    right: float,
    tolerance: float = NUMERIC_TOLERANCE,
) -> bool:
    """Compare two finite numeric values with absolute tolerance."""

    if not np.isfinite(left) or not np.isfinite(right):
        return False

    return bool(
        np.isclose(
            left,
            right,
            rtol=0.0,
            atol=tolerance,
        )
    )


# ---------------------------------------------------------------------
# Input preparation and validation
# ---------------------------------------------------------------------

def prepare_input_table(
    raw_table: pd.DataFrame,
) -> pd.DataFrame:
    """Clean and validate the Script 24 sample-level score table."""

    require_columns(
        raw_table,
        REQUIRED_COLUMNS,
    )

    table = raw_table.copy()

    for column in (
        "patient_id",
        "sample_id",
        "pathway",
        "harmonized_stage",
        "endpoint_interpretation",
    ):
        table[column] = clean_string_series(
            table[column]
        )

    numeric_columns = (
        "pathway_score",
        "cell_level_variance",
        "measurement_variance",
        "standard_error",
        "n_scored_cells",
        "transition_order",
        "time_days",
        "time_months",
        "dt_days",
        "dt_months",
        "n_malignant_cells",
        "malignant_threshold",
    )

    for column in numeric_columns:
        table[column] = pd.to_numeric(
            table[column],
            errors="coerce",
        )

    for column in (
        "patient_id",
        "sample_id",
        "pathway",
        "harmonized_stage",
    ):
        if table[column].isna().any():
            problematic = table.loc[
                table[column].isna(),
                [
                    "patient_id",
                    "sample_id",
                    "pathway",
                    "harmonized_stage",
                ],
            ]

            raise ValueError(
                f"Missing values found in {column!r}:\n"
                f"{problematic.head(30).to_string(index=False)}"
            )

    validate_numeric_column(
        table,
        "pathway_score",
        allow_negative=True,
    )

    validate_numeric_column(
        table,
        "cell_level_variance",
        allow_negative=False,
    )

    validate_numeric_column(
        table,
        "measurement_variance",
        allow_negative=False,
    )

    validate_numeric_column(
        table,
        "standard_error",
        allow_negative=False,
    )

    validate_numeric_column(
        table,
        "n_scored_cells",
        allow_zero=False,
        allow_negative=False,
    )

    validate_numeric_column(
        table,
        "time_days",
        allow_negative=False,
    )

    validate_numeric_column(
        table,
        "dt_days",
        allow_zero=False,
        allow_negative=False,
    )

    validate_numeric_column(
        table,
        "dt_months",
        allow_zero=False,
        allow_negative=False,
    )

    validate_numeric_column(
        table,
        "n_malignant_cells",
        allow_zero=False,
        allow_negative=False,
    )

    observed_stages = set(
        table["harmonized_stage"].dropna().unique()
    )

    expected_stages = {
        "diagnosis",
        "followup",
    }

    if observed_stages != expected_stages:
        raise ValueError(
            "Unexpected harmonized-stage values.\n"
            f"Expected: {sorted(expected_stages)}\n"
            f"Observed: {sorted(observed_stages)}"
        )

    expected_order = {
        "diagnosis": 0,
        "followup": 1,
    }

    incorrect_order = table.apply(
        lambda row: (
            int(row["transition_order"])
            != expected_order[row["harmonized_stage"]]
        ),
        axis=1,
    )

    if incorrect_order.any():
        problematic = table.loc[
            incorrect_order,
            [
                "patient_id",
                "sample_id",
                "pathway",
                "harmonized_stage",
                "transition_order",
            ],
        ]

        raise ValueError(
            "Transition order is inconsistent with harmonized stage:\n"
            f"{problematic.head(30).to_string(index=False)}"
        )

    duplicated = table.duplicated(
        subset=[
            "patient_id",
            "pathway",
            "harmonized_stage",
        ],
        keep=False,
    )

    if duplicated.any():
        problematic = table.loc[
            duplicated,
            [
                "patient_id",
                "sample_id",
                "pathway",
                "harmonized_stage",
            ],
        ].sort_values(
            [
                "patient_id",
                "pathway",
                "harmonized_stage",
            ]
        )

        raise ValueError(
            "More than one sample exists for a patient-pathway-stage "
            "combination:\n"
            f"{problematic.to_string(index=False)}"
        )

    return table.sort_values(
        [
            "pathway",
            "patient_id",
            "transition_order",
        ]
    ).reset_index(drop=True)


def validate_global_dimensions(
    table: pd.DataFrame,
) -> None:
    """Validate expected cohort dimensions."""

    n_rows = len(table)
    n_patients = table["patient_id"].nunique()
    n_samples = table["sample_id"].nunique()
    n_pathways = table["pathway"].nunique()

    if n_rows != EXPECTED_N_SAMPLE_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_N_SAMPLE_ROWS} sample-pathway rows, "
            f"but found {n_rows}."
        )

    if n_patients != EXPECTED_N_PATIENTS:
        raise ValueError(
            f"Expected {EXPECTED_N_PATIENTS} patients, "
            f"but found {n_patients}."
        )

    if n_samples != EXPECTED_N_PATIENTS * 2:
        raise ValueError(
            f"Expected {EXPECTED_N_PATIENTS * 2} selected samples, "
            f"but found {n_samples}."
        )

    if n_pathways != EXPECTED_N_PATHWAYS:
        raise ValueError(
            f"Expected {EXPECTED_N_PATHWAYS} pathways, "
            f"but found {n_pathways}."
        )

    patient_pathway_counts = (
        table.groupby(
            [
                "patient_id",
                "pathway",
            ],
            observed=True,
        )
        .size()
    )

    invalid_counts = patient_pathway_counts.loc[
        patient_pathway_counts != 2
    ]

    if not invalid_counts.empty:
        raise ValueError(
            "Each patient-pathway combination must contain exactly "
            "two rows: one diagnosis and one follow-up.\n"
            f"{invalid_counts.to_string()}"
        )

    pathway_patient_counts = (
        table.groupby(
            "pathway",
            observed=True,
        )["patient_id"]
        .nunique()
    )

    invalid_pathways = pathway_patient_counts.loc[
        pathway_patient_counts
        != EXPECTED_N_PATIENTS
    ]

    if not invalid_pathways.empty:
        raise ValueError(
            "Each pathway must contain all expected patients:\n"
            f"{invalid_pathways.to_string()}"
        )


# ---------------------------------------------------------------------
# Transition construction
# ---------------------------------------------------------------------

def build_transition_row(
    patient_id: str,
    pathway: str,
    pair: pd.DataFrame,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build and audit one patient-level pathway transition."""

    diagnosis_rows = pair.loc[
        pair["harmonized_stage"].eq("diagnosis")
    ]

    followup_rows = pair.loc[
        pair["harmonized_stage"].eq("followup")
    ]

    if len(diagnosis_rows) != 1:
        raise ValueError(
            f"{patient_id}, {pathway}: expected one diagnosis row, "
            f"found {len(diagnosis_rows)}."
        )

    if len(followup_rows) != 1:
        raise ValueError(
            f"{patient_id}, {pathway}: expected one follow-up row, "
            f"found {len(followup_rows)}."
        )

    diagnosis = diagnosis_rows.iloc[0]
    followup = followup_rows.iloc[0]

    diagnosis_day = float(
        diagnosis["time_days"]
    )

    followup_day = float(
        followup["time_days"]
    )

    calculated_dt_days = (
        followup_day - diagnosis_day
    )

    reported_dt_days_diagnosis = float(
        diagnosis["dt_days"]
    )

    reported_dt_days_followup = float(
        followup["dt_days"]
    )

    reported_dt_months_diagnosis = float(
        diagnosis["dt_months"]
    )

    reported_dt_months_followup = float(
        followup["dt_months"]
    )

    calculated_dt_months = (
        calculated_dt_days / DAYS_PER_MONTH
    )

    dt_days_consistent = (
        values_are_close(
            calculated_dt_days,
            reported_dt_days_diagnosis,
        )
        and values_are_close(
            calculated_dt_days,
            reported_dt_days_followup,
        )
    )

    dt_months_consistent = (
        values_are_close(
            calculated_dt_months,
            reported_dt_months_diagnosis,
        )
        and values_are_close(
            calculated_dt_months,
            reported_dt_months_followup,
        )
    )

    if calculated_dt_days <= 0:
        raise ValueError(
            f"{patient_id}, {pathway}: nonpositive transition "
            f"interval {calculated_dt_days} days."
        )

    if not dt_days_consistent:
        raise ValueError(
            f"{patient_id}, {pathway}: inconsistent dt_days values.\n"
            f"Calculated: {calculated_dt_days}\n"
            f"Diagnosis row: {reported_dt_days_diagnosis}\n"
            f"Follow-up row: {reported_dt_days_followup}"
        )

    if not dt_months_consistent:
        raise ValueError(
            f"{patient_id}, {pathway}: inconsistent dt_months values.\n"
            f"Calculated: {calculated_dt_months}\n"
            f"Diagnosis row: {reported_dt_months_diagnosis}\n"
            f"Follow-up row: {reported_dt_months_followup}"
        )

    diagnosis_variance = float(
        diagnosis["measurement_variance"]
    )

    followup_variance = float(
        followup["measurement_variance"]
    )

    transition_variance = (
        diagnosis_variance
        + followup_variance
    )

    if transition_variance < 0:
        raise ValueError(
            f"{patient_id}, {pathway}: negative combined "
            "measurement variance."
        )

    diagnosis_n_malignant = int(
        diagnosis["n_malignant_cells"]
    )

    followup_n_malignant = int(
        followup["n_malignant_cells"]
    )

    if diagnosis_n_malignant < MIN_MALIGNANT_CELLS:
        raise ValueError(
            f"{patient_id}, {pathway}: diagnosis has only "
            f"{diagnosis_n_malignant} malignant cells."
        )

    if followup_n_malignant < MIN_MALIGNANT_CELLS:
        raise ValueError(
            f"{patient_id}, {pathway}: follow-up has only "
            f"{followup_n_malignant} malignant cells."
        )

    diagnosis_score = float(
        diagnosis["pathway_score"]
    )

    followup_score = float(
        followup["pathway_score"]
    )

    score_change = (
        followup_score - diagnosis_score
    )

    transition_row = {
        "patient_id": patient_id,
        "pathway": pathway,

        "diagnosis_sample_id":
            diagnosis["sample_id"],
        "followup_sample_id":
            followup["sample_id"],

        "diagnosis_stage": "diagnosis",
        "followup_stage":
            "treatment_associated_followup",

        "diagnosis_day": diagnosis_day,
        "followup_day": followup_day,
        "dt_days": calculated_dt_days,

        "diagnosis_month": float(
            diagnosis["time_months"]
        ),
        "followup_month": float(
            followup["time_months"]
        ),
        "dt_months": calculated_dt_months,

        "x_diagnosis": diagnosis_score,
        "x_followup": followup_score,
        "delta_x_followup_minus_diagnosis":
            score_change,
        "absolute_delta_x": abs(score_change),

        "diagnosis_cell_level_variance":
            float(
                diagnosis[
                    "cell_level_variance"
                ]
            ),
        "followup_cell_level_variance":
            float(
                followup[
                    "cell_level_variance"
                ]
            ),

        "diagnosis_measurement_variance":
            diagnosis_variance,
        "followup_measurement_variance":
            followup_variance,
        "transition_measurement_variance":
            transition_variance,

        "diagnosis_standard_error":
            float(
                diagnosis["standard_error"]
            ),
        "followup_standard_error":
            float(
                followup["standard_error"]
            ),

        "diagnosis_n_scored_cells":
            int(
                diagnosis["n_scored_cells"]
            ),
        "followup_n_scored_cells":
            int(
                followup["n_scored_cells"]
            ),

        "diagnosis_n_malignant_cells":
            diagnosis_n_malignant,
        "followup_n_malignant_cells":
            followup_n_malignant,

        "malignant_threshold":
            MIN_MALIGNANT_CELLS,

        "transition_definition":
            "diagnosis_to_treatment_associated_followup",
        "documented_relapse_transition":
            False,
    }

    audit_row = {
        "patient_id": patient_id,
        "pathway": pathway,
        "diagnosis_row_present":
            len(diagnosis_rows) == 1,
        "followup_row_present":
            len(followup_rows) == 1,
        "diagnosis_sample_id":
            diagnosis["sample_id"],
        "followup_sample_id":
            followup["sample_id"],
        "calculated_dt_days":
            calculated_dt_days,
        "reported_dt_days_diagnosis":
            reported_dt_days_diagnosis,
        "reported_dt_days_followup":
            reported_dt_days_followup,
        "dt_days_consistent":
            dt_days_consistent,
        "calculated_dt_months":
            calculated_dt_months,
        "reported_dt_months_diagnosis":
            reported_dt_months_diagnosis,
        "reported_dt_months_followup":
            reported_dt_months_followup,
        "dt_months_consistent":
            dt_months_consistent,
        "diagnosis_n_malignant_cells":
            diagnosis_n_malignant,
        "followup_n_malignant_cells":
            followup_n_malignant,
        "diagnosis_meets_threshold":
            diagnosis_n_malignant
            >= MIN_MALIGNANT_CELLS,
        "followup_meets_threshold":
            followup_n_malignant
            >= MIN_MALIGNANT_CELLS,
        "transition_measurement_variance":
            transition_variance,
        "complete_transition": True,
    }

    return transition_row, audit_row


def build_transition_table(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build all patient-pathway transitions."""

    transition_rows: list[
        dict[str, object]
    ] = []

    audit_rows: list[
        dict[str, object]
    ] = []

    grouped = table.groupby(
        [
            "patient_id",
            "pathway",
        ],
        sort=True,
        observed=True,
    )

    for (
        patient_id,
        pathway,
    ), pair in grouped:
        transition_row, audit_row = (
            build_transition_row(
                patient_id=str(patient_id),
                pathway=str(pathway),
                pair=pair,
            )
        )

        transition_rows.append(
            transition_row
        )

        audit_rows.append(
            audit_row
        )

    transitions = pd.DataFrame(
        transition_rows
    )

    audit = pd.DataFrame(
        audit_rows
    )

    transitions = transitions.sort_values(
        [
            "pathway",
            "patient_id",
        ]
    ).reset_index(drop=True)

    audit = audit.sort_values(
        [
            "pathway",
            "patient_id",
        ]
    ).reset_index(drop=True)

    return transitions, audit


# ---------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------

def build_pathway_summary(
    transitions: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize transition properties by pathway."""

    summary = (
        transitions.groupby(
            "pathway",
            observed=True,
        )
        .agg(
            n_patients=(
                "patient_id",
                "nunique",
            ),
            n_transitions=(
                "patient_id",
                "size",
            ),
            mean_x_diagnosis=(
                "x_diagnosis",
                "mean",
            ),
            sd_x_diagnosis=(
                "x_diagnosis",
                "std",
            ),
            mean_x_followup=(
                "x_followup",
                "mean",
            ),
            sd_x_followup=(
                "x_followup",
                "std",
            ),
            mean_delta_x=(
                "delta_x_followup_minus_diagnosis",
                "mean",
            ),
            sd_delta_x=(
                "delta_x_followup_minus_diagnosis",
                "std",
            ),
            median_delta_x=(
                "delta_x_followup_minus_diagnosis",
                "median",
            ),
            mean_absolute_delta_x=(
                "absolute_delta_x",
                "mean",
            ),
            mean_transition_measurement_variance=(
                "transition_measurement_variance",
                "mean",
            ),
            minimum_transition_measurement_variance=(
                "transition_measurement_variance",
                "min",
            ),
            maximum_transition_measurement_variance=(
                "transition_measurement_variance",
                "max",
            ),
        )
        .reset_index()
    )

    return summary.sort_values(
        "pathway"
    ).reset_index(drop=True)


def build_patient_summary(
    transitions: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize pathway-transition coverage by patient."""

    summary = (
        transitions.groupby(
            "patient_id",
            observed=True,
        )
        .agg(
            diagnosis_sample_id=(
                "diagnosis_sample_id",
                "first",
            ),
            followup_sample_id=(
                "followup_sample_id",
                "first",
            ),
            diagnosis_day=(
                "diagnosis_day",
                "first",
            ),
            followup_day=(
                "followup_day",
                "first",
            ),
            dt_days=(
                "dt_days",
                "first",
            ),
            dt_months=(
                "dt_months",
                "first",
            ),
            n_pathways=(
                "pathway",
                "nunique",
            ),
            diagnosis_n_malignant_cells=(
                "diagnosis_n_malignant_cells",
                "first",
            ),
            followup_n_malignant_cells=(
                "followup_n_malignant_cells",
                "first",
            ),
            mean_absolute_pathway_change=(
                "absolute_delta_x",
                "mean",
            ),
            median_absolute_pathway_change=(
                "absolute_delta_x",
                "median",
            ),
        )
        .reset_index()
    )

    return summary.sort_values(
        "patient_id"
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# Final validation
# ---------------------------------------------------------------------

def validate_transition_table(
    transitions: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    """Apply final integrity checks to the constructed transition table."""

    if len(transitions) != EXPECTED_N_TRANSITIONS:
        raise ValueError(
            f"Expected {EXPECTED_N_TRANSITIONS} transitions, "
            f"but generated {len(transitions)}."
        )

    if (
        transitions["patient_id"].nunique()
        != EXPECTED_N_PATIENTS
    ):
        raise ValueError(
            "Unexpected number of patients in transition table."
        )

    if (
        transitions["pathway"].nunique()
        != EXPECTED_N_PATHWAYS
    ):
        raise ValueError(
            "Unexpected number of pathways in transition table."
        )

    duplicated = transitions.duplicated(
        subset=[
            "patient_id",
            "pathway",
        ],
        keep=False,
    )

    if duplicated.any():
        problematic = transitions.loc[
            duplicated,
            [
                "patient_id",
                "pathway",
            ],
        ]

        raise ValueError(
            "Duplicated patient-pathway transitions found:\n"
            f"{problematic.to_string(index=False)}"
        )

    pathway_counts = (
        transitions.groupby(
            "pathway",
            observed=True,
        )
        .size()
    )

    if not (
        pathway_counts
        == EXPECTED_N_PATIENTS
    ).all():
        raise ValueError(
            "Not all pathways contain five transitions:\n"
            f"{pathway_counts.to_string()}"
        )

    patient_counts = (
        transitions.groupby(
            "patient_id",
            observed=True,
        )
        .size()
    )

    if not (
        patient_counts
        == EXPECTED_N_PATHWAYS
    ).all():
        raise ValueError(
            "Not all patients contain 59 pathways:\n"
            f"{patient_counts.to_string()}"
        )

    if not audit[
        "complete_transition"
    ].all():
        raise ValueError(
            "One or more transitions failed the completeness audit."
        )

    if not audit[
        "dt_days_consistent"
    ].all():
        raise ValueError(
            "One or more transitions have inconsistent day intervals."
        )

    if not audit[
        "dt_months_consistent"
    ].all():
        raise ValueError(
            "One or more transitions have inconsistent month intervals."
        )

    if not audit[
        "diagnosis_meets_threshold"
    ].all():
        raise ValueError(
            "One or more diagnosis samples fail the malignant-cell "
            "threshold."
        )

    if not audit[
        "followup_meets_threshold"
    ].all():
        raise ValueError(
            "One or more follow-up samples fail the malignant-cell "
            "threshold."
        )

    required_model_columns = (
        "patient_id",
        "pathway",
        "x_diagnosis",
        "x_followup",
        "dt_months",
        "transition_measurement_variance",
    )

    if transitions[
        list(required_model_columns)
    ].isna().any().any():
        raise ValueError(
            "Missing model inputs remain in the final transition table."
        )

    if (
        transitions[
            "transition_measurement_variance"
        ]
        < 0
    ).any():
        raise ValueError(
            "Negative transition measurement variance found."
        )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("GSE116256 harmonized transition-table construction")
    print("=" * 78)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Script 24 pathway-score table not found:\n"
            f"{INPUT_FILE}"
        )

    print(f"Input: {INPUT_FILE}")

    raw_table = pd.read_csv(
        INPUT_FILE
    )

    print(f"Input rows: {len(raw_table):,}")

    table = prepare_input_table(
        raw_table
    )

    validate_global_dimensions(
        table
    )

    print("\nValidated input")
    print("-" * 78)
    print(
        f"Patients: "
        f"{table['patient_id'].nunique()}"
    )
    print(
        f"Samples: "
        f"{table['sample_id'].nunique()}"
    )
    print(
        f"Pathways: "
        f"{table['pathway'].nunique()}"
    )
    print(
        f"Sample-pathway rows: "
        f"{len(table)}"
    )

    transitions, audit = (
        build_transition_table(
            table
        )
    )

    validate_transition_table(
        transitions,
        audit,
    )

    pathway_summary = (
        build_pathway_summary(
            transitions
        )
    )

    patient_summary = (
        build_patient_summary(
            transitions
        )
    )

    transitions.to_csv(
        OUTPUT_TRANSITIONS,
        index=False,
    )

    audit.to_csv(
        OUTPUT_AUDIT,
        index=False,
    )

    pathway_summary.to_csv(
        OUTPUT_PATHWAY_SUMMARY,
        index=False,
    )

    patient_summary.to_csv(
        OUTPUT_PATIENT_SUMMARY,
        index=False,
    )

    print("\nTransition output")
    print("-" * 78)
    print(
        f"Patients: "
        f"{transitions['patient_id'].nunique()}"
    )
    print(
        f"Pathways: "
        f"{transitions['pathway'].nunique()}"
    )
    print(
        f"Transitions: "
        f"{len(transitions)}"
    )
    print(
        "Transitions per pathway: "
        f"{transitions.groupby('pathway').size().min()}"
        "–"
        f"{transitions.groupby('pathway').size().max()}"
    )

    print("\nPatient transitions")
    print("-" * 78)
    print(
        patient_summary[
            [
                "patient_id",
                "diagnosis_sample_id",
                "followup_sample_id",
                "dt_days",
                "n_pathways",
                "diagnosis_n_malignant_cells",
                "followup_n_malignant_cells",
            ]
        ].to_string(index=False)
    )

    print("\nModel-input columns")
    print("-" * 78)
    print(
        transitions[
            [
                "patient_id",
                "pathway",
                "x_diagnosis",
                "x_followup",
                "dt_months",
                "transition_measurement_variance",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\nPathway-score change summary")
    print("-" * 78)
    print(
        transitions[
            "delta_x_followup_minus_diagnosis"
        ].describe().to_string()
    )

    print("\nOutputs")
    print("-" * 78)
    print(OUTPUT_TRANSITIONS)
    print(OUTPUT_AUDIT)
    print(OUTPUT_PATHWAY_SUMMARY)
    print(OUTPUT_PATIENT_SUMMARY)

    print("\nReady for Script 26")
    print("-" * 78)
    print(
        "The primary transition table contains one row per "
        "patient-pathway combination and can be used directly by "
        "26_fit_GSE116256_reduced_OU_vs_Brownian.py."
    )

    print("\nImportant interpretation")
    print("-" * 78)
    print(
        "These are diagnosis-to-treatment-associated-follow-up "
        "transitions, not documented diagnosis-to-relapse transitions."
    )


if __name__ == "__main__":
    main()
