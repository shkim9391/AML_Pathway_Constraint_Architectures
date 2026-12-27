"""
19_build_GSE235063_pathway_state_space_and_transitions.py

Build threshold-specific pediatric AML pathway state matrices and matched
diagnosis-to-relapse transition tables from GSE235063 malignant-cell pathway
scores.

Analyses
--------
- malignant_ge10
- malignant_ge20
- malignant_ge50

The modeled pathway state is activity_z_diagnosis, matching the adult AML
workflow.

Time is expressed in months:
    delta_months = delta_days / 30.4375
"""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model/GSE235063"
)

INPUT_DIR = (
    ROOT
    / "outputs"
    / "18_GSE235063_pathway_scores"
)

SCORE_PATH = (
    INPUT_DIR
    / "GSE235063_malignant_sample_pathway_scores.csv"
)

SUPPORT_PATH = (
    INPUT_DIR
    / "GSE235063_pathway_scoring_sample_support.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "19_GSE235063_pathway_transitions"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PATHWAY_METADATA_PATH = Path(
    "Molecular_Pathways_OU_Levy_Model/config/pathway_metadata.csv"
)

DAYS_PER_MONTH = 30.4375
DAYS_PER_YEAR = 365.25

ANALYSES = {
    "malignant_ge10": 10,
    "malignant_ge20": 20,
    "malignant_ge50": 50,
}

VALUE_COLUMN = "activity_z_diagnosis"
MIN_PATHWAY_SAMPLE_COVERAGE = 0.80


def coerce_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def validate_inputs() -> None:
    required = [
        SCORE_PATH,
        SUPPORT_PATH,
        PATHWAY_METADATA_PATH,
    ]

    missing = [
        path
        for path in required
        if not path.exists()
    ]

    if missing:
        sys.exit(
            "ERROR: Missing required files:\n"
            + "\n".join(map(str, missing))
        )


def build_analysis(
    scores: pd.DataFrame,
    support: pd.DataFrame,
    pathway_metadata: pd.DataFrame,
    analysis_name: str,
    threshold: int,
) -> dict:
    eligibility_column = (
        f"eligible_n_cells_ge_{threshold}"
    )

    if eligibility_column not in support.columns:
        raise ValueError(
            f"Missing eligibility column: {eligibility_column}"
        )

    eligible_support = support.loc[
        coerce_bool(
            support[eligibility_column]
        )
    ].copy()

    eligible_sample_ids = set(
        eligible_support["sample_id"]
    )

    analysis_scores = scores.loc[
        scores["sample_id"].isin(
            eligible_sample_ids
        )
    ].copy()

    if analysis_scores.empty:
        raise RuntimeError(
            f"No eligible scores for {analysis_name}"
        )

    n_samples = (
        analysis_scores["sample_id"]
        .nunique()
    )

    pathway_coverage = (
        analysis_scores.groupby(
            "pathway",
            observed=True,
        )
        .agg(
            n_samples_observed=(
                "sample_id",
                "nunique",
            ),
            n_patients_observed=(
                "patient_id",
                "nunique",
            ),
            n_nonmissing_values=(
                VALUE_COLUMN,
                lambda x: int(
                    x.notna().sum()
                ),
            ),
        )
        .reset_index()
    )

    pathway_coverage[
        "sample_coverage_fraction"
    ] = (
        pathway_coverage[
            "n_samples_observed"
        ]
        / max(n_samples, 1)
    )

    pathway_coverage[
        "retained_for_state_space"
    ] = (
        pathway_coverage[
            "sample_coverage_fraction"
        ]
        >= MIN_PATHWAY_SAMPLE_COVERAGE
    )

    retained_pathways = set(
        pathway_coverage.loc[
            pathway_coverage[
                "retained_for_state_space"
            ],
            "pathway",
        ]
    )

    analysis_scores = analysis_scores.loc[
        analysis_scores["pathway"].isin(
            retained_pathways
        )
    ].copy()

    state_metadata_columns = [
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "time_years",
        "stage",
    ]

    state_matrix = (
        analysis_scores.pivot_table(
            index=state_metadata_columns,
            columns="pathway",
            values=VALUE_COLUMN,
            aggfunc="mean",
        )
        .reset_index()
    )

    state_matrix.columns.name = None

    sample_cells = (
        eligible_support[
            [
                "sample_id",
                "n_cells",
            ]
        ]
        .drop_duplicates(
            subset=["sample_id"]
        )
    )

    state_matrix = state_matrix.merge(
        sample_cells,
        on="sample_id",
        how="left",
    )

    state_matrix = state_matrix.sort_values(
        [
            "patient_id",
            "day",
            "sample_id",
        ]
    ).reset_index(drop=True)

    state_output = (
        OUTPUT_DIR
        / f"pediatric_AML_{analysis_name}_pathway_state_matrix.csv"
    )

    state_matrix.to_csv(
        state_output,
        index=False,
    )

    pathway_coverage = pathway_coverage.merge(
        pathway_metadata[
            [
                "pathway",
                "category",
                "description",
                "color",
            ]
        ],
        on="pathway",
        how="left",
    )

    coverage_output = (
        OUTPUT_DIR
        / f"pediatric_AML_{analysis_name}_pathway_coverage.csv"
    )

    pathway_coverage.to_csv(
        coverage_output,
        index=False,
    )

    transition_rows = []

    for patient_id, patient_scores in analysis_scores.groupby(
        "patient_id",
        observed=True,
    ):
        diagnosis = patient_scores.loc[
            patient_scores["stage"]
            .eq("diagnosis")
        ].copy()

        relapse = patient_scores.loc[
            patient_scores["stage"]
            .eq("relapse")
        ].copy()

        if diagnosis.empty or relapse.empty:
            continue

        diagnosis = (
            diagnosis.sort_values(
                [
                    "day",
                    "sample_id",
                ]
            )
            .drop_duplicates(
                subset=["pathway"],
                keep="first",
            )
        )

        relapse = (
            relapse.sort_values(
                [
                    "day",
                    "sample_id",
                ]
            )
            .drop_duplicates(
                subset=["pathway"],
                keep="last",
            )
        )

        merged = diagnosis.merge(
            relapse,
            on="pathway",
            suffixes=(
                "_previous",
                "_current",
            ),
            how="inner",
        )

        for _, row in merged.iterrows():
            day_previous = float(
                row["day_previous"]
            )

            day_current = float(
                row["day_current"]
            )

            delta_days = (
                day_current
                - day_previous
            )

            delta_months = (
                delta_days
                / DAYS_PER_MONTH
            )

            delta_years = (
                delta_days
                / DAYS_PER_YEAR
            )

            activity_previous = float(
                row[
                    f"{VALUE_COLUMN}_previous"
                ]
            )

            activity_current = float(
                row[
                    f"{VALUE_COLUMN}_current"
                ]
            )

            bootstrap_se_previous = pd.to_numeric(
                row.get(
                    "bootstrap_se_previous",
                    np.nan,
                ),
                errors="coerce",
            )

            bootstrap_se_current = pd.to_numeric(
                row.get(
                    "bootstrap_se_current",
                    np.nan,
                ),
                errors="coerce",
            )

            activity_se_previous = pd.to_numeric(
                row.get(
                    "activity_se_previous",
                    np.nan,
                ),
                errors="coerce",
            )

            activity_se_current = pd.to_numeric(
                row.get(
                    "activity_se_current",
                    np.nan,
                ),
                errors="coerce",
            )

            se_previous = (
                bootstrap_se_previous
                if np.isfinite(
                    bootstrap_se_previous
                )
                else activity_se_previous
            )

            se_current = (
                bootstrap_se_current
                if np.isfinite(
                    bootstrap_se_current
                )
                else activity_se_current
            )

            if not np.isfinite(se_previous):
                se_previous = 0.0

            if not np.isfinite(se_current):
                se_current = 0.0

            transition_measurement_variance = (
                float(se_previous) ** 2
                + float(se_current) ** 2
            )

            transition_measurement_sd = (
                np.sqrt(
                    transition_measurement_variance
                )
            )

            pathway_displacement = (
                activity_current
                - activity_previous
            )

            eligible_for_modeling = bool(
                np.isfinite(
                    activity_previous
                )
                and np.isfinite(
                    activity_current
                )
                and np.isfinite(
                    delta_months
                )
                and delta_months > 0
                and np.isfinite(
                    transition_measurement_variance
                )
                and transition_measurement_variance >= 0
            )

            transition_rows.append(
                {
                    "patient_id": patient_id,
                    "sample_previous": row[
                        "sample_id_previous"
                    ],
                    "sample_current": row[
                        "sample_id_current"
                    ],
                    "day_previous": day_previous,
                    "day_current": day_current,
                    "delta_days": delta_days,
                    "delta_months": delta_months,
                    "delta_years": delta_years,
                    "stage_previous": row[
                        "stage_previous"
                    ],
                    "stage_current": row[
                        "stage_current"
                    ],
                    "n_cells_previous": int(
                        row["n_cells_previous"]
                    ),
                    "n_cells_current": int(
                        row["n_cells_current"]
                    ),
                    "pathway": row["pathway"],
                    "activity_previous": (
                        activity_previous
                    ),
                    "activity_current": (
                        activity_current
                    ),
                    "pathway_displacement": (
                        pathway_displacement
                    ),
                    "absolute_pathway_displacement": (
                        abs(
                            pathway_displacement
                        )
                    ),
                    "bootstrap_se_previous": (
                        bootstrap_se_previous
                    ),
                    "bootstrap_se_current": (
                        bootstrap_se_current
                    ),
                    "activity_se_previous": (
                        activity_se_previous
                    ),
                    "activity_se_current": (
                        activity_se_current
                    ),
                    "transition_measurement_variance": (
                        transition_measurement_variance
                    ),
                    "transition_measurement_sd": (
                        transition_measurement_sd
                    ),
                    "analysis_name": (
                        analysis_name
                    ),
                    "cohort": "pediatric_AML",
                    "compartment": "malignant",
                    "minimum_cell_threshold": (
                        threshold
                    ),
                    "value_column": VALUE_COLUMN,
                    "eligible_previous": True,
                    "eligible_current": True,
                    "eligible_positive_time": (
                        delta_months > 0
                    ),
                    "eligible_for_modeling": (
                        eligible_for_modeling
                    ),
                }
            )

    transitions = pd.DataFrame(
        transition_rows
    )

    if transitions.empty:
        raise RuntimeError(
            f"No matched transitions for {analysis_name}"
        )

    transitions = transitions.merge(
        pathway_metadata[
            [
                "pathway",
                "category",
                "description",
                "color",
            ]
        ],
        on="pathway",
        how="left",
    )

    transitions = transitions.sort_values(
        [
            "pathway",
            "patient_id",
        ]
    ).reset_index(drop=True)

    transition_output = (
        OUTPUT_DIR
        / f"pediatric_AML_{analysis_name}_pathway_transitions.csv"
    )

    transitions.to_csv(
        transition_output,
        index=False,
    )

    patient_support_rows = []

    for patient_id, group in eligible_support.groupby(
        "patient_id",
        observed=True,
    ):
        stages = set(
            group["stage"]
            .astype(str)
        )

        patient_support_rows.append(
            {
                "patient_id": patient_id,
                "n_samples": int(
                    group["sample_id"]
                    .nunique()
                ),
                "has_diagnosis": (
                    "diagnosis" in stages
                ),
                "has_relapse": (
                    "relapse" in stages
                ),
                "has_matched_dx_rel": (
                    "diagnosis" in stages
                    and "relapse" in stages
                ),
                "minimum_cell_threshold": (
                    threshold
                ),
                "analysis_name": (
                    analysis_name
                ),
            }
        )

    patient_support = pd.DataFrame(
        patient_support_rows
    )

    patient_support_output = (
        OUTPUT_DIR
        / f"pediatric_AML_{analysis_name}_patient_support.csv"
    )

    patient_support.to_csv(
        patient_support_output,
        index=False,
    )

    n_model_rows = int(
        transitions[
            "eligible_for_modeling"
        ].sum()
    )

    n_pathways = int(
        transitions["pathway"]
        .nunique()
    )

    n_pairs = int(
        transitions.loc[
            transitions[
                "eligible_for_modeling"
            ],
            "patient_id",
        ]
        .nunique()
    )

    expected_rows = (
        n_pairs
        * n_pathways
    )

    summary = {
        "analysis_name": analysis_name,
        "minimum_cell_threshold": threshold,
        "n_eligible_samples": int(
            len(eligible_sample_ids)
        ),
        "n_state_matrix_samples": int(
            state_matrix.shape[0]
        ),
        "n_retained_pathways": n_pathways,
        "n_matched_dx_rel_patients": n_pairs,
        "n_transition_rows": int(
            len(transitions)
        ),
        "n_model_eligible_rows": (
            n_model_rows
        ),
        "expected_complete_rows": (
            expected_rows
        ),
        "complete_patient_pathway_grid": (
            n_model_rows
            == expected_rows
        ),
        "state_matrix_file": str(
            state_output
        ),
        "transition_file": str(
            transition_output
        ),
        "coverage_file": str(
            coverage_output
        ),
        "patient_support_file": str(
            patient_support_output
        ),
    }

    print()
    print("-" * 80)
    print(analysis_name)
    print("-" * 80)
    print(
        f"Eligible samples:             "
        f"{summary['n_eligible_samples']}"
    )
    print(
        f"Matched DX→REL patients:      "
        f"{summary['n_matched_dx_rel_patients']}"
    )
    print(
        f"Retained pathways:            "
        f"{summary['n_retained_pathways']}"
    )
    print(
        f"Transition rows:              "
        f"{summary['n_transition_rows']}"
    )
    print(
        f"Model-eligible rows:          "
        f"{summary['n_model_eligible_rows']}"
    )
    print(
        f"Complete patient×pathway grid: "
        f"{summary['complete_patient_pathway_grid']}"
    )

    return summary


def main() -> None:
    validate_inputs()

    scores = pd.read_csv(
        SCORE_PATH
    )

    support = pd.read_csv(
        SUPPORT_PATH
    )

    pathway_metadata = pd.read_csv(
        PATHWAY_METADATA_PATH
    )

    required_score_columns = {
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "time_years",
        "stage",
        "pathway",
        VALUE_COLUMN,
        "bootstrap_se",
        "activity_se",
        "n_cells",
    }

    missing_score_columns = (
        required_score_columns
        .difference(
            scores.columns
        )
    )

    if missing_score_columns:
        sys.exit(
            "ERROR: Score table missing columns:\n"
            + ", ".join(
                sorted(
                    missing_score_columns
                )
            )
        )

    required_support_columns = {
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "time_years",
        "stage",
        "n_cells",
    }

    missing_support_columns = (
        required_support_columns
        .difference(
            support.columns
        )
    )

    if missing_support_columns:
        sys.exit(
            "ERROR: Support table missing columns:\n"
            + ", ".join(
                sorted(
                    missing_support_columns
                )
            )
        )

    summaries = []

    print("=" * 88)
    print("GSE235063 PEDIATRIC PATHWAY STATE-SPACE AND TRANSITION CONSTRUCTION")
    print("=" * 88)
    print(f"Score input:   {SCORE_PATH}")
    print(f"Support input: {SUPPORT_PATH}")
    print(f"Output:        {OUTPUT_DIR}")

    for analysis_name, threshold in ANALYSES.items():
        summary = build_analysis(
            scores=scores,
            support=support,
            pathway_metadata=(
                pathway_metadata
            ),
            analysis_name=analysis_name,
            threshold=threshold,
        )

        summaries.append(
            summary
        )

    summary_table = pd.DataFrame(
        summaries
    )

    summary_output = (
        OUTPUT_DIR
        / "GSE235063_pathway_transition_analysis_summary.csv"
    )

    summary_table.to_csv(
        summary_output,
        index=False,
    )

    manifest = {
        "dataset": "GSE235063",
        "cohort": "pediatric_AML",
        "value_column": VALUE_COLUMN,
        "time_unit_for_modeling": (
            "months"
        ),
        "days_per_month": (
            DAYS_PER_MONTH
        ),
        "measurement_variance": (
            "bootstrap_se_previous^2 + bootstrap_se_current^2; "
            "activity_se used as fallback"
        ),
        "analyses": summaries,
    }

    manifest_output = (
        OUTPUT_DIR
        / "GSE235063_pathway_transition_manifest.json"
    )

    with manifest_output.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            manifest,
            handle,
            indent=2,
        )

    print("\n" + "=" * 88)
    print("TRANSITION CONSTRUCTION COMPLETE")
    print("=" * 88)
    print(summary_table.to_string(index=False))
    print(f"\nSummary:  {summary_output}")
    print(f"Manifest: {manifest_output}")


if __name__ == "__main__":
    main()
