"""
14_build_GSE116256_pathway_transitions.py

Build pathway-level longitudinal transition tables for GSE116256 adult AML.

Primary analysis:
    malignant_ge10

Sensitivity analyses:
    malignant_ge20
    primitive_ge10
    primitive_ge20
    all_cells

The script merges:
- pathway state-space sample eligibility from Script 13
- sample-level pathway activity and uncertainty from Script 12
- consecutive retained sample transitions from Script 13

For each pathway transition, it reports:
- previous and current pathway activity
- irregular time interval
- sample cell counts
- activity standard errors
- bootstrap standard errors
- combined transition measurement variance
- observed pathway displacement
- transition eligibility and analysis labels

Inputs
------
outputs/12_pathway_scores/
outputs/13_pathway_state_space/

Outputs
-------
outputs/14_pathway_transitions/
├── adult_AML_malignant_ge10_pathway_transitions.csv
├── adult_AML_malignant_ge20_pathway_transitions.csv
├── adult_AML_primitive_ge10_pathway_transitions.csv
├── adult_AML_primitive_ge20_pathway_transitions.csv
├── adult_AML_all_cells_pathway_transitions.csv
├── GSE116256_pathway_transition_analysis_summary.csv
└── GSE116256_pathway_transition_manifest.csv

Run
---
conda activate molecular_bayes
python 14_build_GSE116256_pathway_transitions.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model"
)

ROOT = PROJECT_ROOT / "GSE116256"
SCORE_DIR = ROOT / "outputs" / "12_pathway_scores"
STATE_DIR = ROOT / "outputs" / "13_pathway_state_space"
OUT_DIR = ROOT / "outputs" / "14_pathway_transitions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_SETS = {
    "malignant_ge10": {
        "score_file": SCORE_DIR / "GSE116256_malignant_sample_pathway_scores.csv",
        "transition_support_file": STATE_DIR / "adult_AML_malignant_ge10_transition_support.csv",
        "compartment": "malignant",
        "minimum_cells": 10,
        "analysis_role": "primary",
    },
    "malignant_ge20": {
        "score_file": SCORE_DIR / "GSE116256_malignant_sample_pathway_scores.csv",
        "transition_support_file": STATE_DIR / "adult_AML_malignant_ge20_transition_support.csv",
        "compartment": "malignant",
        "minimum_cells": 20,
        "analysis_role": "high_confidence_sensitivity",
    },
    "primitive_ge10": {
        "score_file": SCORE_DIR / "GSE116256_primitive_sample_pathway_scores.csv",
        "transition_support_file": STATE_DIR / "adult_AML_primitive_ge10_transition_support.csv",
        "compartment": "primitive",
        "minimum_cells": 10,
        "analysis_role": "primitive_sensitivity",
    },
    "primitive_ge20": {
        "score_file": SCORE_DIR / "GSE116256_primitive_sample_pathway_scores.csv",
        "transition_support_file": STATE_DIR / "adult_AML_primitive_ge20_transition_support.csv",
        "compartment": "primitive",
        "minimum_cells": 20,
        "analysis_role": "primitive_high_confidence",
    },
    "all_cells": {
        "score_file": SCORE_DIR / "GSE116256_all_cells_sample_pathway_scores.csv",
        "transition_support_file": STATE_DIR / "adult_AML_all_cells_transition_support.csv",
        "compartment": "all_cells",
        "minimum_cells": 0,
        "analysis_role": "ecological",
    },
}

VALUE_COLUMN = "activity_z_diagnosis"
FALLBACK_VALUE_COLUMN = "mean_activity"

UNCERTAINTY_COLUMNS = [
    "activity_se",
    "bootstrap_se",
    "bootstrap_ci_lower",
    "bootstrap_ci_upper",
    "bootstrap_ci_width",
]


def select_value_column(df: pd.DataFrame) -> str:
    if VALUE_COLUMN in df.columns and df[VALUE_COLUMN].notna().any():
        return VALUE_COLUMN
    return FALLBACK_VALUE_COLUMN


def choose_uncertainty(row: pd.Series) -> float:
    candidates = []
    for column in ["bootstrap_se", "activity_se"]:
        if column in row.index:
            value = pd.to_numeric(row[column], errors="coerce")
            if pd.notna(value) and value >= 0:
                candidates.append(float(value))
    if candidates:
        return max(candidates)
    return np.nan


def build_analysis_transition_table(
    analysis_name: str,
    settings: dict,
) -> tuple[pd.DataFrame, dict]:
    score_path = settings["score_file"]
    support_path = settings["transition_support_file"]

    if not score_path.exists():
        raise FileNotFoundError(f"Missing score file: {score_path}")

    if not support_path.exists():
        raise FileNotFoundError(f"Missing transition support file: {support_path}")

    scores = pd.read_csv(score_path)
    support = pd.read_csv(support_path)

    if support.empty:
        return pd.DataFrame(), {
            "analysis_name": analysis_name,
            "status": "no_transitions",
            "n_transitions": 0,
        }

    required_score = {
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "stage",
        "pathway",
        "mean_activity",
        "n_cells",
    }

    missing = required_score.difference(scores.columns)
    if missing:
        raise ValueError(
            f"{analysis_name}: missing score columns: "
            + ", ".join(sorted(missing))
        )

    value_column = select_value_column(scores)

    keep_columns = [
        "patient_id",
        "sample_id",
        "day",
        "time_months",
        "stage",
        "pathway",
        "n_cells",
        "mean_activity",
        "median_activity",
        value_column,
    ]

    for column in UNCERTAINTY_COLUMNS:
        if column in scores.columns and column not in keep_columns:
            keep_columns.append(column)

    sample_scores = scores[keep_columns].copy()

    previous = sample_scores.rename(
        columns={
            "sample_id": "sample_previous",
            "day": "day_previous_score",
            "time_months": "time_months_previous",
            "stage": "stage_previous_score",
            "n_cells": "n_cells_previous_score",
            "mean_activity": "mean_activity_previous",
            "median_activity": "median_activity_previous",
            value_column: "activity_previous",
            "activity_se": "activity_se_previous",
            "bootstrap_se": "bootstrap_se_previous",
            "bootstrap_ci_lower": "bootstrap_ci_lower_previous",
            "bootstrap_ci_upper": "bootstrap_ci_upper_previous",
            "bootstrap_ci_width": "bootstrap_ci_width_previous",
        }
    )

    current = sample_scores.rename(
        columns={
            "sample_id": "sample_current",
            "day": "day_current_score",
            "time_months": "time_months_current",
            "stage": "stage_current_score",
            "n_cells": "n_cells_current_score",
            "mean_activity": "mean_activity_current",
            "median_activity": "median_activity_current",
            value_column: "activity_current",
            "activity_se": "activity_se_current",
            "bootstrap_se": "bootstrap_se_current",
            "bootstrap_ci_lower": "bootstrap_ci_lower_current",
            "bootstrap_ci_upper": "bootstrap_ci_upper_current",
            "bootstrap_ci_width": "bootstrap_ci_width_current",
        }
    )

    merged = support.merge(
        previous,
        on=["patient_id", "sample_previous"],
        how="left",
    )

    merged = merged.merge(
        current,
        on=["patient_id", "sample_current", "pathway"],
        how="left",
    )

    # After the first merge, pathway is introduced by previous scores.
    if "pathway" not in merged.columns:
        raise RuntimeError(f"{analysis_name}: pathway merge failed.")

    merged["analysis_name"] = analysis_name
    merged["analysis_role"] = settings["analysis_role"]
    merged["compartment"] = settings["compartment"]
    merged["minimum_cells"] = settings["minimum_cells"]
    merged["value_column"] = value_column

    # Use support-table counts when available, otherwise score-table counts.
    if "n_cells_previous" not in merged.columns:
        merged["n_cells_previous"] = merged.get(
            "n_cells_previous_score",
            np.nan,
        )

    if "n_cells_current" not in merged.columns:
        merged["n_cells_current"] = merged.get(
            "n_cells_current_score",
            np.nan,
        )

    if "n_cells_previous_score" in merged.columns:
        merged["n_cells_previous"] = merged["n_cells_previous"].fillna(
            merged["n_cells_previous_score"]
        )

    if "n_cells_current_score" in merged.columns:
        merged["n_cells_current"] = merged["n_cells_current"].fillna(
            merged["n_cells_current_score"]
        )

    merged["observed_change"] = (
        merged["activity_current"]
        - merged["activity_previous"]
    )

    merged["absolute_change"] = np.abs(
        merged["observed_change"]
    )

    merged["midpoint_activity"] = (
        merged["activity_previous"]
        + merged["activity_current"]
    ) / 2.0

    def row_uncertainty(row: pd.Series, suffix: str) -> float:
        values = []
        for prefix in ["bootstrap_se", "activity_se"]:
            column = f"{prefix}_{suffix}"
            if column in row.index:
                value = pd.to_numeric(row[column], errors="coerce")
                if pd.notna(value) and value >= 0:
                    values.append(float(value))
        return max(values) if values else np.nan

    merged["measurement_se_previous"] = merged.apply(
        lambda row: row_uncertainty(row, "previous"),
        axis=1,
    )

    merged["measurement_se_current"] = merged.apply(
        lambda row: row_uncertainty(row, "current"),
        axis=1,
    )

    finite_measurement = pd.concat(
        [
            merged["measurement_se_previous"],
            merged["measurement_se_current"],
        ],
        ignore_index=True,
    )

    finite_measurement = finite_measurement[
        np.isfinite(finite_measurement)
        & (finite_measurement >= 0)
    ]

    fallback_se = (
        float(finite_measurement.median())
        if len(finite_measurement)
        else 0.05
    )

    merged["measurement_se_previous"] = (
        merged["measurement_se_previous"]
        .fillna(fallback_se)
    )

    merged["measurement_se_current"] = (
        merged["measurement_se_current"]
        .fillna(fallback_se)
    )

    merged["transition_measurement_variance"] = (
        merged["measurement_se_previous"] ** 2
        + merged["measurement_se_current"] ** 2
    )

    merged["transition_measurement_se"] = np.sqrt(
        merged["transition_measurement_variance"]
    )

    merged["valid_activity_pair"] = (
        merged["activity_previous"].notna()
        & merged["activity_current"].notna()
    )

    merged["valid_time_interval"] = (
        merged["delta_months"].notna()
        & (merged["delta_months"] > 0)
    )

    merged["eligible_for_modeling"] = (
        merged["valid_activity_pair"]
        & merged["valid_time_interval"]
    )

    merged = merged.sort_values(
        ["pathway", "patient_id", "day_previous", "day_current"]
    )

    summary = {
        "analysis_name": analysis_name,
        "status": "complete",
        "analysis_role": settings["analysis_role"],
        "compartment": settings["compartment"],
        "minimum_cells": settings["minimum_cells"],
        "value_column": value_column,
        "n_rows": len(merged),
        "n_model_eligible_rows": int(
            merged["eligible_for_modeling"].sum()
        ),
        "n_pathways": int(merged["pathway"].nunique()),
        "n_patients": int(merged["patient_id"].nunique()),
        "n_sample_transitions": int(
            support[
                ["patient_id", "sample_previous", "sample_current"]
            ].drop_duplicates().shape[0]
        ),
        "median_delta_months": float(
            merged.loc[
                merged["eligible_for_modeling"],
                "delta_months",
            ].median()
        ),
        "median_transition_measurement_se": float(
            merged.loc[
                merged["eligible_for_modeling"],
                "transition_measurement_se",
            ].median()
        ),
    }

    return merged, summary


print("=" * 76)
print("GSE116256 PATHWAY TRANSITION CONSTRUCTION")
print("=" * 76)

summary_rows = []
manifest_rows = []

for analysis_name, settings in ANALYSIS_SETS.items():
    print()
    print("-" * 76)
    print(f"Building: {analysis_name}")

    try:
        table, summary = build_analysis_transition_table(
            analysis_name,
            settings,
        )
    except Exception as exc:
        warnings.warn(f"{analysis_name} failed: {exc}")
        summary_rows.append(
            {
                "analysis_name": analysis_name,
                "status": "failed",
                "error": str(exc),
            }
        )
        continue

    output_path = (
        OUT_DIR
        / f"adult_AML_{analysis_name}_pathway_transitions.csv"
    )

    table.to_csv(output_path, index=False)
    summary["output_file"] = str(output_path)
    summary_rows.append(summary)

    manifest_rows.append(
        {
            "analysis_name": analysis_name,
            "file_name": output_path.name,
            "file_path": str(output_path.resolve()),
            "size_mb": round(
                output_path.stat().st_size / 1024**2,
                4,
            ),
        }
    )

    print(
        f"Rows: {summary.get('n_rows', 0)} | "
        f"Eligible: {summary.get('n_model_eligible_rows', 0)} | "
        f"Pathways: {summary.get('n_pathways', 0)}"
    )

summary_table = pd.DataFrame(summary_rows)

summary_path = (
    OUT_DIR
    / "GSE116256_pathway_transition_analysis_summary.csv"
)

summary_table.to_csv(summary_path, index=False)

manifest = pd.DataFrame(manifest_rows)

manifest_path = (
    OUT_DIR
    / "GSE116256_pathway_transition_manifest.csv"
)

manifest.to_csv(manifest_path, index=False)

print()
print("=" * 76)
print("PATHWAY TRANSITION CONSTRUCTION COMPLETE")
print("=" * 76)

display_columns = [
    column
    for column in [
        "analysis_name",
        "status",
        "n_model_eligible_rows",
        "n_pathways",
        "n_patients",
        "n_sample_transitions",
        "median_delta_months",
        "median_transition_measurement_se",
    ]
    if column in summary_table.columns
]

print(summary_table[display_columns].to_string(index=False))
print()
print(f"Saved summary:  {summary_path}")
print(f"Saved manifest: {manifest_path}")
print("=" * 76)
