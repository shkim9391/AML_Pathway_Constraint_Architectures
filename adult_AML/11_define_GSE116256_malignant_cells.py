"""
11_define_GSE116256_malignant_cells.py

Corrected malignant-cell annotation workflow for GSE116256.

Published annotation fields used
--------------------------------
PredictionRefined:
    malignant
    normal
    unclear

CellType:
    Published AML and normal hematopoietic cell-state labels.

This script uses:
- PredictionRefined for malignant / non_malignant / unknown status.
- CellType for primitive / differentiated / other malignant state classes.

Input
-----
outputs/10_anndata/GSE116256_adult_AML_counts_qc.h5ad

Outputs
-------
outputs/11_malignant_cells/
├── GSE116256_adult_AML_malignant_annotated.h5ad
├── GSE116256_malignant_label_audit.csv
├── GSE116256_celltype_state_mapping_audit.csv
├── GSE116256_malignant_cell_summary_by_sample.csv
├── GSE116256_malignant_cell_summary_by_patient.csv
├── GSE116256_malignant_fraction_by_sample.csv
└── GSE116256_unknown_label_review.csv

Run
---
conda activate molecular_bayes
python 11_define_GSE116256_malignant_cells.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import scanpy as sc


ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model/GSE116256"
)

INPUT_H5AD = (
    ROOT
    / "outputs"
    / "10_anndata"
    / "GSE116256_adult_AML_counts_qc.h5ad"
)

OUT_DIR = ROOT / "outputs" / "11_malignant_cells"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Explicit published annotation columns
# ---------------------------------------------------------------------

MALIGNANCY_COLUMN = "PredictionRefined"
CELLTYPE_COLUMN = "CellType"


# Primitive malignant states.
PRIMITIVE_CELLTYPE_TERMS = (
    "hsc-like",
    "prog-like",
    "gmp-like",
)

# Differentiated malignant states.
DIFFERENTIATED_CELLTYPE_TERMS = (
    "promono-like",
    "mono-like",
    "c-mono-like",
)

# Cycling malignant states can be retained as a separate subclass.
CYCLING_COLUMN = "CyclingBinary"


def normalize(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


if not INPUT_H5AD.exists():
    sys.exit(
        f"ERROR: Input file was not found:\n{INPUT_H5AD}\n"
        "Run Script 10 first."
    )

print("=" * 72)
print("LOADING GSE116256 ADULT AML ANNDATA")
print("=" * 72)

adata = sc.read_h5ad(INPUT_H5AD)

print(f"Loaded {adata.n_obs:,} cells and {adata.n_vars:,} genes.")

required = {MALIGNANCY_COLUMN, CELLTYPE_COLUMN}
missing = required.difference(adata.obs.columns)

if missing:
    sys.exit(
        "ERROR: Required published annotation columns are missing:\n"
        + ", ".join(sorted(missing))
        + "\n\nAvailable columns:\n"
        + "\n".join(map(str, adata.obs.columns))
    )


# ---------------------------------------------------------------------
# Malignancy status from PredictionRefined
# ---------------------------------------------------------------------

prediction = (
    adata.obs[MALIGNANCY_COLUMN]
    .astype(str)
    .str.strip()
    .str.lower()
)

status = pd.Series(
    "unknown",
    index=adata.obs_names,
    dtype="object",
)

status.loc[prediction.eq("malignant")] = "malignant"
status.loc[prediction.eq("normal")] = "non_malignant"
status.loc[prediction.eq("unclear")] = "unknown"

unexpected_prediction = ~prediction.isin(
    {"malignant", "normal", "unclear"}
)

if unexpected_prediction.any():
    warnings.warn(
        "Unexpected PredictionRefined values were found and mapped to unknown: "
        + ", ".join(
            sorted(prediction.loc[unexpected_prediction].unique())
        )
    )


# ---------------------------------------------------------------------
# AML state class from CellType, conditional on malignancy
# ---------------------------------------------------------------------

celltype = (
    adata.obs[CELLTYPE_COLUMN]
    .astype(str)
    .str.strip()
)

celltype_lower = celltype.str.lower()

state_class = pd.Series(
    "unknown",
    index=adata.obs_names,
    dtype="object",
)

state_class.loc[status.eq("non_malignant")] = "non_malignant"

primitive = (
    status.eq("malignant")
    & celltype_lower.apply(
        lambda x: contains_any(x, PRIMITIVE_CELLTYPE_TERMS)
    )
)

differentiated = (
    status.eq("malignant")
    & celltype_lower.apply(
        lambda x: contains_any(x, DIFFERENTIATED_CELLTYPE_TERMS)
    )
)

other_malignant = (
    status.eq("malignant")
    & ~primitive
    & ~differentiated
)

state_class.loc[primitive] = "primitive"
state_class.loc[differentiated] = "differentiated"
state_class.loc[other_malignant] = "other_malignant"


# ---------------------------------------------------------------------
# Cycling status
# ---------------------------------------------------------------------

if CYCLING_COLUMN in adata.obs.columns:
    cycling_text = (
        adata.obs[CYCLING_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    is_cycling = cycling_text.isin(
        {"yes", "true", "1", "cycling"}
    )
else:
    is_cycling = pd.Series(
        False,
        index=adata.obs_names,
    )


# ---------------------------------------------------------------------
# Store standardized fields
# ---------------------------------------------------------------------

adata.obs["malignant_annotation_source"] = MALIGNANCY_COLUMN
adata.obs["cell_state_annotation_source"] = CELLTYPE_COLUMN

adata.obs["published_malignant_label"] = (
    adata.obs[MALIGNANCY_COLUMN].astype(str).to_numpy()
)

adata.obs["published_celltype_label"] = (
    adata.obs[CELLTYPE_COLUMN].astype(str).to_numpy()
)

adata.obs["malignant_status"] = pd.Categorical(
    status,
    categories=[
        "malignant",
        "non_malignant",
        "unknown",
    ],
)

adata.obs["malignant_state_class"] = pd.Categorical(
    state_class,
    categories=[
        "primitive",
        "differentiated",
        "other_malignant",
        "non_malignant",
        "unknown",
    ],
)

adata.obs["is_malignant"] = status.eq("malignant").to_numpy()
adata.obs["is_non_malignant"] = status.eq("non_malignant").to_numpy()
adata.obs["is_unknown_malignancy"] = status.eq("unknown").to_numpy()

adata.obs["is_primitive_malignant"] = (
    state_class.eq("primitive").to_numpy()
)

adata.obs["is_differentiated_malignant"] = (
    state_class.eq("differentiated").to_numpy()
)

adata.obs["is_other_malignant"] = (
    state_class.eq("other_malignant").to_numpy()
)

adata.obs["is_cycling"] = is_cycling.to_numpy()

adata.obs["is_cycling_malignant"] = (
    status.eq("malignant")
    & is_cycling
).to_numpy()


# ---------------------------------------------------------------------
# Audit tables
# ---------------------------------------------------------------------

label_audit = (
    adata.obs.groupby(
        [
            "published_malignant_label",
            "malignant_status",
        ],
        observed=True,
    )
    .size()
    .rename("n_cells")
    .reset_index()
    .sort_values("n_cells", ascending=False)
)

label_audit["source_column"] = MALIGNANCY_COLUMN
label_audit["fraction_of_all_cells"] = (
    label_audit["n_cells"] / adata.n_obs
)

label_audit = label_audit[
    [
        "source_column",
        "published_malignant_label",
        "malignant_status",
        "n_cells",
        "fraction_of_all_cells",
    ]
]

label_audit_path = (
    OUT_DIR / "GSE116256_malignant_label_audit.csv"
)

label_audit.to_csv(label_audit_path, index=False)


state_mapping_audit = (
    adata.obs.groupby(
        [
            "published_malignant_label",
            "published_celltype_label",
            "malignant_status",
            "malignant_state_class",
        ],
        observed=True,
    )
    .size()
    .rename("n_cells")
    .reset_index()
    .sort_values("n_cells", ascending=False)
)

state_mapping_audit["is_primitive_mapping"] = (
    state_mapping_audit["malignant_state_class"]
    .astype(str)
    .eq("primitive")
)

state_mapping_audit["is_differentiated_mapping"] = (
    state_mapping_audit["malignant_state_class"]
    .astype(str)
    .eq("differentiated")
)

state_mapping_path = (
    OUT_DIR / "GSE116256_celltype_state_mapping_audit.csv"
)

state_mapping_audit.to_csv(
    state_mapping_path,
    index=False,
)


# ---------------------------------------------------------------------
# Sample-level summaries
# ---------------------------------------------------------------------

group_cols = [
    "patient_id",
    "sample_id",
    "day",
    "time_months",
    "stage",
]

sample_summary = (
    adata.obs.groupby(
        group_cols
        + [
            "malignant_status",
            "malignant_state_class",
        ],
        observed=True,
    )
    .size()
    .rename("n_cells")
    .reset_index()
    .sort_values(
        [
            "patient_id",
            "day",
            "malignant_status",
            "malignant_state_class",
        ]
    )
)

sample_summary_path = (
    OUT_DIR
    / "GSE116256_malignant_cell_summary_by_sample.csv"
)

sample_summary.to_csv(
    sample_summary_path,
    index=False,
)


patient_summary = (
    adata.obs.groupby(
        [
            "patient_id",
            "malignant_status",
            "malignant_state_class",
        ],
        observed=True,
    )
    .size()
    .rename("n_cells")
    .reset_index()
    .sort_values(
        [
            "patient_id",
            "malignant_status",
            "malignant_state_class",
        ]
    )
)

patient_summary_path = (
    OUT_DIR
    / "GSE116256_malignant_cell_summary_by_patient.csv"
)

patient_summary.to_csv(
    patient_summary_path,
    index=False,
)


# ---------------------------------------------------------------------
# Fractions by sample
# ---------------------------------------------------------------------

sample_totals = (
    adata.obs.groupby(
        group_cols,
        observed=True,
    )
    .size()
    .rename("n_total_cells")
    .reset_index()
)

def count_flag(flag: str, output_name: str) -> pd.DataFrame:
    return (
        adata.obs.loc[
            adata.obs[flag].astype(bool)
        ]
        .groupby(
            group_cols,
            observed=True,
        )
        .size()
        .rename(output_name)
        .reset_index()
    )


fraction_table = sample_totals.copy()

flag_outputs = [
    ("is_malignant", "n_malignant_cells"),
    ("is_non_malignant", "n_non_malignant_cells"),
    ("is_unknown_malignancy", "n_unknown_cells"),
    ("is_primitive_malignant", "n_primitive_malignant_cells"),
    ("is_differentiated_malignant", "n_differentiated_malignant_cells"),
    ("is_other_malignant", "n_other_malignant_cells"),
    ("is_cycling_malignant", "n_cycling_malignant_cells"),
]

for flag, output_name in flag_outputs:
    fraction_table = fraction_table.merge(
        count_flag(flag, output_name),
        on=group_cols,
        how="left",
    )

count_columns = [
    output_name
    for _, output_name in flag_outputs
]

fraction_table[count_columns] = (
    fraction_table[count_columns]
    .fillna(0)
    .astype(int)
)

fraction_table["malignant_fraction"] = (
    fraction_table["n_malignant_cells"]
    / fraction_table["n_total_cells"]
)

fraction_table["non_malignant_fraction"] = (
    fraction_table["n_non_malignant_cells"]
    / fraction_table["n_total_cells"]
)

fraction_table["unknown_fraction"] = (
    fraction_table["n_unknown_cells"]
    / fraction_table["n_total_cells"]
)

fraction_table["primitive_fraction_all_cells"] = (
    fraction_table["n_primitive_malignant_cells"]
    / fraction_table["n_total_cells"]
)

fraction_table["primitive_fraction_within_malignant"] = np.where(
    fraction_table["n_malignant_cells"] > 0,
    fraction_table["n_primitive_malignant_cells"]
    / fraction_table["n_malignant_cells"],
    np.nan,
)

fraction_table["differentiated_fraction_within_malignant"] = np.where(
    fraction_table["n_malignant_cells"] > 0,
    fraction_table["n_differentiated_malignant_cells"]
    / fraction_table["n_malignant_cells"],
    np.nan,
)

fraction_table["cycling_fraction_within_malignant"] = np.where(
    fraction_table["n_malignant_cells"] > 0,
    fraction_table["n_cycling_malignant_cells"]
    / fraction_table["n_malignant_cells"],
    np.nan,
)

fraction_table = fraction_table.sort_values(
    ["patient_id", "day", "sample_id"]
)

fraction_path = (
    OUT_DIR / "GSE116256_malignant_fraction_by_sample.csv"
)

fraction_table.to_csv(
    fraction_path,
    index=False,
)


# ---------------------------------------------------------------------
# Unknown-label review
# ---------------------------------------------------------------------

unknown_review = (
    adata.obs.loc[
        adata.obs["is_unknown_malignancy"],
        group_cols
        + [
            "published_malignant_label",
            "published_celltype_label",
        ],
    ]
    .groupby(
        group_cols
        + [
            "published_malignant_label",
            "published_celltype_label",
        ],
        observed=True,
    )
    .size()
    .rename("n_cells")
    .reset_index()
    .sort_values("n_cells", ascending=False)
)

unknown_path = (
    OUT_DIR / "GSE116256_unknown_label_review.csv"
)

unknown_review.to_csv(
    unknown_path,
    index=False,
)


# ---------------------------------------------------------------------
# Save AnnData
# ---------------------------------------------------------------------

n_malignant = int(adata.obs["is_malignant"].sum())
n_non_malignant = int(adata.obs["is_non_malignant"].sum())
n_unknown = int(adata.obs["is_unknown_malignancy"].sum())
n_primitive = int(adata.obs["is_primitive_malignant"].sum())
n_differentiated = int(
    adata.obs["is_differentiated_malignant"].sum()
)
n_other_malignant = int(
    adata.obs["is_other_malignant"].sum()
)
n_cycling_malignant = int(
    adata.obs["is_cycling_malignant"].sum()
)

adata.uns["malignant_annotation"] = {
    "malignancy_source_column": MALIGNANCY_COLUMN,
    "celltype_source_column": CELLTYPE_COLUMN,
    "cycling_source_column": (
        CYCLING_COLUMN
        if CYCLING_COLUMN in adata.obs.columns
        else "not_available"
    ),
    "primitive_celltype_terms": list(
        PRIMITIVE_CELLTYPE_TERMS
    ),
    "differentiated_celltype_terms": list(
        DIFFERENTIATED_CELLTYPE_TERMS
    ),
    "n_malignant_cells": n_malignant,
    "n_non_malignant_cells": n_non_malignant,
    "n_unknown_cells": n_unknown,
    "n_primitive_malignant_cells": n_primitive,
    "n_differentiated_malignant_cells": n_differentiated,
    "n_other_malignant_cells": n_other_malignant,
    "n_cycling_malignant_cells": n_cycling_malignant,
}

output_h5ad = (
    OUT_DIR
    / "GSE116256_adult_AML_malignant_annotated.h5ad"
)

adata.write_h5ad(
    output_h5ad,
    compression="gzip",
)


# ---------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------

print()
print("=" * 72)
print("GSE116256 MALIGNANT-CELL ANNOTATION COMPLETE")
print("=" * 72)
print(f"Malignancy source:            {MALIGNANCY_COLUMN}")
print(f"Cell-state source:            {CELLTYPE_COLUMN}")
print(f"Total cells:                  {adata.n_obs:,}")
print(f"Malignant cells:              {n_malignant:,}")
print(f"Nonmalignant cells:           {n_non_malignant:,}")
print(f"Unknown/unclear cells:        {n_unknown:,}")
print(f"Primitive malignant cells:    {n_primitive:,}")
print(f"Differentiated malignant:     {n_differentiated:,}")
print(f"Other malignant cells:        {n_other_malignant:,}")
print(f"Cycling malignant cells:      {n_cycling_malignant:,}")
print()
print(f"Malignant fraction:           {n_malignant / adata.n_obs:.3f}")
print(f"Unknown fraction:             {n_unknown / adata.n_obs:.3f}")
print()
print("Published malignancy mapping:")
print(label_audit.to_string(index=False))
print()
print("Sample-level malignant fractions:")
print(
    fraction_table[
        [
            "patient_id",
            "sample_id",
            "day",
            "n_total_cells",
            "n_malignant_cells",
            "n_non_malignant_cells",
            "n_unknown_cells",
            "n_primitive_malignant_cells",
            "malignant_fraction",
            "primitive_fraction_within_malignant",
        ]
    ].to_string(index=False)
)
print()
print("Saved outputs:")
print(f"  {output_h5ad}")
print(f"  {label_audit_path}")
print(f"  {state_mapping_path}")
print(f"  {sample_summary_path}")
print(f"  {patient_summary_path}")
print(f"  {fraction_path}")
print(f"  {unknown_path}")
print("=" * 72)
