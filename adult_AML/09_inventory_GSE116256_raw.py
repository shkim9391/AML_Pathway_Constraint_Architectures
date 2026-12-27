"""
09_inventory_GSE116256_raw.py

Inventory extracted GSE116256 files, identify expression/annotation file pairs,
and generate a sample-level manifest for downstream adult AML analysis.

Expected project structure
--------------------------
/Molecular_Pathways_OU_Levy_Model/GSE116256/
└── GSE116256_Raw/
    ├── GSM..._AML...dem.txt
    ├── GSM..._AML...anno.txt
    └── ...

Outputs
-------
outputs/09_inventory/
├── GSE116256_file_inventory.csv
├── GSE116256_sample_manifest.csv
├── GSE116256_pairing_check.csv
└── GSE116256_longitudinal_support.csv

Run
---
python 09_inventory_GSE116256_raw.py
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model/GSE116256"
)

RAW_DIR = ROOT / "GSE116256_Raw"
OUT_DIR = ROOT / "outputs" / "09_inventory"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------

# Examples expected:
# GSMxxxxxx_AML328-D0.dem.txt
# GSMxxxxxx_AML328-D0.anno.txt
# GSMxxxxxx_BM1.dem.txt
#
# This regex captures:
#   AML328-D0
#   AML420B-D14
#   BM1
#   BM1-Healthy
SAMPLE_PATTERN = re.compile(
    r"(?P<sample>"
    r"(?:AML\d+[A-Za-z]?|BM\d+(?:-[A-Za-z0-9]+)?)"
    r"(?:-D(?P<day>\d+))?"
    r")",
    flags=re.IGNORECASE,
)


def strip_geo_prefix(filename: str) -> str:
    """Remove an optional GSM accession prefix from a filename."""
    return re.sub(r"^GSM\d+_", "", filename, flags=re.IGNORECASE)


def parse_sample_id(path: Path) -> tuple[str | None, int | None]:
    """
    Extract sample ID and day from a file name.

    Returns
    -------
    sample_id : str | None
        Example: AML328-D0
    day : int | None
        Example: 0
    """
    cleaned = strip_geo_prefix(path.name)
    match = SAMPLE_PATTERN.search(cleaned)

    if match is None:
        return None, None

    sample_id = match.group("sample")
    day_text = match.group("day")
    day = int(day_text) if day_text is not None else None

    return sample_id, day


def derive_patient_id(sample_id: str | None) -> str | None:
    """Remove the longitudinal day suffix from a sample ID."""
    if sample_id is None:
        return None
    return re.sub(r"-D\d+$", "", sample_id, flags=re.IGNORECASE)


def classify_file(path: Path) -> str:
    """
    Classify file type using the filename.

    Returns one of:
    - expression
    - annotation
    - nanopore
    - other
    """
    name = path.name.lower()

    if ".dem." in name or name.endswith(".dem.txt"):
        return "expression"

    if ".anno." in name or name.endswith(".anno.txt"):
        return "annotation"

    if "nanopore" in name:
        return "nanopore"

    return "other"


def infer_stage(day: float | int | None, is_aml: bool) -> str:
    """Assign a coarse stage label."""
    if not is_aml:
        return "reference"

    if pd.isna(day):
        return "unknown"

    if int(day) == 0:
        return "diagnosis"

    return "treatment"


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

if not RAW_DIR.exists():
    sys.exit(
        f"ERROR: Raw directory does not exist:\n{RAW_DIR}\n\n"
        "Please confirm that the extracted GSE116256 files are stored there."
    )


# ---------------------------------------------------------------------
# Build file inventory
# ---------------------------------------------------------------------

inventory_rows: list[dict] = []

for path in sorted(RAW_DIR.rglob("*")):
    if not path.is_file():
        continue

    sample_id, day = parse_sample_id(path)
    patient_id = derive_patient_id(sample_id)
    file_type = classify_file(path)

    inventory_rows.append(
        {
            "file_name": path.name,
            "file_path": str(path.resolve()),
            "relative_path": str(path.relative_to(RAW_DIR)),
            "file_type": file_type,
            "size_bytes": path.stat().st_size,
            "size_mb": round(path.stat().st_size / (1024**2), 4),
            "sample_id": sample_id,
            "patient_id": patient_id,
            "day": day,
            "is_aml": bool(
                patient_id is not None
                and patient_id.upper().startswith("AML")
            ),
        }
    )

inventory = pd.DataFrame(inventory_rows)

if inventory.empty:
    sys.exit(
        f"ERROR: No files were found under:\n{RAW_DIR}"
    )

inventory = inventory.sort_values(
    ["file_type", "patient_id", "day", "file_name"],
    na_position="last",
)

inventory_path = OUT_DIR / "GSE116256_file_inventory.csv"
inventory.to_csv(inventory_path, index=False)


# ---------------------------------------------------------------------
# Build expression/annotation pairing table
# ---------------------------------------------------------------------

expression = inventory.loc[
    (inventory["file_type"] == "expression")
    & inventory["sample_id"].notna()
].copy()

annotation = inventory.loc[
    (inventory["file_type"] == "annotation")
    & inventory["sample_id"].notna()
].copy()

expression = expression.rename(
    columns={
        "file_path": "expression_file",
        "size_mb": "expression_size_mb",
    }
)

annotation = annotation.rename(
    columns={
        "file_path": "annotation_file",
        "size_mb": "annotation_size_mb",
    }
)

expression_columns = [
    "sample_id",
    "patient_id",
    "day",
    "is_aml",
    "expression_file",
    "expression_size_mb",
]

annotation_columns = [
    "sample_id",
    "annotation_file",
    "annotation_size_mb",
]

manifest = expression[expression_columns].merge(
    annotation[annotation_columns],
    on="sample_id",
    how="outer",
)

# Recover metadata for annotation-only samples, if any.
manifest["patient_id"] = manifest["patient_id"].fillna(
    manifest["sample_id"].map(derive_patient_id)
)

manifest["day"] = manifest["day"].fillna(
    manifest["sample_id"].map(
        lambda x: parse_sample_id(Path(str(x)))[1]
        if pd.notna(x)
        else None
    )
)

manifest["is_aml"] = manifest["patient_id"].fillna("").str.upper().str.startswith(
    "AML"
)

manifest["time_months"] = manifest["day"] / 30.4375
manifest["time_years"] = manifest["day"] / 365.25

manifest["stage"] = [
    infer_stage(day, is_aml)
    for day, is_aml in zip(
        manifest["day"],
        manifest["is_aml"],
    )
]

manifest["has_expression"] = manifest["expression_file"].notna()
manifest["has_annotation"] = manifest["annotation_file"].notna()

manifest["pair_complete"] = (
    manifest["has_expression"]
    & manifest["has_annotation"]
)

manifest["pair_status"] = "complete"
manifest.loc[
    manifest["has_expression"] & ~manifest["has_annotation"],
    "pair_status",
] = "missing_annotation"

manifest.loc[
    ~manifest["has_expression"] & manifest["has_annotation"],
    "pair_status",
] = "missing_expression"

manifest.loc[
    ~manifest["has_expression"] & ~manifest["has_annotation"],
    "pair_status",
] = "missing_both"

manifest = manifest.sort_values(
    ["is_aml", "patient_id", "day", "sample_id"],
    ascending=[False, True, True, True],
    na_position="last",
)

manifest_path = OUT_DIR / "GSE116256_sample_manifest.csv"
manifest.to_csv(manifest_path, index=False)


# ---------------------------------------------------------------------
# Pairing check
# ---------------------------------------------------------------------

pairing_columns = [
    "sample_id",
    "patient_id",
    "day",
    "stage",
    "is_aml",
    "has_expression",
    "has_annotation",
    "pair_complete",
    "pair_status",
    "expression_file",
    "annotation_file",
]

pairing_check = manifest[pairing_columns].copy()

pairing_path = OUT_DIR / "GSE116256_pairing_check.csv"
pairing_check.to_csv(pairing_path, index=False)


# ---------------------------------------------------------------------
# Longitudinal support summary
# ---------------------------------------------------------------------

aml_manifest = manifest.loc[
    manifest["is_aml"] & manifest["pair_complete"]
].copy()

longitudinal_support = (
    aml_manifest.groupby("patient_id", observed=True)
    .agg(
        n_samples=("sample_id", "nunique"),
        n_timepoints=("day", "nunique"),
        first_day=("day", "min"),
        last_day=("day", "max"),
    )
    .reset_index()
)

if not longitudinal_support.empty:
    longitudinal_support["followup_days"] = (
        longitudinal_support["last_day"]
        - longitudinal_support["first_day"]
    )

    longitudinal_support["followup_months"] = (
        longitudinal_support["followup_days"] / 30.4375
    )

    longitudinal_support["has_2plus_timepoints"] = (
        longitudinal_support["n_timepoints"] >= 2
    )

    longitudinal_support["has_3plus_timepoints"] = (
        longitudinal_support["n_timepoints"] >= 3
    )

    longitudinal_support = longitudinal_support.sort_values(
        ["n_timepoints", "patient_id"],
        ascending=[False, True],
    )

support_path = OUT_DIR / "GSE116256_longitudinal_support.csv"
longitudinal_support.to_csv(support_path, index=False)


# ---------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------

n_files = len(inventory)
n_expression = int((inventory["file_type"] == "expression").sum())
n_annotation = int((inventory["file_type"] == "annotation").sum())
n_other = int((inventory["file_type"] == "other").sum())
n_complete = int(manifest["pair_complete"].sum())
n_samples = len(manifest)
n_aml_samples = int(
    (manifest["is_aml"] & manifest["pair_complete"]).sum()
)
n_aml_patients = int(
    manifest.loc[
        manifest["is_aml"] & manifest["pair_complete"],
        "patient_id",
    ].nunique()
)

print("=" * 72)
print("GSE116256 RAW FILE INVENTORY")
print("=" * 72)
print(f"Raw directory:       {RAW_DIR}")
print(f"Total files:         {n_files}")
print(f"Expression files:    {n_expression}")
print(f"Annotation files:    {n_annotation}")
print(f"Other files:         {n_other}")
print(f"Detected samples:    {n_samples}")
print(f"Complete pairs:      {n_complete}")
print(f"Adult AML samples:   {n_aml_samples}")
print(f"Adult AML patients:  {n_aml_patients}")
print()

incomplete = manifest.loc[~manifest["pair_complete"]]

if incomplete.empty:
    print("Pairing check: all detected samples have expression and annotation files.")
else:
    print("WARNING: incomplete expression/annotation pairs were detected:")
    print(
        incomplete[
            [
                "sample_id",
                "patient_id",
                "pair_status",
            ]
        ].to_string(index=False)
    )

print()
print("Adult AML sample manifest:")
if aml_manifest.empty:
    print("No complete adult AML samples were detected.")
else:
    print(
        aml_manifest[
            [
                "sample_id",
                "patient_id",
                "day",
                "time_months",
                "stage",
            ]
        ].to_string(index=False)
    )

print()
print("Longitudinal patient support:")
if longitudinal_support.empty:
    print("No longitudinal adult AML patients were detected.")
else:
    print(longitudinal_support.to_string(index=False))

print()
print("Saved outputs:")
print(f"  {inventory_path}")
print(f"  {manifest_path}")
print(f"  {pairing_path}")
print(f"  {support_path}")
print("=" * 72)
