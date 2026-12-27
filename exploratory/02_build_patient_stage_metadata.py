"""
02_build_patient_stage_metadata.py

Build a patient–sample–stage manifest for:

- GSE235063
- GSE235923

The script groups flat-directory 10x files by filename prefix, validates
matrix/barcode/gene dimensions, assigns patient and clinical stage, and
summarizes longitudinal completeness.

Inputs
------
<PROJECT_ROOT>/GSE235063/GSE235063_RAW
<PROJECT_ROOT>/GSE235923/GSE235923_RAW

Outputs
-------
<PROJECT_ROOT>/metadata/

    patient_sample_stage_manifest.csv
    preferred_processed_manifest.csv
    longitudinal_patient_summary.csv
    longitudinal_transition_manifest.csv
    bundle_validation_issues.csv
    metadata_column_inventory.csv
    manifest_report.md

Run
---
/Molecular_Pathways_OU_Levy_Model
python 02_build_patient_stage_metadata.py
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys

from collections import Counter
from pathlib import Path
from typing import Any, Optional

import pandas as pd


DEFAULT_PROJECT_ROOT = Path(
    "/Molecular_Pathways_OU_Levy_Model"
)

DATASET_PATHS = {
    "GSE235063": Path("GSE235063/GSE235063_RAW"),
    "GSE235923": Path("GSE235923/GSE235923_RAW"),
}

STAGE_ORDER = {
    "diagnosis": 0,
    "end_of_induction": 1,
    "remission": 2,
    "relapse": 3,
    "unknown": 99,
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build longitudinal patient-stage manifests."
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
    )

    return parser.parse_args()


def open_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(
            path,
            mode="rt",
            encoding="utf-8",
            errors="replace",
        )

    return path.open(
        mode="r",
        encoding="utf-8",
        errors="replace",
    )


def read_mtx_dimensions(
    path: Optional[Path],
) -> tuple[Optional[int], Optional[int], Optional[int], str]:
    """
    Return Matrix Market dimensions:

    n_rows, n_columns, n_nonzero, status
    """
    if path is None:
        return None, None, None, "missing"

    if not path.exists():
        return None, None, None, "missing"

    try:
        with open_text(path) as handle:
            header = handle.readline().strip()

            if not header.startswith("%%MatrixMarket"):
                return None, None, None, "invalid_header"

            for line in handle:
                line = line.strip()

                if not line or line.startswith("%"):
                    continue

                fields = line.split()

                if len(fields) < 3:
                    return None, None, None, "invalid_dimensions"

                return (
                    int(fields[0]),
                    int(fields[1]),
                    int(fields[2]),
                    "success",
                )

        return None, None, None, "dimensions_not_found"

    except Exception as exc:
        return None, None, None, f"failed: {exc}"


def count_lines(path: Optional[Path]) -> Optional[int]:
    if path is None or not path.exists():
        return None

    try:
        with open_text(path) as handle:
            return sum(1 for _ in handle)
    except Exception:
        return None


def normalize_file_value(path: Optional[Path]) -> str:
    return str(path) if path is not None else ""


def parse_gse235063_filename(
    path: Path,
) -> Optional[dict[str, str]]:
    """
    Example:
    GSM7494257_AML16_DX_processed_matrix.mtx.gz
    GSM7494259_AML16_REM_processed_metadata.tsv.gz
    """
    pattern = re.compile(
        r"^(?P<gsm>GSM\d+)_"
        r"(?P<patient>AML\d+)_"
        r"(?P<stage>DX|REM|REL)_"
        r"(?P<processing>processed|raw)_"
        r"(?P<component>barcodes|genes|matrix|metadata)"
        r"(?P<extension>\.tsv|\.mtx)"
        r"(?P<gzip>\.gz)?$",
        flags=re.IGNORECASE,
    )

    match = pattern.match(path.name)

    if not match:
        return None

    values = match.groupdict()
    stage_code = values["stage"].upper()

    stage_map = {
        "DX": "diagnosis",
        "REM": "remission",
        "REL": "relapse",
    }

    component = values["component"].lower()

    return {
        "dataset": "GSE235063",
        "gsm": values["gsm"].upper(),
        "patient_id": values["patient"].upper(),
        "stage_code": stage_code,
        "clinical_stage": stage_map[stage_code],
        "processing": values["processing"].lower(),
        "component": component,
        "sample_label": (
            f"{values['patient'].upper()}_{stage_code}"
        ),
        "bundle_id": (
            f"{values['gsm'].upper()}_"
            f"{values['patient'].upper()}_"
            f"{stage_code}_"
            f"{values['processing'].lower()}"
        ),
        "path": str(path),
    }


def parse_gse235923_filename(
    path: Path,
) -> Optional[dict[str, str]]:
    """
    Examples:
    GSM7511998_Sample1D_matrix.mtx.gz
    GSM7512005_Sample5R_features.tsv.gz
    GSM7512023_Sample18Dx_barcodes.tsv.gz
    """
    pattern = re.compile(
        r"^(?P<gsm>GSM\d+)_"
        r"Sample(?P<patient>\d+)"
        r"(?P<stage>Dx|D|E|R)_"
        r"(?P<component>barcodes|features|matrix)"
        r"(?P<extension>\.tsv|\.mtx)"
        r"(?P<gzip>\.gz)?$",
        flags=re.IGNORECASE,
    )

    match = pattern.match(path.name)

    if not match:
        return None

    values = match.groupdict()
    raw_stage = values["stage"]

    if raw_stage.lower() == "dx":
        stage_code = "DX"
        clinical_stage = "diagnosis"
    elif raw_stage.upper() == "D":
        stage_code = "D"
        clinical_stage = "diagnosis"
    elif raw_stage.upper() == "E":
        stage_code = "E"
        clinical_stage = "end_of_induction"
    elif raw_stage.upper() == "R":
        stage_code = "R"
        clinical_stage = "relapse"
    else:
        stage_code = raw_stage.upper()
        clinical_stage = "unknown"

    patient_id = f"Sample{int(values['patient'])}"

    return {
        "dataset": "GSE235923",
        "gsm": values["gsm"].upper(),
        "patient_id": patient_id,
        "stage_code": stage_code,
        "clinical_stage": clinical_stage,
        "processing": "filtered_unspecified",
        "component": values["component"].lower(),
        "sample_label": f"{patient_id}_{stage_code}",
        "bundle_id": (
            f"{values['gsm'].upper()}_"
            f"{patient_id}_"
            f"{stage_code}"
        ),
        "path": str(path),
    }


def parse_all_files(
    project_root: Path,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    parsed_rows: list[dict[str, str]] = []
    unparsed_rows: list[dict[str, str]] = []

    for dataset, relative_path in DATASET_PATHS.items():
        root = project_root / relative_path

        if not root.exists():
            raise FileNotFoundError(
                f"Missing dataset directory: {root}"
            )

        for path in sorted(root.iterdir()):
            if not path.is_file():
                continue

            if dataset == "GSE235063":
                parsed = parse_gse235063_filename(path)
            else:
                parsed = parse_gse235923_filename(path)

            if parsed is None:
                unparsed_rows.append(
                    {
                        "dataset": dataset,
                        "filename": path.name,
                        "path": str(path),
                    }
                )
            else:
                parsed_rows.append(parsed)

    return pd.DataFrame(parsed_rows), unparsed_rows


def build_bundle_manifest(
    parsed_df: pd.DataFrame,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    for bundle_id, group in parsed_df.groupby(
        "bundle_id",
        sort=True,
    ):
        first = group.iloc[0]

        component_paths = {
            row["component"]: Path(row["path"])
            for _, row in group.iterrows()
        }

        matrix_path = component_paths.get("matrix")
        barcode_path = component_paths.get("barcodes")
        gene_path = (
            component_paths.get("genes")
            or component_paths.get("features")
        )
        metadata_path = component_paths.get("metadata")

        n_matrix_rows, n_matrix_columns, n_nonzero, mtx_status = (
            read_mtx_dimensions(matrix_path)
        )

        n_barcodes = count_lines(barcode_path)
        n_genes = count_lines(gene_path)

        gene_dimension_match = (
            n_matrix_rows == n_genes
            if n_matrix_rows is not None and n_genes is not None
            else None
        )

        barcode_dimension_match = (
            n_matrix_columns == n_barcodes
            if n_matrix_columns is not None
            and n_barcodes is not None
            else None
        )

        required_complete = all(
            item is not None
            for item in [
                matrix_path,
                barcode_path,
                gene_path,
            ]
        )

        valid_dimensions = (
            gene_dimension_match is True
            and barcode_dimension_match is True
        )

        records.append(
            {
                "dataset": first["dataset"],
                "bundle_id": bundle_id,
                "gsm": first["gsm"],
                "patient_id": first["patient_id"],
                "sample_label": first["sample_label"],
                "stage_code": first["stage_code"],
                "clinical_stage": first["clinical_stage"],
                "stage_order": STAGE_ORDER.get(
                    first["clinical_stage"],
                    99,
                ),
                "processing": first["processing"],
                "matrix_path": normalize_file_value(matrix_path),
                "barcodes_path": normalize_file_value(barcode_path),
                "genes_or_features_path": normalize_file_value(
                    gene_path
                ),
                "metadata_path": normalize_file_value(metadata_path),
                "matrix_rows_genes": n_matrix_rows,
                "matrix_columns_cells": n_matrix_columns,
                "matrix_nonzero_entries": n_nonzero,
                "barcode_count": n_barcodes,
                "gene_or_feature_count": n_genes,
                "matrix_read_status": mtx_status,
                "complete_10x_bundle": required_complete,
                "gene_dimension_match": gene_dimension_match,
                "barcode_dimension_match": barcode_dimension_match,
                "valid_bundle": (
                    required_complete
                    and mtx_status == "success"
                    and valid_dimensions
                ),
            }
        )

    manifest = pd.DataFrame(records)

    return manifest.sort_values(
        [
            "dataset",
            "patient_id",
            "stage_order",
            "processing",
            "gsm",
        ],
        kind="stable",
    ).reset_index(drop=True)


def select_preferred_manifest(
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prefer processed data for GSE235063.

    GSE235923 contains one filtered/unspecified bundle per sample.
    """
    preferred = manifest.loc[
        (
            (manifest["dataset"] == "GSE235063")
            & (manifest["processing"] == "processed")
        )
        |
        (manifest["dataset"] == "GSE235923")
    ].copy()

    preferred["analysis_priority"] = "primary"

    preferred.loc[
        ~preferred["valid_bundle"],
        "analysis_priority",
    ] = "review"

    return preferred.reset_index(drop=True)


def build_patient_summary(
    preferred: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for (dataset, patient_id), group in preferred.groupby(
        ["dataset", "patient_id"],
        sort=True,
    ):
        stages = sorted(
            set(group["clinical_stage"]),
            key=lambda stage: STAGE_ORDER.get(stage, 99),
        )

        stage_set = set(stages)

        has_diagnosis = "diagnosis" in stage_set
        has_eoi = "end_of_induction" in stage_set
        has_remission = "remission" in stage_set
        has_relapse = "relapse" in stage_set

        if has_diagnosis and has_remission and has_relapse:
            longitudinal_class = (
                "diagnosis_remission_relapse"
            )
        elif has_diagnosis and has_eoi and has_relapse:
            longitudinal_class = (
                "diagnosis_end_of_induction_relapse"
            )
        elif has_diagnosis and has_relapse:
            longitudinal_class = "diagnosis_relapse"
        elif has_diagnosis and has_remission:
            longitudinal_class = "diagnosis_remission"
        elif has_diagnosis and has_eoi:
            longitudinal_class = (
                "diagnosis_end_of_induction"
            )
        elif has_remission and has_relapse:
            longitudinal_class = "remission_relapse"
        elif has_eoi and has_relapse:
            longitudinal_class = (
                "end_of_induction_relapse"
            )
        else:
            longitudinal_class = "single_or_other"

        rows.append(
            {
                "dataset": dataset,
                "patient_id": patient_id,
                "n_samples": len(group),
                "n_unique_stages": len(stage_set),
                "stages": ";".join(stages),
                "gsm_accessions": ";".join(
                    group.sort_values("stage_order")[
                        "gsm"
                    ].astype(str)
                ),
                "has_diagnosis": has_diagnosis,
                "has_end_of_induction": has_eoi,
                "has_remission": has_remission,
                "has_relapse": has_relapse,
                "longitudinal_class": longitudinal_class,
                "complete_three_stage_series": (
                    longitudinal_class
                    in {
                        "diagnosis_remission_relapse",
                        "diagnosis_end_of_induction_relapse",
                    }
                ),
                "all_bundles_valid": bool(
                    group["valid_bundle"].all()
                ),
                "total_cells_across_samples": int(
                    group["matrix_columns_cells"]
                    .fillna(0)
                    .sum()
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["dataset", "patient_id"],
        kind="stable",
    )


def build_transition_manifest(
    preferred: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for (dataset, patient_id), group in preferred.groupby(
        ["dataset", "patient_id"],
        sort=True,
    ):
        ordered = group.sort_values(
            ["stage_order", "gsm"],
            kind="stable",
        ).reset_index(drop=True)

        if len(ordered) < 2:
            continue

        for index in range(len(ordered) - 1):
            source = ordered.iloc[index]
            target = ordered.iloc[index + 1]

            rows.append(
                {
                    "dataset": dataset,
                    "patient_id": patient_id,
                    "transition_id": (
                        f"{dataset}_{patient_id}_"
                        f"{source['clinical_stage']}_to_"
                        f"{target['clinical_stage']}"
                    ),
                    "source_gsm": source["gsm"],
                    "source_stage": source["clinical_stage"],
                    "source_bundle_id": source["bundle_id"],
                    "source_cells": source[
                        "matrix_columns_cells"
                    ],
                    "target_gsm": target["gsm"],
                    "target_stage": target["clinical_stage"],
                    "target_bundle_id": target["bundle_id"],
                    "target_cells": target[
                        "matrix_columns_cells"
                    ],
                    "transition_type": (
                        f"{source['clinical_stage']}_to_"
                        f"{target['clinical_stage']}"
                    ),
                    "source_valid": source["valid_bundle"],
                    "target_valid": target["valid_bundle"],
                    "transition_usable": bool(
                        source["valid_bundle"]
                        and target["valid_bundle"]
                    ),
                }
            )

    return pd.DataFrame(rows)


def inspect_metadata_columns(
    preferred: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    metadata_subset = preferred.loc[
        preferred["metadata_path"].fillna("").ne("")
    ]

    for _, sample in metadata_subset.iterrows():
        path = Path(sample["metadata_path"])

        try:
            preview = pd.read_csv(
                path,
                sep="\t",
                compression="infer",
                nrows=5,
                low_memory=False,
            )

            rows.append(
                {
                    "dataset": sample["dataset"],
                    "gsm": sample["gsm"],
                    "patient_id": sample["patient_id"],
                    "clinical_stage": sample["clinical_stage"],
                    "metadata_path": str(path),
                    "n_columns": len(preview.columns),
                    "columns": ";".join(
                        str(column)
                        for column in preview.columns
                    ),
                    "preview_rows": len(preview),
                    "read_status": "success",
                    "error": "",
                }
            )

        except Exception as exc:
            rows.append(
                {
                    "dataset": sample["dataset"],
                    "gsm": sample["gsm"],
                    "patient_id": sample["patient_id"],
                    "clinical_stage": sample["clinical_stage"],
                    "metadata_path": str(path),
                    "n_columns": None,
                    "columns": "",
                    "preview_rows": 0,
                    "read_status": "failed",
                    "error": str(exc),
                }
            )

    return pd.DataFrame(rows)


def write_report(
    path: Path,
    manifest: pd.DataFrame,
    preferred: pd.DataFrame,
    patient_summary: pd.DataFrame,
    transitions: pd.DataFrame,
    issues: pd.DataFrame,
    unparsed_rows: list[dict[str, str]],
) -> None:
    lines: list[str] = []

    lines.append("# Patient–Sample–Stage Manifest Report")
    lines.append("")

    lines.append("## Bundle summary")
    lines.append("")

    bundle_summary = (
        manifest.groupby(
            ["dataset", "processing"],
            as_index=False,
        )
        .agg(
            n_bundles=("bundle_id", "count"),
            valid_bundles=("valid_bundle", "sum"),
            total_cells=("matrix_columns_cells", "sum"),
        )
    )

    lines.append(bundle_summary.to_markdown(index=False))
    lines.append("")

    lines.append("## Preferred analytical manifest")
    lines.append("")

    preferred_summary = (
        preferred.groupby(
            ["dataset", "clinical_stage"],
            as_index=False,
        )
        .agg(
            n_samples=("bundle_id", "count"),
            n_patients=("patient_id", "nunique"),
            total_cells=("matrix_columns_cells", "sum"),
            valid_bundles=("valid_bundle", "sum"),
        )
        .sort_values(
            ["dataset", "clinical_stage"]
        )
    )

    lines.append(preferred_summary.to_markdown(index=False))
    lines.append("")

    lines.append("## Longitudinal patient classes")
    lines.append("")

    class_summary = (
        patient_summary.groupby(
            ["dataset", "longitudinal_class"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "n_patients"})
    )

    lines.append(class_summary.to_markdown(index=False))
    lines.append("")

    lines.append("## Transition counts")
    lines.append("")

    if transitions.empty:
        lines.append("No longitudinal transitions were identified.")
    else:
        transition_summary = (
            transitions.groupby(
                ["dataset", "transition_type"],
                as_index=False,
            )
            .agg(
                n_transitions=("transition_id", "count"),
                usable_transitions=(
                    "transition_usable",
                    "sum",
                ),
            )
        )

        lines.append(
            transition_summary.to_markdown(index=False)
        )

    lines.append("")
    lines.append("## Validation issues")
    lines.append("")

    if issues.empty:
        lines.append("No bundle validation issues were detected.")
    else:
        lines.append(
            issues[
                [
                    "dataset",
                    "bundle_id",
                    "complete_10x_bundle",
                    "matrix_read_status",
                    "gene_dimension_match",
                    "barcode_dimension_match",
                ]
            ].to_markdown(index=False)
        )

    lines.append("")
    lines.append("## Unparsed files")
    lines.append("")

    if not unparsed_rows:
        lines.append("All files matched expected naming rules.")
    else:
        unparsed_df = pd.DataFrame(unparsed_rows)
        lines.append(
            unparsed_df.head(100).to_markdown(index=False)
        )

    lines.append("")
    lines.append("## Analysis recommendation")
    lines.append("")
    lines.append(
        "- Use the GSE235063 `processed` bundles for initial "
        "single-cell analysis."
    )
    lines.append(
        "- Retain GSE235063 raw bundles as optional inputs for "
        "independent ambient-RNA and cell-calling workflows."
    )
    lines.append(
        "- Use all valid GSE235923 bundles, with D/Dx interpreted "
        "as diagnosis, E as end of induction, and R as relapse."
    )
    lines.append(
        "- Confirm stage mappings against publication and GEO "
        "metadata before final statistical analysis."
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_arguments()
    project_root = args.project_root.expanduser().resolve()

    output_dir = project_root / "metadata"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    parsed_df, unparsed_rows = parse_all_files(
        project_root
    )

    if parsed_df.empty:
        print(
            "ERROR: No files matched the expected naming patterns.",
            file=sys.stderr,
        )
        return 1

    manifest = build_bundle_manifest(parsed_df)
    preferred = select_preferred_manifest(manifest)
    patient_summary = build_patient_summary(preferred)
    transitions = build_transition_manifest(preferred)
    metadata_columns = inspect_metadata_columns(preferred)

    issues = manifest.loc[
        ~manifest["valid_bundle"]
    ].copy()

    manifest.to_csv(
        output_dir / "patient_sample_stage_manifest.csv",
        index=False,
    )

    preferred.to_csv(
        output_dir / "preferred_processed_manifest.csv",
        index=False,
    )

    patient_summary.to_csv(
        output_dir / "longitudinal_patient_summary.csv",
        index=False,
    )

    transitions.to_csv(
        output_dir / "longitudinal_transition_manifest.csv",
        index=False,
    )

    issues.to_csv(
        output_dir / "bundle_validation_issues.csv",
        index=False,
    )

    metadata_columns.to_csv(
        output_dir / "metadata_column_inventory.csv",
        index=False,
    )

    pd.DataFrame(unparsed_rows).to_csv(
        output_dir / "unparsed_files.csv",
        index=False,
    )

    write_report(
        path=output_dir / "manifest_report.md",
        manifest=manifest,
        preferred=preferred,
        patient_summary=patient_summary,
        transitions=transitions,
        issues=issues,
        unparsed_rows=unparsed_rows,
    )

    print("\nBundle summary:")
    print(
        manifest.groupby(
            ["dataset", "processing"]
        ).agg(
            n_bundles=("bundle_id", "count"),
            valid_bundles=("valid_bundle", "sum"),
            total_cells=("matrix_columns_cells", "sum"),
        )
    )

    print("\nPreferred stage summary:")
    print(
        preferred.groupby(
            ["dataset", "clinical_stage"]
        ).agg(
            n_samples=("bundle_id", "count"),
            n_patients=("patient_id", "nunique"),
            total_cells=("matrix_columns_cells", "sum"),
        )
    )

    print("\nLongitudinal classes:")
    print(
        patient_summary.groupby(
            ["dataset", "longitudinal_class"]
        ).size()
    )

    print(
        "\nSaved:",
        output_dir / "manifest_report.md",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
