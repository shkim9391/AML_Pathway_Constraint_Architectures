"""
27_compare_pediatric_adult_harmonized_results.py

Compare harmonized pathway-level reduced pooled OU-versus-Brownian results
between pediatric AML (GSE235063) and adult AML (GSE116256).

Scope
-----
This common-denominator comparison is deliberately restricted to:

1. Nominal OU/Brownian/uncertain class frequencies.
2. Within-cohort pathway ranks based on:
       delta ELPD = ELPD_OU - ELPD_Brownian
3. Shared OU-like, Brownian-like, uncertain, and discordant signals.
4. Diagnostic reliability as a qualifier.
5. Rank correlation and cross-cohort rank shifts.

It does not directly compare OU parameter magnitudes between cohorts.

Clinical interpretation
-----------------------
The pediatric analysis may represent diagnosis-to-relapse transitions,
whereas GSE116256 adult endpoints are treatment-associated follow-up samples
and are not documented relapse samples.

Accordingly, this is a harmonized sensitivity analysis rather than a direct
adult diagnosis-to-relapse replication.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(
    "Molecular_Pathways_OU_Levy_Model"
)

PEDIATRIC_DIR = BASE_DIR / "GSE235063"
ADULT_DIR = BASE_DIR / "GSE116256"

PEDIATRIC_RESULTS_FILE = (
    PEDIATRIC_DIR
    / "outputs"
    / "20_GSE235063_reduced_OU_vs_Brownian"
    / "malignant_ge20"
    / "pediatric_AML_malignant_ge20_pathway_constraint_spectrum.csv"
)

ADULT_RESULTS_FILE = (
    ADULT_DIR
    / "outputs"
    / "26_reduced_OU_vs_Brownian"
    / "GSE116256_reduced_OU_vs_Brownian_results_malignant_ge10.csv"
)

ADULT_DIAGNOSTICS_FILE = (
    ADULT_DIR
    / "outputs"
    / "26_reduced_OU_vs_Brownian"
    / "GSE116256_reduced_OU_vs_Brownian_diagnostics_malignant_ge10.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "cross_cohort"
    / "27_pediatric_adult_harmonized_comparison"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_COMBINED = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_pathway_comparison.csv"
)

OUTPUT_CLASS_FREQUENCIES = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_class_frequencies.csv"
)

OUTPUT_SHARED_SIGNALS = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_shared_signals.csv"
)

OUTPUT_RANK_SHIFTS = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_rank_shifts.csv"
)

OUTPUT_DIAGNOSTIC_SUMMARY = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_diagnostic_summary.csv"
)

OUTPUT_SUMMARY_METRICS = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_summary_metrics.csv"
)

OUTPUT_WORKBOOK = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_comparison.xlsx"
)

OUTPUT_SCATTER = (
    OUTPUT_DIR
    / "pediatric_adult_delta_elpd_rank_scatter.png"
)

OUTPUT_CLASS_FIGURE = (
    OUTPUT_DIR
    / "pediatric_adult_model_class_frequencies.png"
)

OUTPUT_RUN_CONFIG = (
    OUTPUT_DIR
    / "pediatric_adult_harmonized_comparison_config.json"
)

EXPECTED_N_PATHWAYS = 59

PEDIATRIC_MALIGNANT_THRESHOLD = 20
ADULT_MALIGNANT_THRESHOLD = 10

STRICT_THRESHOLD_HARMONIZATION = (
    PEDIATRIC_MALIGNANT_THRESHOLD
    == ADULT_MALIGNANT_THRESHOLD
)

# A pathway is in the top shared-signal set when it falls within this
# fraction of the OU-ranked list in both cohorts.
TOP_RANK_FRACTION = 0.25

# Diagnostic thresholds are intentionally retained as qualifiers.
MAX_ACCEPTABLE_RHAT = 1.01
MIN_ACCEPTABLE_ESS_BULK = 100
MIN_ACCEPTABLE_ESS_TAIL = 100
MAX_STRICT_PARETO_K = 0.70
MAX_CAUTION_PARETO_K = 1.00
MAX_ACCEPTABLE_DIVERGENCES = 0


# ---------------------------------------------------------------------
# Column aliases
# ---------------------------------------------------------------------

RESULT_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "pathway": (
        "pathway",
        "pathway_name",
        "module",
        "pathway_id",
    ),
    "delta_elpd": (
        "delta_elpd_ou_minus_brownian",
        "delta_elpd_OU_minus_BM",
        "delta_elpd",
        "delta_loo",
        "elpd_difference",
        "ou_minus_brownian_elpd",
        "delta_elpd_loo",
        "elpd_ou_minus_brownian",
    ),
    "delta_se": (
        "delta_elpd_se",
        "delta_elpd_approx_se",
        "se_delta_elpd",
        "delta_se",
        "elpd_difference_se",
    ),
    "evidence_class": (
        "evidence_class",
        "model_class",
        "classification",
        "preferred_class",
        "support_class",
    ),
    "preferred_model": (
        "preferred_model_by_sign",
        "preferred_model",
        "best_model",
    ),
    "ou_elpd": (
        "ou_elpd_loo",
        "loo_ou",
        "elpd_loo_ou",
        "ou_elpd",
    ),
    "brownian_elpd": (
        "brownian_elpd_loo",
        "loo_brownian",
        "elpd_loo_brownian",
        "brownian_elpd",
    ),
    "ou_max_pareto_k": (
        "ou_max_pareto_k",
        "pareto_k_ou_max",
        "max_pareto_k_ou",
    ),
    "brownian_max_pareto_k": (
        "brownian_max_pareto_k",
        "pareto_k_bm_max",
        "max_pareto_k_brownian",
    ),
    "ou_loo_warning": (
        "ou_loo_warning",
        "loo_warning_ou",
    ),
    "brownian_loo_warning": (
        "brownian_loo_warning",
        "loo_warning_brownian",
    ),
}

DIAGNOSTIC_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "pathway": (
        "pathway",
        "pathway_name",
        "module",
    ),
    "model": (
        "model",
        "model_name",
    ),
    "divergences": (
        "divergences",
        "n_divergences",
    ),
    "max_rhat": (
        "max_rhat",
        "rhat_max",
    ),
    "min_ess_bulk": (
        "min_ess_bulk",
        "ess_bulk_min",
    ),
    "min_ess_tail": (
        "min_ess_tail",
        "ess_tail_min",
    ),
    "max_pareto_k": (
        "max_pareto_k",
        "pareto_k_max",
    ),
    "loo_warning": (
        "loo_warning",
        "psis_warning",
    ),
}


# ---------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------

def discover_single_file(
    root: Path,
    patterns: Iterable[str],
    description: str,
    required: bool = True,
) -> Path | None:
    """
    Find exactly one matching file.

    The function stops when multiple candidates are found so that an
    inappropriate pediatric analysis is never selected silently.
    """

    candidates: set[Path] = set()

    for pattern in patterns:
        candidates.update(
            path
            for path in root.rglob(pattern)
            if path.is_file()
        )

    ordered = sorted(candidates)

    if len(ordered) == 1:
        return ordered[0]

    if len(ordered) == 0:
        if required:
            raise FileNotFoundError(
                f"No {description} was found below:\n{root}\n\n"
                f"Search patterns:\n{list(patterns)}"
            )

        return None

    candidate_text = "\n".join(
        f"  {path}"
        for path in ordered
    )

    raise RuntimeError(
        f"Multiple candidate {description} files were found:\n"
        f"{candidate_text}\n\n"
        "Set the corresponding path explicitly in the configuration "
        "section of Script 27."
    )


def resolve_pediatric_results_file() -> Path:
    """Resolve the pediatric reduced-model result file."""

    if PEDIATRIC_RESULTS_FILE is not None:
        if not PEDIATRIC_RESULTS_FILE.exists():
            raise FileNotFoundError(
                "Configured pediatric results file does not exist:\n"
                f"{PEDIATRIC_RESULTS_FILE}"
            )

        return PEDIATRIC_RESULTS_FILE

    patterns = (
        "*reduced*OU*Brownian*results*.csv",
        "*reduced*ou*brownian*results*.csv",
        "*harmonized*OU*Brownian*results*.csv",
        "*harmonized*ou*brownian*results*.csv",
    )

    discovered = discover_single_file(
        root=PEDIATRIC_DIR / "outputs",
        patterns=patterns,
        description="pediatric reduced OU-versus-Brownian result",
        required=True,
    )

    assert discovered is not None
    return discovered


# ---------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------

def find_column(
    columns: Iterable[str],
    aliases: Iterable[str],
    required: bool = True,
) -> str | None:
    """Resolve a column using exact and case-insensitive matching."""

    columns = [str(column) for column in columns]
    exact = set(columns)
    lower_lookup = {
        column.lower(): column
        for column in columns
    }

    for alias in aliases:
        if alias in exact:
            return alias

        if alias.lower() in lower_lookup:
            return lower_lookup[alias.lower()]

    if required:
        raise KeyError(
            "Could not identify a required column.\n"
            f"Aliases: {list(aliases)}\n"
            f"Available columns: {columns}"
        )

    return None


def clean_string_series(
    series: pd.Series,
) -> pd.Series:
    """Convert values to stripped nullable strings."""

    output = series.astype("string").str.strip()

    return output.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA,
            "<NA>": pd.NA,
        }
    )


def normalize_pathway_name(
    pathway: object,
) -> str:
    """
    Normalize pathway identifiers without changing their biological meaning.

    Examples:
        PATHWAY__NFKB_SIGNALING -> NFKB_SIGNALING
        pathway__nfkb signaling -> NFKB_SIGNALING
    """

    text = str(pathway).strip()

    text = re.sub(
        r"^PATHWAY__",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        text,
    )

    text = re.sub(
        r"_+",
        "_",
        text,
    ).strip("_")

    return text.upper()


def normalize_boolean(
    series: pd.Series,
) -> pd.Series:
    """Normalize common Boolean encodings."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    if pd.api.types.is_numeric_dtype(series):
        return (
            pd.to_numeric(series, errors="coerce")
            .fillna(0)
            .ne(0)
        )

    text = clean_string_series(series).str.lower()

    return text.isin(
        {
            "true",
            "t",
            "yes",
            "y",
            "1",
        }
    )


def normalize_model_class(
    values: pd.Series,
    delta_elpd: pd.Series,
    delta_se: pd.Series,
) -> pd.Series:
    """
    Standardize model-class labels.

    When a source class is absent or unrecognized, apply the common
    one-standard-error rule:
        OU-supported       if delta ELPD > delta SE
        Brownian-supported if delta ELPD < -delta SE
        uncertain          otherwise
    """

    text = clean_string_series(values).str.lower()

    normalized = pd.Series(
        pd.NA,
        index=values.index,
        dtype="string",
    )

    ou_mask = text.str.contains(
        r"(?:^|[^a-z])ou(?:[^a-z]|$)|ornstein",
        regex=True,
        na=False,
    )

    brownian_mask = text.str.contains(
        r"brownian|bm_supported|diffusion",
        regex=True,
        na=False,
    )

    uncertain_mask = text.str.contains(
        r"uncertain|indistinguishable|ambiguous|tie|equivocal",
        regex=True,
        na=False,
    )

    normalized.loc[ou_mask] = "OU_supported"
    normalized.loc[brownian_mask] = "Brownian_supported"
    normalized.loc[uncertain_mask] = "uncertain"

    unresolved = normalized.isna()

    normalized.loc[
        unresolved
        & delta_elpd.gt(delta_se)
    ] = "OU_supported"

    normalized.loc[
        unresolved
        & delta_elpd.lt(-delta_se)
    ] = "Brownian_supported"

    normalized.loc[
        normalized.isna()
    ] = "uncertain"

    return normalized


# ---------------------------------------------------------------------
# Results preparation
# ---------------------------------------------------------------------

def standardize_results(
    raw: pd.DataFrame,
    cohort: str,
) -> pd.DataFrame:
    """Standardize a cohort's pathway-level comparison results."""

    pathway_column = find_column(
        raw.columns,
        RESULT_COLUMN_ALIASES["pathway"],
    )

    delta_column = find_column(
        raw.columns,
        RESULT_COLUMN_ALIASES["delta_elpd"],
    )

    delta_se_column = find_column(
        raw.columns,
        RESULT_COLUMN_ALIASES["delta_se"],
        required=False,
    )

    class_column = find_column(
        raw.columns,
        RESULT_COLUMN_ALIASES["evidence_class"],
        required=False,
    )

    preferred_column = find_column(
        raw.columns,
        RESULT_COLUMN_ALIASES["preferred_model"],
        required=False,
    )

    output = pd.DataFrame(
        {
            "pathway_original":
                clean_string_series(raw[pathway_column]),
            "pathway":
                raw[pathway_column].map(normalize_pathway_name),
            "delta_elpd":
                pd.to_numeric(
                    raw[delta_column],
                    errors="coerce",
                ),
        }
    )

    if delta_se_column is not None:
        output["delta_elpd_se"] = pd.to_numeric(
            raw[delta_se_column],
            errors="coerce",
        )
    else:
        output["delta_elpd_se"] = np.nan

    if class_column is not None:
        source_class = raw[class_column]
    elif preferred_column is not None:
        source_class = raw[preferred_column]
    else:
        source_class = pd.Series(
            pd.NA,
            index=raw.index,
            dtype="string",
        )

    # A missing SE cannot support a one-SE class assignment. Preserve the
    # source class when present; otherwise use sign only as a last resort.
    fallback_se = output["delta_elpd_se"].copy()

    fallback_se = fallback_se.where(
        fallback_se.notna(),
        other=np.inf,
    )

    output["nominal_evidence_class"] = normalize_model_class(
        source_class,
        delta_elpd=output["delta_elpd"],
        delta_se=fallback_se,
    )

    for canonical_name in (
        "ou_elpd",
        "brownian_elpd",
        "ou_max_pareto_k",
        "brownian_max_pareto_k",
        "ou_loo_warning",
        "brownian_loo_warning",
    ):
        source_column = find_column(
            raw.columns,
            RESULT_COLUMN_ALIASES[canonical_name],
            required=False,
        )

        if source_column is None:
            output[canonical_name] = np.nan
            continue

        if "warning" in canonical_name:
            output[canonical_name] = normalize_boolean(
                raw[source_column]
            )
        else:
            output[canonical_name] = pd.to_numeric(
                raw[source_column],
                errors="coerce",
            )

    if output[
        ["pathway", "delta_elpd"]
    ].isna().any().any():
        problematic = output.loc[
            output[
                ["pathway", "delta_elpd"]
            ].isna().any(axis=1)
        ]

        raise ValueError(
            f"{cohort}: missing pathway names or delta ELPD values:\n"
            f"{problematic.to_string(index=False)}"
        )

    duplicated = output["pathway"].duplicated(
        keep=False
    )

    if duplicated.any():
        problematic = output.loc[
            duplicated,
            [
                "pathway_original",
                "pathway",
            ],
        ]

        raise ValueError(
            f"{cohort}: pathway names are duplicated after normalization:\n"
            f"{problematic.to_string(index=False)}"
        )

    output["cohort"] = cohort

    output["ou_rank"] = (
        output["delta_elpd"]
        .rank(
            ascending=False,
            method="average",
        )
    )

    output["ou_rank_percentile"] = (
        1.0
        - (
            output["ou_rank"] - 1.0
        )
        / max(len(output) - 1, 1)
    )

    output["absolute_delta_elpd"] = (
        output["delta_elpd"].abs()
    )

    return output.sort_values(
        "pathway"
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# Diagnostic preparation
# ---------------------------------------------------------------------

def standardize_diagnostics(
    raw: pd.DataFrame,
    cohort: str,
) -> pd.DataFrame:
    """Standardize model-level diagnostics."""

    resolved: dict[str, str | None] = {}

    for canonical_name, aliases in (
        DIAGNOSTIC_COLUMN_ALIASES.items()
    ):
        resolved[canonical_name] = find_column(
            raw.columns,
            aliases,
            required=canonical_name in {
                "pathway",
                "model",
            },
        )

    output = pd.DataFrame(
        {
            "pathway_original":
                clean_string_series(
                    raw[resolved["pathway"]]
                ),
            "pathway":
                raw[resolved["pathway"]].map(
                    normalize_pathway_name
                ),
            "model":
                clean_string_series(
                    raw[resolved["model"]]
                ),
        }
    )

    for column in (
        "divergences",
        "max_rhat",
        "min_ess_bulk",
        "min_ess_tail",
        "max_pareto_k",
    ):
        source = resolved[column]

        if source is None:
            output[column] = np.nan
        else:
            output[column] = pd.to_numeric(
                raw[source],
                errors="coerce",
            )

    warning_source = resolved["loo_warning"]

    if warning_source is None:
        output["loo_warning"] = False
    else:
        output["loo_warning"] = normalize_boolean(
            raw[warning_source]
        )

    output["model_normalized"] = np.where(
        output["model"]
        .str.lower()
        .str.contains("brown", na=False),
        "Brownian",
        np.where(
            output["model"]
            .str.lower()
            .str.contains(
                r"\bou\b|ornstein",
                regex=True,
                na=False,
            ),
            "OU",
            output["model"],
        ),
    )

    output["sampling_pass"] = (
        output["divergences"].fillna(np.inf)
        <= MAX_ACCEPTABLE_DIVERGENCES
    ) & (
        output["max_rhat"].fillna(np.inf)
        <= MAX_ACCEPTABLE_RHAT
    ) & (
        output["min_ess_bulk"].fillna(-np.inf)
        >= MIN_ACCEPTABLE_ESS_BULK
    ) & (
        output["min_ess_tail"].fillna(-np.inf)
        >= MIN_ACCEPTABLE_ESS_TAIL
    )

    output["psis_strict_pass"] = (
        output["max_pareto_k"].fillna(np.inf)
        <= MAX_STRICT_PARETO_K
    ) & ~output["loo_warning"].fillna(True)

    output["psis_caution_or_better"] = (
        output["max_pareto_k"].fillna(np.inf)
        <= MAX_CAUTION_PARETO_K
    )

    output["strict_model_pass"] = (
        output["sampling_pass"]
        & output["psis_strict_pass"]
    )

    output["cohort"] = cohort

    return output


def build_embedded_pediatric_diagnostics(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build pathway-level pediatric diagnostics from columns embedded in
    the pediatric aggregate spectrum table.
    """

    required = [
        "pathway",
        "pareto_k_ou_max",
        "pareto_k_bm_max",
        "loo_reliable",
        "loo_requires_exact_refit",
        "ou_divergences",
        "bm_divergences",
        "ou_rhat_max",
        "bm_rhat_max",
        "ou_sampler_reliable",
        "bm_sampler_reliable",
    ]

    missing = [
        column
        for column in required
        if column not in raw.columns
    ]

    if missing:
        raise KeyError(
            "Missing embedded pediatric diagnostic columns: "
            f"{missing}"
        )

    output = pd.DataFrame(
        {
            "pathway":
                raw["pathway"].map(normalize_pathway_name),
            "n_models": 2,
            "sampling_pass_both_models":
                normalize_boolean(
                    raw["ou_sampler_reliable"]
                )
                & normalize_boolean(
                    raw["bm_sampler_reliable"]
                ),
            "psis_strict_pass_both_models":
                pd.concat(
                    [
                        pd.to_numeric(
                            raw["pareto_k_ou_max"],
                            errors="coerce",
                        ),
                        pd.to_numeric(
                            raw["pareto_k_bm_max"],
                            errors="coerce",
                        ),
                    ],
                    axis=1,
                )
                .max(axis=1)
                .le(MAX_STRICT_PARETO_K)
                & ~normalize_boolean(
                    raw["loo_requires_exact_refit"]
                ),
            "psis_caution_or_better_both_models":
                pd.concat(
                    [
                        pd.to_numeric(
                            raw["pareto_k_ou_max"],
                            errors="coerce",
                        ),
                        pd.to_numeric(
                            raw["pareto_k_bm_max"],
                            errors="coerce",
                        ),
                    ],
                    axis=1,
                )
                .max(axis=1)
                .le(MAX_CAUTION_PARETO_K),
            "total_divergences":
                pd.to_numeric(
                    raw["ou_divergences"],
                    errors="coerce",
                ).fillna(0)
                + pd.to_numeric(
                    raw["bm_divergences"],
                    errors="coerce",
                ).fillna(0),
            "worst_rhat":
                pd.concat(
                    [
                        pd.to_numeric(
                            raw["ou_rhat_max"],
                            errors="coerce",
                        ),
                        pd.to_numeric(
                            raw["bm_rhat_max"],
                            errors="coerce",
                        ),
                    ],
                    axis=1,
                ).max(axis=1),
            "minimum_ess_bulk": np.nan,
            "minimum_ess_tail": np.nan,
            "worst_pareto_k":
                pd.concat(
                    [
                        pd.to_numeric(
                            raw["pareto_k_ou_max"],
                            errors="coerce",
                        ),
                        pd.to_numeric(
                            raw["pareto_k_bm_max"],
                            errors="coerce",
                        ),
                    ],
                    axis=1,
                ).max(axis=1),
            "any_loo_warning":
                ~normalize_boolean(
                    raw["loo_reliable"]
                )
                | normalize_boolean(
                    raw["loo_requires_exact_refit"]
                ),
        }
    )

    output["strict_diagnostic_pass"] = (
        output["sampling_pass_both_models"]
        & output["psis_strict_pass_both_models"]
        & output["total_divergences"].eq(0)
        & output["worst_rhat"].le(MAX_ACCEPTABLE_RHAT)
        & output["worst_pareto_k"].le(
            MAX_STRICT_PARETO_K
        )
    )

    output["diagnostic_status"] = np.select(
        [
            output["strict_diagnostic_pass"],
            output["sampling_pass_both_models"]
            & output[
                "psis_caution_or_better_both_models"
            ],
        ],
        [
            "strict_pass",
            "caution",
        ],
        default="unreliable",
    )

    output["cohort"] = "Pediatric_AML"

    return output


def summarize_pathway_diagnostics(
    diagnostic_table: pd.DataFrame | None,
    results: pd.DataFrame,
    cohort: str,
) -> pd.DataFrame:
    """
    Summarize diagnostics across Brownian and OU models for each pathway.
    """

    if diagnostic_table is None:
        output = results[
            ["pathway"]
        ].copy()

        output["diagnostic_status"] = (
            "not_available"
        )
        output["strict_diagnostic_pass"] = False
        output["sampling_pass_both_models"] = False
        output["psis_strict_pass_both_models"] = False
        output["psis_caution_or_better_both_models"] = False
        output["total_divergences"] = np.nan
        output["worst_rhat"] = np.nan
        output["minimum_ess_bulk"] = np.nan
        output["minimum_ess_tail"] = np.nan
        output["worst_pareto_k"] = np.nan
        output["cohort"] = cohort

        return output

    counts = (
        diagnostic_table.groupby(
            "pathway",
            observed=True,
        )["model_normalized"]
        .nunique()
    )

    incomplete = counts.loc[counts < 2]

    if not incomplete.empty:
        print(
            f"WARNING: {cohort} diagnostics do not contain both "
            "models for these pathways:"
        )
        print(incomplete.to_string())

    summary = (
        diagnostic_table.groupby(
            "pathway",
            observed=True,
        )
        .agg(
            n_models=(
                "model_normalized",
                "nunique",
            ),
            sampling_pass_both_models=(
                "sampling_pass",
                "all",
            ),
            psis_strict_pass_both_models=(
                "psis_strict_pass",
                "all",
            ),
            psis_caution_or_better_both_models=(
                "psis_caution_or_better",
                "all",
            ),
            strict_diagnostic_pass=(
                "strict_model_pass",
                "all",
            ),
            total_divergences=(
                "divergences",
                "sum",
            ),
            worst_rhat=(
                "max_rhat",
                "max",
            ),
            minimum_ess_bulk=(
                "min_ess_bulk",
                "min",
            ),
            minimum_ess_tail=(
                "min_ess_tail",
                "min",
            ),
            worst_pareto_k=(
                "max_pareto_k",
                "max",
            ),
            any_loo_warning=(
                "loo_warning",
                "any",
            ),
        )
        .reset_index()
    )

    def assign_status(row: pd.Series) -> str:
        if (
            row["n_models"] >= 2
            and row["strict_diagnostic_pass"]
        ):
            return "strict_pass"

        if (
            row["n_models"] >= 2
            and row["sampling_pass_both_models"]
            and row[
                "psis_caution_or_better_both_models"
            ]
        ):
            return "caution"

        return "unreliable"

    summary["diagnostic_status"] = summary.apply(
        assign_status,
        axis=1,
    )

    all_pathways = results[
        ["pathway"]
    ].merge(
        summary,
        on="pathway",
        how="left",
        validate="one_to_one",
    )

    all_pathways["diagnostic_status"] = (
        all_pathways["diagnostic_status"]
        .fillna("not_available")
    )

    for column in (
        "strict_diagnostic_pass",
        "sampling_pass_both_models",
        "psis_strict_pass_both_models",
        "psis_caution_or_better_both_models",
    ):
        all_pathways[column] = (
            all_pathways[column]
            .fillna(False)
            .astype(bool)
        )

    all_pathways["cohort"] = cohort

    return all_pathways


# ---------------------------------------------------------------------
# Cross-cohort comparison
# ---------------------------------------------------------------------

def build_combined_comparison(
    pediatric: pd.DataFrame,
    adult: pd.DataFrame,
    pediatric_diagnostics: pd.DataFrame,
    adult_diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    """Merge pediatric and adult pathway-level results."""

    pediatric_columns = {
        column: f"pediatric_{column}"
        for column in pediatric.columns
        if column not in {
            "pathway",
            "cohort",
        }
    }

    adult_columns = {
        column: f"adult_{column}"
        for column in adult.columns
        if column not in {
            "pathway",
            "cohort",
        }
    }

    pediatric_result = pediatric.rename(
        columns=pediatric_columns
    )

    adult_result = adult.rename(
        columns=adult_columns
    )

    combined = pediatric_result.merge(
        adult_result,
        on="pathway",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not combined["_merge"].eq("both").all():
        unmatched = combined.loc[
            ~combined["_merge"].eq("both"),
            [
                "pathway",
                "_merge",
            ],
        ]

        raise ValueError(
            "The pathway sets do not match between cohorts:\n"
            f"{unmatched.to_string(index=False)}"
        )

    combined = combined.drop(
        columns="_merge"
    )

    pediatric_diag = pediatric_diagnostics.drop(
        columns="cohort",
        errors="ignore",
    ).rename(
        columns={
            column: f"pediatric_{column}"
            for column in pediatric_diagnostics.columns
            if column not in {
                "pathway",
                "cohort",
            }
        }
    )

    adult_diag = adult_diagnostics.drop(
        columns="cohort",
        errors="ignore",
    ).rename(
        columns={
            column: f"adult_{column}"
            for column in adult_diagnostics.columns
            if column not in {
                "pathway",
                "cohort",
            }
        }
    )

    combined = combined.merge(
        pediatric_diag,
        on="pathway",
        how="left",
        validate="one_to_one",
    )

    combined = combined.merge(
        adult_diag,
        on="pathway",
        how="left",
        validate="one_to_one",
    )

    combined["rank_difference_adult_minus_pediatric"] = (
        combined["adult_ou_rank"]
        - combined["pediatric_ou_rank"]
    )

    combined["absolute_rank_difference"] = (
        combined[
            "rank_difference_adult_minus_pediatric"
        ].abs()
    )

    combined["delta_elpd_difference_adult_minus_pediatric"] = (
        combined["adult_delta_elpd"]
        - combined["pediatric_delta_elpd"]
    )

    combined["same_nominal_class"] = (
        combined[
            "pediatric_nominal_evidence_class"
        ]
        == combined[
            "adult_nominal_evidence_class"
        ]
    )

    combined["both_strict_diagnostic_pass"] = (
        combined[
            "pediatric_strict_diagnostic_pass"
        ].fillna(False)
        & combined[
            "adult_strict_diagnostic_pass"
        ].fillna(False)
    )

    combined["both_sampling_pass"] = (
        combined[
            "pediatric_sampling_pass_both_models"
        ].fillna(False)
        & combined[
            "adult_sampling_pass_both_models"
        ].fillna(False)
    )

    combined["both_psis_caution_or_better"] = (
        combined[
            "pediatric_psis_caution_or_better_both_models"
        ].fillna(False)
        & combined[
            "adult_psis_caution_or_better_both_models"
        ].fillna(False)
    )

    combined["shared_signal"] = assign_shared_signal(
        combined
    )

    top_n = max(
        1,
        int(
            np.ceil(
                EXPECTED_N_PATHWAYS
                * TOP_RANK_FRACTION
            )
        ),
    )

    combined["shared_top_ou_rank"] = (
        combined["pediatric_ou_rank"].le(top_n)
        & combined["adult_ou_rank"].le(top_n)
    )

    combined["rank_direction_concordant"] = (
        np.sign(
            combined["pediatric_delta_elpd"]
        )
        == np.sign(
            combined["adult_delta_elpd"]
        )
    )

    return combined.sort_values(
        [
            "shared_top_ou_rank",
            "same_nominal_class",
            "pediatric_ou_rank",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)


def assign_shared_signal(
    combined: pd.DataFrame,
) -> pd.Series:
    """Assign cross-cohort nominal signal categories."""

    pediatric_class = combined[
        "pediatric_nominal_evidence_class"
    ]

    adult_class = combined[
        "adult_nominal_evidence_class"
    ]

    output = pd.Series(
        "discordant",
        index=combined.index,
        dtype="string",
    )

    output.loc[
        pediatric_class.eq("OU_supported")
        & adult_class.eq("OU_supported")
    ] = "shared_OU_supported"

    output.loc[
        pediatric_class.eq("Brownian_supported")
        & adult_class.eq("Brownian_supported")
    ] = "shared_Brownian_supported"

    output.loc[
        pediatric_class.eq("uncertain")
        & adult_class.eq("uncertain")
    ] = "shared_uncertain"

    output.loc[
        pediatric_class.eq("OU_supported")
        & adult_class.eq("uncertain")
    ] = "pediatric_OU_adult_uncertain"

    output.loc[
        pediatric_class.eq("uncertain")
        & adult_class.eq("OU_supported")
    ] = "pediatric_uncertain_adult_OU"

    output.loc[
        pediatric_class.eq("Brownian_supported")
        & adult_class.eq("uncertain")
    ] = "pediatric_Brownian_adult_uncertain"

    output.loc[
        pediatric_class.eq("uncertain")
        & adult_class.eq("Brownian_supported")
    ] = "pediatric_uncertain_adult_Brownian"

    output.loc[
        pediatric_class.eq("OU_supported")
        & adult_class.eq("Brownian_supported")
    ] = "opposite_OU_vs_Brownian"

    output.loc[
        pediatric_class.eq("Brownian_supported")
        & adult_class.eq("OU_supported")
    ] = "opposite_Brownian_vs_OU"

    return output


# ---------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------

def build_class_frequency_table(
    pediatric: pd.DataFrame,
    adult: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate nominal class frequencies for both cohorts."""

    classes = (
        "OU_supported",
        "Brownian_supported",
        "uncertain",
    )

    rows: list[dict[str, object]] = []

    for cohort, table in (
        ("Pediatric_AML", pediatric),
        ("Adult_AML", adult),
    ):
        total = len(table)

        for evidence_class in classes:
            count = int(
                table[
                    "nominal_evidence_class"
                ]
                .eq(evidence_class)
                .sum()
            )

            rows.append(
                {
                    "cohort": cohort,
                    "evidence_class": evidence_class,
                    "n_pathways": count,
                    "total_pathways": total,
                    "frequency": (
                        count / total
                        if total > 0
                        else np.nan
                    ),
                    "percentage": (
                        100.0 * count / total
                        if total > 0
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_diagnostic_summary(
    pediatric: pd.DataFrame,
    adult: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize pathway-level diagnostic status."""

    rows: list[dict[str, object]] = []

    for cohort, table in (
        ("Pediatric_AML", pediatric),
        ("Adult_AML", adult),
    ):
        total = len(table)

        counts = (
            table["diagnostic_status"]
            .value_counts(dropna=False)
        )

        for status in (
            "strict_pass",
            "caution",
            "unreliable",
            "not_available",
        ):
            count = int(
                counts.get(status, 0)
            )

            rows.append(
                {
                    "cohort": cohort,
                    "diagnostic_status": status,
                    "n_pathways": count,
                    "total_pathways": total,
                    "frequency": (
                        count / total
                        if total > 0
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_summary_metrics(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate global cross-cohort comparison metrics."""

    rank_correlation = spearmanr(
        combined["pediatric_ou_rank"],
        combined["adult_ou_rank"],
        nan_policy="omit",
    )

    delta_correlation = spearmanr(
        combined["pediatric_delta_elpd"],
        combined["adult_delta_elpd"],
        nan_policy="omit",
    )

    metrics = [
        {
            "metric": "n_shared_pathways",
            "value": len(combined),
        },
        {
            "metric": "spearman_pathway_rank_rho",
            "value": rank_correlation.statistic,
        },
        {
            "metric": "spearman_pathway_rank_pvalue",
            "value": rank_correlation.pvalue,
        },
        {
            "metric": "spearman_delta_elpd_rho",
            "value": delta_correlation.statistic,
        },
        {
            "metric": "spearman_delta_elpd_pvalue",
            "value": delta_correlation.pvalue,
        },
        {
            "metric": "n_same_nominal_class",
            "value": int(
                combined["same_nominal_class"].sum()
            ),
        },
        {
            "metric": "proportion_same_nominal_class",
            "value": float(
                combined["same_nominal_class"].mean()
            ),
        },
        {
            "metric": "n_shared_OU_supported",
            "value": int(
                combined["shared_signal"]
                .eq("shared_OU_supported")
                .sum()
            ),
        },
        {
            "metric": "n_shared_Brownian_supported",
            "value": int(
                combined["shared_signal"]
                .eq("shared_Brownian_supported")
                .sum()
            ),
        },
        {
            "metric": "n_shared_uncertain",
            "value": int(
                combined["shared_signal"]
                .eq("shared_uncertain")
                .sum()
            ),
        },
        {
            "metric": "n_opposite_OU_Brownian",
            "value": int(
                combined["shared_signal"]
                .isin(
                    {
                        "opposite_OU_vs_Brownian",
                        "opposite_Brownian_vs_OU",
                    }
                )
                .sum()
            ),
        },
        {
            "metric": "n_shared_top_quartile_OU_rank",
            "value": int(
                combined["shared_top_ou_rank"].sum()
            ),
        },
        {
            "metric": "n_both_strict_diagnostic_pass",
            "value": int(
                combined[
                    "both_strict_diagnostic_pass"
                ].sum()
            ),
        },
        {
            "metric": "n_both_sampling_pass",
            "value": int(
                combined[
                    "both_sampling_pass"
                ].sum()
            ),
        },
        {
            "metric": "median_absolute_rank_difference",
            "value": float(
                combined[
                    "absolute_rank_difference"
                ].median()
            ),
        },
    ]

    return pd.DataFrame(metrics)


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------

def make_rank_scatter(
    combined: pd.DataFrame,
) -> None:
    """Plot pediatric versus adult OU-support ranks."""

    figure, axis = plt.subplots(
        figsize=(7.5, 7.0)
    )

    axis.scatter(
        combined["pediatric_ou_rank"],
        combined["adult_ou_rank"],
        s=45,
        alpha=0.8,
    )

    maximum_rank = max(
        combined["pediatric_ou_rank"].max(),
        combined["adult_ou_rank"].max(),
    )

    axis.plot(
        [1, maximum_rank],
        [1, maximum_rank],
        linestyle="--",
        linewidth=1,
    )

    axis.set_xlabel(
        "Pediatric AML OU-support rank"
    )

    axis.set_ylabel(
        "Adult AML OU-support rank"
    )

    axis.set_title(
        "Harmonized pathway ranking comparison"
    )

    # Rank 1 is strongest OU support.
    axis.invert_xaxis()
    axis.invert_yaxis()

    figure.tight_layout()
    figure.savefig(
        OUTPUT_SCATTER,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def make_class_frequency_figure(
    class_frequencies: pd.DataFrame,
) -> None:
    """Plot nominal class percentages by cohort."""

    pivot = class_frequencies.pivot(
        index="cohort",
        columns="evidence_class",
        values="percentage",
    )

    ordered_columns = [
        column
        for column in (
            "OU_supported",
            "uncertain",
            "Brownian_supported",
        )
        if column in pivot.columns
    ]

    figure, axis = plt.subplots(
        figsize=(8.5, 5.5)
    )

    pivot[
        ordered_columns
    ].plot(
        kind="bar",
        ax=axis,
    )

    axis.set_xlabel("")
    axis.set_ylabel("Pathways (%)")
    axis.set_title(
        "Nominal harmonized model-class frequencies"
    )
    axis.legend(
        title="Evidence class",
        frameon=False,
    )

    axis.tick_params(
        axis="x",
        rotation=0,
    )

    figure.tight_layout()
    figure.savefig(
        OUTPUT_CLASS_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("Pediatric-adult AML harmonized pathway comparison")
    print("=" * 78)

    pediatric_results_file = (
        resolve_pediatric_results_file()
    )
    
    if not ADULT_RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Adult results file not found:\n"
            f"{ADULT_RESULTS_FILE}"
        )
    
    if not ADULT_DIAGNOSTICS_FILE.exists():
        raise FileNotFoundError(
            f"Adult diagnostics file not found:\n"
            f"{ADULT_DIAGNOSTICS_FILE}"
        )
    
    print(
        f"Pediatric results:\n"
        f"  {pediatric_results_file}"
    )
    
    print(
        f"Adult results:\n"
        f"  {ADULT_RESULTS_FILE}"
    )
    
    print(
        "Pediatric diagnostics:\n"
        "  embedded in pediatric pathway spectrum table"
    )
    
    print(
        f"Adult diagnostics:\n"
        f"  {ADULT_DIAGNOSTICS_FILE}"
    )
    
    pediatric_raw = pd.read_csv(
        pediatric_results_file
    )
    
    adult_raw = pd.read_csv(
        ADULT_RESULTS_FILE
    )
    
    pediatric = standardize_results(
        pediatric_raw,
        cohort="Pediatric_AML",
    )
    
    adult = standardize_results(
        adult_raw,
        cohort="Adult_AML",
    )
    
    if len(pediatric) != EXPECTED_N_PATHWAYS:
        raise ValueError(
            f"Expected {EXPECTED_N_PATHWAYS} pediatric pathways, "
            f"but found {len(pediatric)}."
        )
    
    if len(adult) != EXPECTED_N_PATHWAYS:
        raise ValueError(
            f"Expected {EXPECTED_N_PATHWAYS} adult pathways, "
            f"but found {len(adult)}."
        )
    
    pediatric_pathway_diagnostics = (
        build_embedded_pediatric_diagnostics(
            pediatric_raw
        )
    )
    
    adult_diagnostic_raw = pd.read_csv(
        ADULT_DIAGNOSTICS_FILE
    )
    
    adult_model_diagnostics = (
        standardize_diagnostics(
            adult_diagnostic_raw,
            cohort="Adult_AML",
        )
    )
    
    adult_pathway_diagnostics = (
        summarize_pathway_diagnostics(
            adult_model_diagnostics,
            adult,
            cohort="Adult_AML",
        )
    )

    combined = build_combined_comparison(
        pediatric=pediatric,
        adult=adult,
        pediatric_diagnostics=(
            pediatric_pathway_diagnostics
        ),
        adult_diagnostics=(
            adult_pathway_diagnostics
        ),
    )

    class_frequencies = (
        build_class_frequency_table(
            pediatric,
            adult,
        )
    )

    diagnostic_summary = (
        build_diagnostic_summary(
            pediatric_pathway_diagnostics,
            adult_pathway_diagnostics,
        )
    )

    summary_metrics = (
        build_summary_metrics(
            combined
        )
    )

    shared_signals = combined.loc[
        combined["shared_signal"].ne("discordant")
        | combined["shared_top_ou_rank"],
    ].copy()

    shared_signals = shared_signals.sort_values(
        [
            "shared_top_ou_rank",
            "shared_signal",
            "pediatric_ou_rank",
            "adult_ou_rank",
        ],
        ascending=[
            False,
            True,
            True,
            True,
        ],
    )

    rank_shifts = combined.sort_values(
        [
            "absolute_rank_difference",
            "pathway",
        ],
        ascending=[
            False,
            True,
        ],
    ).reset_index(drop=True)

    combined.to_csv(
        OUTPUT_COMBINED,
        index=False,
    )

    class_frequencies.to_csv(
        OUTPUT_CLASS_FREQUENCIES,
        index=False,
    )

    shared_signals.to_csv(
        OUTPUT_SHARED_SIGNALS,
        index=False,
    )

    rank_shifts.to_csv(
        OUTPUT_RANK_SHIFTS,
        index=False,
    )

    diagnostic_summary.to_csv(
        OUTPUT_DIAGNOSTIC_SUMMARY,
        index=False,
    )

    summary_metrics.to_csv(
        OUTPUT_SUMMARY_METRICS,
        index=False,
    )

    with pd.ExcelWriter(
        OUTPUT_WORKBOOK,
        engine="openpyxl",
    ) as writer:
        summary_metrics.to_excel(
            writer,
            sheet_name="Summary_Metrics",
            index=False,
        )

        class_frequencies.to_excel(
            writer,
            sheet_name="Class_Frequencies",
            index=False,
        )

        diagnostic_summary.to_excel(
            writer,
            sheet_name="Diagnostic_Summary",
            index=False,
        )

        shared_signals.to_excel(
            writer,
            sheet_name="Shared_Signals",
            index=False,
        )

        rank_shifts.to_excel(
            writer,
            sheet_name="Rank_Shifts",
            index=False,
        )

        combined.to_excel(
            writer,
            sheet_name="All_Pathways",
            index=False,
        )

        pediatric_pathway_diagnostics.to_excel(
            writer,
            sheet_name="Pediatric_Diagnostics",
            index=False,
        )

        adult_pathway_diagnostics.to_excel(
            writer,
            sheet_name="Adult_Diagnostics",
            index=False,
        )

    make_rank_scatter(
        combined
    )

    make_class_frequency_figure(
        class_frequencies
    )

    run_config = {
        "pediatric_results_file":
            str(pediatric_results_file),
        "adult_results_file":
            str(ADULT_RESULTS_FILE),
        "pediatric_diagnostics_source":
            "embedded_in_pathway_constraint_spectrum",
        "pediatric_malignant_threshold":
            PEDIATRIC_MALIGNANT_THRESHOLD,
        "adult_malignant_threshold":
            ADULT_MALIGNANT_THRESHOLD,
        "strict_threshold_harmonization":
            STRICT_THRESHOLD_HARMONIZATION,
        "comparison_scope": (
            "reduced_model_cross_cohort_sensitivity_"
            "with_different_malignant_cell_thresholds"
        ),
        "adult_diagnostics_file":
            str(ADULT_DIAGNOSTICS_FILE),
        "expected_n_pathways":
            EXPECTED_N_PATHWAYS,
        "top_rank_fraction":
            TOP_RANK_FRACTION,
        "diagnostic_thresholds": {
            "max_rhat":
                MAX_ACCEPTABLE_RHAT,
            "min_ess_bulk":
                MIN_ACCEPTABLE_ESS_BULK,
            "min_ess_tail":
                MIN_ACCEPTABLE_ESS_TAIL,
            "max_strict_pareto_k":
                MAX_STRICT_PARETO_K,
            "max_caution_pareto_k":
                MAX_CAUTION_PARETO_K,
            "max_divergences":
                MAX_ACCEPTABLE_DIVERGENCES,
        },
        "adult_endpoint_interpretation":
            "treatment_associated_followup_not_documented_relapse",
    }

    with OUTPUT_RUN_CONFIG.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            run_config,
            handle,
            indent=2,
        )

    rank_rho = summary_metrics.loc[
        summary_metrics["metric"].eq(
            "spearman_pathway_rank_rho"
        ),
        "value",
    ].iloc[0]

    rank_p = summary_metrics.loc[
        summary_metrics["metric"].eq(
            "spearman_pathway_rank_pvalue"
        ),
        "value",
    ].iloc[0]

    print("\nNominal class frequencies")
    print("-" * 78)
    print(
        class_frequencies[
            [
                "cohort",
                "evidence_class",
                "n_pathways",
                "percentage",
            ]
        ].to_string(index=False)
    )

    print("\nPathway-rank comparison")
    print("-" * 78)
    print(
        "Spearman rank correlation: "
        f"rho={rank_rho:.3f}, "
        f"P={rank_p:.4g}"
    )

    print("\nShared-signal frequencies")
    print("-" * 78)
    print(
        combined["shared_signal"]
        .value_counts()
        .to_string()
    )

    print("\nDiagnostic status")
    print("-" * 78)
    print(
        diagnostic_summary.to_string(
            index=False
        )
    )

    print("\nShared top OU-ranked pathways")
    print("-" * 78)

    shared_top = combined.loc[
        combined["shared_top_ou_rank"],
        [
            "pathway",
            "pediatric_ou_rank",
            "adult_ou_rank",
            "pediatric_delta_elpd",
            "adult_delta_elpd",
            "pediatric_nominal_evidence_class",
            "adult_nominal_evidence_class",
            "pediatric_diagnostic_status",
            "adult_diagnostic_status",
        ],
    ].sort_values(
        [
            "pediatric_ou_rank",
            "adult_ou_rank",
        ]
    )

    if shared_top.empty:
        print(
            "No pathways were in the top OU-ranked quartile "
            "of both cohorts."
        )
    else:
        print(
            shared_top.to_string(
                index=False
            )
        )

    print("\nLargest cross-cohort rank shifts")
    print("-" * 78)
    print(
        rank_shifts[
            [
                "pathway",
                "pediatric_ou_rank",
                "adult_ou_rank",
                "rank_difference_adult_minus_pediatric",
                "pediatric_nominal_evidence_class",
                "adult_nominal_evidence_class",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print("\nOutputs")
    print("-" * 78)
    print(OUTPUT_COMBINED)
    print(OUTPUT_CLASS_FREQUENCIES)
    print(OUTPUT_SHARED_SIGNALS)
    print(OUTPUT_RANK_SHIFTS)
    print(OUTPUT_DIAGNOSTIC_SUMMARY)
    print(OUTPUT_SUMMARY_METRICS)
    print(OUTPUT_WORKBOOK)
    print(OUTPUT_SCATTER)
    print(OUTPUT_CLASS_FIGURE)
    print(OUTPUT_RUN_CONFIG)

    print("\nInterpretation boundary")
    print("-" * 78)
    print(
        "The pediatric reduced-model analysis uses malignant_ge20, "
        "whereas the adult reduced-model analysis uses malignant_ge10. "
        "The comparison harmonizes the 59 pathway definitions, reduced "
        "OU-versus-Brownian model structure, delta-ELPD ranking, and "
        "one-standard-error classification rule, but not the malignant-cell "
        "threshold. The adult cohort also contains only five eligible "
        "diagnosis-to-treatment-associated-follow-up transitions per pathway. "
        "Results should therefore be interpreted as exploratory cross-cohort "
        "sensitivity evidence rather than direct replication."
    )


if __name__ == "__main__":
    main()
