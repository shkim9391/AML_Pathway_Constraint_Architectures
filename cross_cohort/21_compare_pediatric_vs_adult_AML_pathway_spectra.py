"""
21_compare_pediatric_vs_adult_AML_pathway_spectra.py

Generate four comparison tables between pediatric and adult AML:

1. pathway-level comparison
2. category-level comparison
3. global spectrum comparison
4. developmental-versus-adaptive contrast

The script uses:
- adult AML primary spectrum: GSE116256 malignant_ge10
- pediatric AML primary spectrum: GSE235063 malignant_ge20
- project-wide pathway metadata

Important interpretation note
-----------------------------
The adult spectrum was generated with the adult partially pooled OU model,
whereas the pediatric spectrum was generated with the reduced pooled OU model.
Therefore, class frequencies and within-cohort ranks are the most directly
comparable outputs. Direct numerical differences in theta, mu, or diffusion
parameters should be interpreted cautiously.

Run
---
conda activate molecular_bayes

conda install -c conda-forge openpyxl -y

/Molecular_Pathways_OU_Levy_Model
python GSE235063/21_compare_pediatric_vs_adult_AML_pathway_spectra.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr


PROJECT_ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model"
)

ADULT_PATH = (
    PROJECT_ROOT
    / "GSE116256"
    / "outputs"
    / "15_OU_vs_Brownian"
    / "malignant_ge10"
    / "adult_AML_malignant_ge10_pathway_constraint_spectrum.csv"
)

PEDIATRIC_PATH = (
    PROJECT_ROOT
    / "GSE235063"
    / "outputs"
    / "20_GSE235063_reduced_OU_vs_Brownian"
    / "malignant_ge20"
    / "pediatric_AML_malignant_ge20_pathway_constraint_spectrum.csv"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "config"
    / "pathway_metadata.csv"
)

OUT_DIR = (
    PROJECT_ROOT
    / "GSE235063"
    / "outputs"
    / "21_pediatric_vs_adult_AML_comparison"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


CONSTRAINED_CLASSES = {
    "strongly_constrained",
    "weakly_constrained",
}

INDETERMINATE_CLASSES = {
    "indeterminate_or_drift_like",
    "indeterminate_or_influential",
    "diagnostically_unreliable",
}

# Configurable biological contrast.
DEVELOPMENTAL_CATEGORIES = {
    "Stemness_Differentiation",
    "Cell_Cycle_Proliferation",
    "DNA_Damage_Repair",
    "Epigenetic_Regulation",
}

ADAPTIVE_CATEGORIES = {
    "Oncogenic_Signaling",
    "Stress_Survival",
    "Metabolism",
    "Immune_Inflammatory",
    "Invasion_Remodeling",
    "Vascular_Stromal_Ecology",
}


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    p = pd.to_numeric(
        pvalues,
        errors="coerce",
    ).to_numpy(float)

    adjusted = np.full(
        len(p),
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(p)

    if not valid.any():
        return pd.Series(
            adjusted,
            index=pvalues.index,
        )

    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]

    q = (
        ranked
        * len(ranked)
        / np.arange(
            1,
            len(ranked) + 1,
        )
    )

    q = np.minimum.accumulate(
        q[::-1]
    )[::-1]

    q = np.clip(
        q,
        0,
        1,
    )

    restored = np.empty_like(q)
    restored[order] = q
    adjusted[valid] = restored

    return pd.Series(
        adjusted,
        index=pvalues.index,
    )


def load_metadata() -> pd.DataFrame:
    metadata = pd.read_csv(
        METADATA_PATH
    )

    pathway_column = next(
        (
            column
            for column in metadata.columns
            if column.lower()
            in {
                "pathway",
                "pathway_name",
                "name",
            }
        ),
        None,
    )

    category_column = next(
        (
            column
            for column in metadata.columns
            if column.lower()
            in {
                "category",
                "pathway_category",
                "broad_category",
                "functional_category",
                "class",
            }
        ),
        None,
    )

    if (
        pathway_column is None
        or category_column is None
    ):
        raise ValueError(
            "Could not identify pathway/category "
            f"columns in {METADATA_PATH}. "
            f"Columns: {list(metadata.columns)}"
        )

    metadata = metadata[
        [
            pathway_column,
            category_column,
        ]
    ].copy()

    metadata.columns = [
        "pathway",
        "pathway_category",
    ]

    metadata["pathway"] = (
        metadata["pathway"]
        .astype(str)
    )

    metadata[
        "pathway_category"
    ] = (
        metadata[
            "pathway_category"
        ]
        .astype(str)
    )

    return metadata.drop_duplicates(
        "pathway"
    )


def load_spectrum(
    path: Path,
    cohort: str,
    model_name: str,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing spectrum:\n{path}"
        )

    frame = pd.read_csv(path)

    required = {
        "pathway",
        "constraint_class",
        "theta_median",
        "return_half_life_months_median",
        "prob_theta_gt_threshold",
        "delta_elpd_OU_minus_BM",
        "delta_elpd_approx_se",
        "pareto_k_ou_max",
        "pareto_k_bm_max",
        "ou_divergences",
        "bm_divergences",
    }

    missing = required.difference(
        frame.columns
    )

    if missing:
        raise ValueError(
            f"{cohort} spectrum is missing: "
            + ", ".join(
                sorted(missing)
            )
        )

    frame["cohort"] = cohort
    frame["model_parameterization"] = (
        model_name
    )

    frame["is_constrained"] = (
        frame["constraint_class"]
        .isin(CONSTRAINED_CLASSES)
    )

    frame["is_strongly_constrained"] = (
        frame["constraint_class"]
        .eq("strongly_constrained")
    )

    frame["is_indeterminate"] = (
        frame["constraint_class"]
        .isin(INDETERMINATE_CLASSES)
    )

    if "loo_reliable" in frame.columns:
        frame["loo_reliable"] = as_bool(
            frame["loo_reliable"]
        )
    else:
        frame["loo_reliable"] = (
            (
                frame["pareto_k_ou_max"]
                <= 0.7
            )
            & (
                frame["pareto_k_bm_max"]
                <= 0.7
            )
        )

    frame["sampler_reliable"] = (
        frame["ou_divergences"].eq(0)
        & frame["bm_divergences"].eq(0)
    )

    if "theta_support_class" not in frame.columns:
        frame["theta_support_class"] = np.select(
            [
                frame[
                    "prob_theta_gt_threshold"
                ] >= 0.95,
                frame[
                    "prob_theta_gt_threshold"
                ] >= 0.80,
            ],
            [
                "high_theta_support",
                "moderate_theta_support",
            ],
            default="low_theta_support",
        )

    return frame


def add_contrast_group(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    frame = frame.copy()

    frame[
        "developmental_adaptive_group"
    ] = np.select(
        [
            frame[
                "pathway_category"
            ].isin(
                DEVELOPMENTAL_CATEGORIES
            ),
            frame[
                "pathway_category"
            ].isin(
                ADAPTIVE_CATEGORIES
            ),
        ],
        [
            "Developmental",
            "Adaptive",
        ],
        default="Unassigned",
    )

    return frame


def pathway_level_table(
    adult: pd.DataFrame,
    pediatric: pd.DataFrame,
) -> pd.DataFrame:
    adult_columns = {
        column: f"adult_{column}"
        for column in adult.columns
        if column not in {
            "pathway",
            "pathway_category",
            "developmental_adaptive_group",
        }
    }

    pediatric_columns = {
        column: f"pediatric_{column}"
        for column in pediatric.columns
        if column not in {
            "pathway",
            "pathway_category",
            "developmental_adaptive_group",
        }
    }

    merged = (
        adult.rename(
            columns=adult_columns
        )
        .merge(
            pediatric.rename(
                columns=pediatric_columns
            ),
            on=[
                "pathway",
                "pathway_category",
                "developmental_adaptive_group",
            ],
            how="outer",
            validate="one_to_one",
        )
    )

    merged[
        "constraint_class_agreement"
    ] = (
        merged[
            "adult_constraint_class"
        ]
        == merged[
            "pediatric_constraint_class"
        ]
    )

    merged[
        "binary_constraint_agreement"
    ] = (
        merged[
            "adult_is_constrained"
        ]
        == merged[
            "pediatric_is_constrained"
        ]
    )

    merged[
        "theta_median_difference_pediatric_minus_adult"
    ] = (
        merged[
            "pediatric_theta_median"
        ]
        - merged[
            "adult_theta_median"
        ]
    )

    merged[
        "half_life_difference_months_pediatric_minus_adult"
    ] = (
        merged[
            "pediatric_return_half_life_months_median"
        ]
        - merged[
            "adult_return_half_life_months_median"
        ]
    )

    merged[
        "delta_elpd_difference_pediatric_minus_adult"
    ] = (
        merged[
            "pediatric_delta_elpd_OU_minus_BM"
        ]
        - merged[
            "adult_delta_elpd_OU_minus_BM"
        ]
    )

    merged[
        "constraint_direction"
    ] = np.select(
        [
            (
                merged[
                    "pediatric_is_constrained"
                ]
                & ~merged[
                    "adult_is_constrained"
                ]
            ),
            (
                merged[
                    "adult_is_constrained"
                ]
                & ~merged[
                    "pediatric_is_constrained"
                ]
            ),
            (
                merged[
                    "adult_is_constrained"
                ]
                & merged[
                    "pediatric_is_constrained"
                ]
            ),
        ],
        [
            "Pediatric-specific_constraint",
            "Adult-specific_constraint",
            "Shared_constraint",
        ],
        default="Neither_constrained",
    )

    merged[
        "direct_parameter_comparison_caution"
    ] = (
        "Adult and pediatric OU models use "
        "different pooling structures; prioritize "
        "class, rank, and direction over raw theta "
        "differences."
    )

    sort_columns = [
        "constraint_direction",
        "pathway_category",
        "pathway",
    ]

    return (
        merged.sort_values(
            sort_columns
        )
        .reset_index(drop=True)
    )


def category_summary(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (
        cohort,
        category,
    ), group in combined.groupby(
        [
            "cohort",
            "pathway_category",
        ],
        observed=True,
    ):
        theta = pd.to_numeric(
            group["theta_median"],
            errors="coerce",
        )

        half_life = pd.to_numeric(
            group[
                "return_half_life_months_median"
            ],
            errors="coerce",
        )

        delta_elpd = pd.to_numeric(
            group[
                "delta_elpd_OU_minus_BM"
            ],
            errors="coerce",
        )

        rows.append(
            {
                "cohort": cohort,
                "pathway_category": category,
                "n_pathways": len(group),
                "n_constrained": int(
                    group[
                        "is_constrained"
                    ].sum()
                ),
                "fraction_constrained": float(
                    group[
                        "is_constrained"
                    ].mean()
                ),
                "n_strongly_constrained": int(
                    group[
                        "is_strongly_constrained"
                    ].sum()
                ),
                "n_indeterminate": int(
                    group[
                        "is_indeterminate"
                    ].sum()
                ),
                "n_loo_reliable": int(
                    group[
                        "loo_reliable"
                    ].sum()
                ),
                "fraction_loo_reliable": float(
                    group[
                        "loo_reliable"
                    ].mean()
                ),
                "theta_median_across_pathways": float(
                    theta.median()
                ),
                "half_life_median_months": float(
                    half_life.median()
                ),
                "delta_elpd_median": float(
                    delta_elpd.median()
                ),
            }
        )

    long_table = pd.DataFrame(rows)

    adult = (
        long_table.loc[
            long_table[
                "cohort"
            ].eq("Adult AML")
        ]
        .drop(columns="cohort")
        .add_prefix("adult_")
        .rename(
            columns={
                "adult_pathway_category":
                "pathway_category"
            }
        )
    )

    pediatric = (
        long_table.loc[
            long_table[
                "cohort"
            ].eq("Pediatric AML")
        ]
        .drop(columns="cohort")
        .add_prefix("pediatric_")
        .rename(
            columns={
                "pediatric_pathway_category":
                "pathway_category"
            }
        )
    )

    wide = adult.merge(
        pediatric,
        on="pathway_category",
        how="outer",
        validate="one_to_one",
    )

    wide[
        "fraction_constrained_difference_pediatric_minus_adult"
    ] = (
        wide[
            "pediatric_fraction_constrained"
        ]
        - wide[
            "adult_fraction_constrained"
        ]
    )

    wide[
        "theta_median_difference_pediatric_minus_adult"
    ] = (
        wide[
            "pediatric_theta_median_across_pathways"
        ]
        - wide[
            "adult_theta_median_across_pathways"
        ]
    )

    wide[
        "half_life_difference_pediatric_minus_adult"
    ] = (
        wide[
            "pediatric_half_life_median_months"
        ]
        - wide[
            "adult_half_life_median_months"
        ]
    )

    # Category-wise Fisher exact test:
    # pediatric constrained/nonconstrained versus adult.
    pvalues = []

    for _, row in wide.iterrows():
        pediatric_constrained = int(
            row[
                "pediatric_n_constrained"
            ]
        )

        pediatric_other = int(
            row[
                "pediatric_n_pathways"
            ]
            - pediatric_constrained
        )

        adult_constrained = int(
            row[
                "adult_n_constrained"
            ]
        )

        adult_other = int(
            row[
                "adult_n_pathways"
            ]
            - adult_constrained
        )

        _, pvalue = fisher_exact(
            [
                [
                    pediatric_constrained,
                    pediatric_other,
                ],
                [
                    adult_constrained,
                    adult_other,
                ],
            ],
            alternative="two-sided",
        )

        pvalues.append(pvalue)

    wide[
        "fisher_p_pediatric_vs_adult"
    ] = pvalues

    wide[
        "fisher_fdr_bh"
    ] = bh_adjust(
        wide[
            "fisher_p_pediatric_vs_adult"
        ]
    )

    return wide.sort_values(
        [
            "fisher_fdr_bh",
            "fraction_constrained_difference_pediatric_minus_adult",
        ],
        ascending=[
            True,
            False,
        ],
    ).reset_index(drop=True)


def global_summary(
    adult: pd.DataFrame,
    pediatric: pd.DataFrame,
    pathway_table: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for frame in [
        adult,
        pediatric,
    ]:
        theta = pd.to_numeric(
            frame["theta_median"],
            errors="coerce",
        )

        half_life = pd.to_numeric(
            frame[
                "return_half_life_months_median"
            ],
            errors="coerce",
        )

        delta_elpd = pd.to_numeric(
            frame[
                "delta_elpd_OU_minus_BM"
            ],
            errors="coerce",
        )

        rows.append(
            {
                "cohort": frame[
                    "cohort"
                ].iloc[0],
                "model_parameterization": frame[
                    "model_parameterization"
                ].iloc[0],
                "n_pathways": len(frame),
                "n_strongly_constrained": int(
                    frame[
                        "is_strongly_constrained"
                    ].sum()
                ),
                "n_weakly_constrained": int(
                    frame[
                        "constraint_class"
                    ].eq(
                        "weakly_constrained"
                    ).sum()
                ),
                "n_constrained_total": int(
                    frame[
                        "is_constrained"
                    ].sum()
                ),
                "fraction_constrained": float(
                    frame[
                        "is_constrained"
                    ].mean()
                ),
                "n_indeterminate": int(
                    frame[
                        "is_indeterminate"
                    ].sum()
                ),
                "n_loo_reliable": int(
                    frame[
                        "loo_reliable"
                    ].sum()
                ),
                "fraction_loo_reliable": float(
                    frame[
                        "loo_reliable"
                    ].mean()
                ),
                "total_ou_divergences": int(
                    frame[
                        "ou_divergences"
                    ].sum()
                ),
                "total_bm_divergences": int(
                    frame[
                        "bm_divergences"
                    ].sum()
                ),
                "theta_median_across_pathways": float(
                    theta.median()
                ),
                "theta_q25": float(
                    theta.quantile(0.25)
                ),
                "theta_q75": float(
                    theta.quantile(0.75)
                ),
                "half_life_median_months": float(
                    half_life.median()
                ),
                "half_life_q25_months": float(
                    half_life.quantile(0.25)
                ),
                "half_life_q75_months": float(
                    half_life.quantile(0.75)
                ),
                "delta_elpd_median": float(
                    delta_elpd.median()
                ),
                "delta_elpd_q25": float(
                    delta_elpd.quantile(0.25)
                ),
                "delta_elpd_q75": float(
                    delta_elpd.quantile(0.75)
                ),
            }
        )

    summary = pd.DataFrame(rows)

    n_shared = int(
        pathway_table["pathway"]
        .notna()
        .sum()
    )

    exact_agreement = float(
        pathway_table[
            "constraint_class_agreement"
        ].mean()
    )

    binary_agreement = float(
        pathway_table[
            "binary_constraint_agreement"
        ].mean()
    )

    theta_pairs = pathway_table[
        [
            "adult_theta_median",
            "pediatric_theta_median",
        ]
    ].dropna()

    if len(theta_pairs) >= 3:
        theta_rho, theta_p = spearmanr(
            theta_pairs[
                "adult_theta_median"
            ],
            theta_pairs[
                "pediatric_theta_median"
            ],
        )
    else:
        theta_rho = np.nan
        theta_p = np.nan

    adult_theta = adult[
        "theta_median"
    ].dropna()

    pediatric_theta = pediatric[
        "theta_median"
    ].dropna()

    if (
        len(adult_theta) > 0
        and len(pediatric_theta) > 0
    ):
        theta_u, theta_u_p = mannwhitneyu(
            pediatric_theta,
            adult_theta,
            alternative="two-sided",
        )
    else:
        theta_u = np.nan
        theta_u_p = np.nan

    adult_constrained = int(
        adult["is_constrained"].sum()
    )

    pediatric_constrained = int(
        pediatric[
            "is_constrained"
        ].sum()
    )

    _, constraint_p = fisher_exact(
        [
            [
                pediatric_constrained,
                len(pediatric)
                - pediatric_constrained,
            ],
            [
                adult_constrained,
                len(adult)
                - adult_constrained,
            ],
        ],
        alternative="two-sided",
    )

    comparison = pd.DataFrame(
        [
            {
                "cohort": "Cross-cohort comparison",
                "model_parameterization": (
                    "Adult partially pooled OU versus "
                    "pediatric reduced pooled OU"
                ),
                "n_pathways": n_shared,
                "n_strongly_constrained": np.nan,
                "n_weakly_constrained": np.nan,
                "n_constrained_total": np.nan,
                "fraction_constrained": np.nan,
                "n_indeterminate": np.nan,
                "n_loo_reliable": np.nan,
                "fraction_loo_reliable": np.nan,
                "total_ou_divergences": np.nan,
                "total_bm_divergences": np.nan,
                "theta_median_across_pathways": np.nan,
                "theta_q25": np.nan,
                "theta_q75": np.nan,
                "half_life_median_months": np.nan,
                "half_life_q25_months": np.nan,
                "half_life_q75_months": np.nan,
                "delta_elpd_median": np.nan,
                "delta_elpd_q25": np.nan,
                "delta_elpd_q75": np.nan,
                "exact_constraint_class_agreement": exact_agreement,
                "binary_constraint_agreement": binary_agreement,
                "theta_rank_spearman_rho": theta_rho,
                "theta_rank_spearman_p": theta_p,
                "theta_mann_whitney_u": theta_u,
                "theta_mann_whitney_p": theta_u_p,
                "constraint_fraction_fisher_p": constraint_p,
                "interpretation": (
                    "Prefer class frequencies, shared versus "
                    "cohort-specific constrained pathways, and "
                    "within-cohort ranks. Raw theta differences "
                    "are secondary because model pooling differs."
                ),
            }
        ]
    )

    return pd.concat(
        [
            summary,
            comparison,
        ],
        ignore_index=True,
        sort=False,
    )


def developmental_adaptive_summary(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    contrast = combined.loc[
        combined[
            "developmental_adaptive_group"
        ].isin(
            {
                "Developmental",
                "Adaptive",
            }
        )
    ].copy()

    rows = []

    for (
        cohort,
        contrast_group,
    ), group in contrast.groupby(
        [
            "cohort",
            "developmental_adaptive_group",
        ],
        observed=True,
    ):
        rows.append(
            {
                "cohort": cohort,
                "contrast_group": contrast_group,
                "n_pathways": len(group),
                "n_constrained": int(
                    group[
                        "is_constrained"
                    ].sum()
                ),
                "fraction_constrained": float(
                    group[
                        "is_constrained"
                    ].mean()
                ),
                "n_high_theta_support": int(
                    group[
                        "theta_support_class"
                    ].eq(
                        "high_theta_support"
                    ).sum()
                ),
                "fraction_high_theta_support": float(
                    group[
                        "theta_support_class"
                    ].eq(
                        "high_theta_support"
                    ).mean()
                ),
                "theta_median": float(
                    group[
                        "theta_median"
                    ].median()
                ),
                "half_life_median_months": float(
                    group[
                        "return_half_life_months_median"
                    ].median()
                ),
                "delta_elpd_median": float(
                    group[
                        "delta_elpd_OU_minus_BM"
                    ].median()
                ),
                "fraction_loo_reliable": float(
                    group[
                        "loo_reliable"
                    ].mean()
                ),
            }
        )

    summary = pd.DataFrame(rows)

    test_rows = []

    for cohort, cohort_frame in contrast.groupby(
        "cohort",
        observed=True,
    ):
        developmental = cohort_frame.loc[
            cohort_frame[
                "developmental_adaptive_group"
            ].eq("Developmental")
        ]

        adaptive = cohort_frame.loc[
            cohort_frame[
                "developmental_adaptive_group"
            ].eq("Adaptive")
        ]

        dev_constrained = int(
            developmental[
                "is_constrained"
            ].sum()
        )

        adaptive_constrained = int(
            adaptive[
                "is_constrained"
            ].sum()
        )

        odds_ratio, fisher_p = fisher_exact(
            [
                [
                    dev_constrained,
                    len(developmental)
                    - dev_constrained,
                ],
                [
                    adaptive_constrained,
                    len(adaptive)
                    - adaptive_constrained,
                ],
            ],
            alternative="two-sided",
        )

        if (
            len(developmental) > 0
            and len(adaptive) > 0
        ):
            theta_u, theta_p = mannwhitneyu(
                developmental[
                    "theta_median"
                ],
                adaptive[
                    "theta_median"
                ],
                alternative="two-sided",
            )
        else:
            theta_u = np.nan
            theta_p = np.nan

        test_rows.append(
            {
                "cohort": cohort,
                "contrast_group": (
                    "Developmental_vs_Adaptive"
                ),
                "n_pathways": len(
                    cohort_frame
                ),
                "n_constrained": np.nan,
                "fraction_constrained": np.nan,
                "n_high_theta_support": np.nan,
                "fraction_high_theta_support": np.nan,
                "theta_median": np.nan,
                "half_life_median_months": np.nan,
                "delta_elpd_median": np.nan,
                "fraction_loo_reliable": np.nan,
                "developmental_n": len(
                    developmental
                ),
                "adaptive_n": len(
                    adaptive
                ),
                "developmental_constrained_fraction": (
                    developmental[
                        "is_constrained"
                    ].mean()
                ),
                "adaptive_constrained_fraction": (
                    adaptive[
                        "is_constrained"
                    ].mean()
                ),
                "developmental_vs_adaptive_odds_ratio": (
                    odds_ratio
                ),
                "developmental_vs_adaptive_fisher_p": (
                    fisher_p
                ),
                "developmental_vs_adaptive_theta_u": (
                    theta_u
                ),
                "developmental_vs_adaptive_theta_p": (
                    theta_p
                ),
            }
        )

    return pd.concat(
        [
            summary,
            pd.DataFrame(test_rows),
        ],
        ignore_index=True,
        sort=False,
    )


def main() -> int:
    for path in [
        ADULT_PATH,
        PEDIATRIC_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            sys.exit(
                f"ERROR: Missing input:\n{path}"
            )

    metadata = load_metadata()

    adult = load_spectrum(
        ADULT_PATH,
        cohort="Adult AML",
        model_name=(
            "Partially pooled patient-equilibrium OU"
        ),
    ).merge(
        metadata,
        on="pathway",
        how="left",
        validate="many_to_one",
    )

    pediatric = load_spectrum(
        PEDIATRIC_PATH,
        cohort="Pediatric AML",
        model_name=(
            "Reduced pooled post-treatment OU"
        ),
    ).merge(
        metadata,
        on="pathway",
        how="left",
        validate="many_to_one",
    )

    for frame_name, frame in [
        ("adult", adult),
        ("pediatric", pediatric),
    ]:
        if frame[
            "pathway_category"
        ].isna().any():
            missing_categories = frame.loc[
                frame[
                    "pathway_category"
                ].isna(),
                "pathway",
            ].tolist()

            warnings.warn(
                f"{frame_name}: missing category "
                f"metadata for {missing_categories}"
            )

            frame[
                "pathway_category"
            ] = frame[
                "pathway_category"
            ].fillna("Unassigned")

    adult = add_contrast_group(adult)
    pediatric = add_contrast_group(
        pediatric
    )

    combined = pd.concat(
        [
            adult,
            pediatric,
        ],
        ignore_index=True,
    )

    pathway_table = pathway_level_table(
        adult,
        pediatric,
    )

    category_table = category_summary(
        combined
    )

    global_table = global_summary(
        adult,
        pediatric,
        pathway_table,
    )

    contrast_table = (
        developmental_adaptive_summary(
            combined
        )
    )

    outputs = {
        "pathway_level": (
            pathway_table,
            OUT_DIR
            / "pediatric_vs_adult_AML_pathway_level_comparison.csv",
        ),
        "category_level": (
            category_table,
            OUT_DIR
            / "pediatric_vs_adult_AML_category_level_comparison.csv",
        ),
        "global_spectrum": (
            global_table,
            OUT_DIR
            / "pediatric_vs_adult_AML_global_spectrum_comparison.csv",
        ),
        "developmental_vs_adaptive": (
            contrast_table,
            OUT_DIR
            / "pediatric_vs_adult_AML_developmental_vs_adaptive_comparison.csv",
        ),
    }

    for label, (
        table,
        path,
    ) in outputs.items():
        table.to_csv(
            path,
            index=False,
        )

        print(
            f"{label}: {len(table)} rows -> {path}"
        )

    # Compact combined workbook if an Excel writer is available.
    excel_path = (
        OUT_DIR
        / "pediatric_vs_adult_AML_comparison_tables.xlsx"
    )

    try:
        with pd.ExcelWriter(
            excel_path
        ) as writer:
            pathway_table.to_excel(
                writer,
                sheet_name="Pathway_Level",
                index=False,
            )

            category_table.to_excel(
                writer,
                sheet_name="Category_Level",
                index=False,
            )

            global_table.to_excel(
                writer,
                sheet_name="Global_Spectrum",
                index=False,
            )

            contrast_table.to_excel(
                writer,
                sheet_name="Dev_vs_Adaptive",
                index=False,
            )

        print(
            f"workbook: {excel_path}"
        )

    except Exception as exc:
        warnings.warn(
            "Excel workbook was not written, "
            f"but CSV outputs are complete: {exc}"
        )

    print()
    print("=" * 72)
    print(
        "PEDIATRIC VS ADULT AML COMPARISON COMPLETE"
    )
    print("=" * 72)
    print(
        f"Shared pathways: "
        f"{pathway_table['pathway'].notna().sum()}"
    )
    print(
        "Adult constrained: "
        f"{adult['is_constrained'].sum()}/{len(adult)}"
    )
    print(
        "Pediatric constrained: "
        f"{pediatric['is_constrained'].sum()}/{len(pediatric)}"
    )
    print(
        "Binary constraint agreement: "
        f"{pathway_table['binary_constraint_agreement'].mean():.3f}"
    )
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
