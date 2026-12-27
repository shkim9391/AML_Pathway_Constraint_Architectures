"""
Figure 4. Pediatric and adult AML show shared and age-specific
molecular pathway dynamics

31_make_fig4.py

Scientific question
-------------------
How similar are the pathway dynamical landscapes of pediatric
and adult AML?

This figure deliberately uses the ORIGINAL cohort-specific analyses.
It permits genuine differences in cohort structure and should NOT
be interpreted as the harmonized cross-cohort validation.

That stricter comparison belongs to Figure 5.

Panels
------
A. Pediatric vs adult DeltaELPD pathway landscape
B. Cross-cohort integrated constraint-rank concordance
C. 2x2 biological classification:
       conserved strong constraint
       pediatric-specific strong constraint
       adult-specific strong constraint
       non-strong in both
D. Pathways with the largest pediatric-adult dynamical differences

Inputs
------
Adult AML original analysis:
    GSE116256/outputs/16_constraint_spectrum_analysis/
        malignant_ge20_annotated_constraint_spectrum.csv

Pediatric AML original analysis:
    GSE235063/outputs/20_GSE235063_reduced_OU_vs_Brownian/
        malignant_ge20/
        pediatric_AML_malignant_ge20_pathway_constraint_spectrum.csv

Project metadata:
    config/pathway_metadata.csv

Outputs
-------
figures/Figure4_Pediatric_Adult_Biological_Comparison.png
figures/Figure4_Pediatric_Adult_Biological_Comparison.pdf
figures/Figure4_Pediatric_Adult_Biological_Comparison.svg

figures/Figure4_source_data/
    Figure4_pathway_comparison.csv
    Figure4_biological_classes.csv
    Figure4_category_summary.csv
    Figure4_top_cohort_biased_pathways.csv

Run
---
conda activate tme_ou

Molecular_Pathways_OU_Levy_Model

MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
python 31_make_fig4.py
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(
    "/Molecular_Pathways_OU_Levy_Model"
)

OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_STEM = (
    OUTPUT_DIR
    / "Figure4_Pediatric_Adult_Biological_Comparison"
)

SOURCE_DIR = OUTPUT_DIR / "Figure4_source_data"
SOURCE_DIR.mkdir(parents=True, exist_ok=True)


ADULT_FILE = (
    PROJECT_ROOT
    / "GSE116256"
    / "outputs"
    / "16_constraint_spectrum_analysis"
    / "malignant_ge20_annotated_constraint_spectrum.csv"
)

PEDIATRIC_FILE = (
    PROJECT_ROOT
    / "GSE235063"
    / "outputs"
    / "20_GSE235063_reduced_OU_vs_Brownian"
    / "malignant_ge20"
    / "pediatric_AML_malignant_ge20_pathway_constraint_spectrum.csv"
)

PATHWAY_METADATA_FILE = (
    PROJECT_ROOT
    / "config"
    / "pathway_metadata.csv"
)

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# Native class used for the stringent 2x2 biological classification.
STRONG_CLASS = "strongly_constrained"

# Number of most cohort-biased pathways shown in Panel D.
TOP_BIASED_N = 12


# ============================================================
# Plot style
# ============================================================

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# ============================================================
# Helpers
# ============================================================

def normalize_name(x):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(x).lower(),
    ).strip("_")


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, label):
    ax.text(
        -0.13,
        1.07,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def finite_numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def find_column(df, candidates, required=False):
    normalized = {
        normalize_name(c): c
        for c in df.columns
    }

    # Exact normalized match
    for candidate in candidates:
        key = normalize_name(candidate)

        if key in normalized:
            return normalized[key]

    # Partial match
    for candidate in candidates:
        key = normalize_name(candidate)

        for norm, original in normalized.items():

            if key in norm or norm in key:
                return original

    if required:
        raise KeyError(
            f"\nCould not identify required column.\n"
            f"Candidates: {candidates}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    return None


def pretty_pathway_name(name):
    """
    Presentation-friendly pathway labels.
    """
    return (
        str(name)
        .replace("_", " ")
        .title()
        .replace("Nfkb", "NF-κB")
        .replace("E2f", "E2F")
        .replace("G1s", "G1/S")
        .replace("P53", "p53")
        .replace("Jak Stat", "JAK–STAT")
        .replace("Wnt Beta Catenin", "WNT/β-catenin")
        .replace("Interferon Gamma", "Interferon-γ")
        .replace("Dna", "DNA")
        .replace("Rna", "RNA")
    )


def short_pathway_name(name, max_length=27):
    label = pretty_pathway_name(name)

    if len(label) <= max_length:
        return label

    return label[: max_length - 1] + "…"


# ============================================================
# Load project pathway metadata
# ============================================================

if not PATHWAY_METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Missing pathway metadata:\n{PATHWAY_METADATA_FILE}"
    )

meta = pd.read_csv(PATHWAY_METADATA_FILE)

meta_pathway_col = find_column(
    meta,
    ["pathway", "pathway_name", "name"],
    required=True,
)

meta_category_col = find_column(
    meta,
    ["category", "pathway_category", "group"],
)

meta_order_col = find_column(
    meta,
    ["pathway_order", "order"],
)

meta["_pathway_key"] = (
    meta[meta_pathway_col]
    .astype(str)
    .map(normalize_name)
)

expected_pathways = (
    meta[meta_pathway_col]
    .dropna()
    .astype(str)
    .drop_duplicates()
    .tolist()
)

print("\nConfigured pathways:", len(expected_pathways))

if len(expected_pathways) != 59:
    warnings.warn(
        f"Expected 59 pathways but metadata contains "
        f"{len(expected_pathways)}."
    )


# ============================================================
# Load one cohort
# ============================================================

def load_cohort(path, cohort_prefix):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing cohort spectrum file:\n{path}"
        )

    df = pd.read_csv(path)

    print("\n" + "=" * 72)
    print(f"{cohort_prefix.upper()} AML spectrum")
    print("=" * 72)
    print("File:")
    print(path)
    print("\nRows:", len(df))
    print("\nColumns:")
    print(list(df.columns))

    pathway_col = find_column(
        df,
        ["pathway", "pathway_name", "feature"],
        required=True,
    )

    delta_col = find_column(
        df,
        [
            "delta_elpd_OU_minus_BM",
            "delta_elpd",
            "elpd_diff",
            "ou_minus_brownian_elpd",
        ],
        required=True,
    )

    delta_se_col = find_column(
        df,
        [
            "delta_elpd_approx_se",
            "delta_elpd_se",
            "elpd_diff_se",
        ],
    )

    theta_col = find_column(
        df,
        [
            "theta_median",
            "theta",
            "ou_theta",
            "restoring_rate",
        ],
        required=True,
    )

    score_col = find_column(
        df,
        ["constraint_score"],
    )

    class_col = find_column(
        df,
        ["constraint_class"],
        required=True,
    )

    half_life_col = find_column(
        df,
        [
            "return_half_life_months_median",
            "return_half_life",
        ],
    )

    out = pd.DataFrame()

    out["pathway"] = (
        df[pathway_col]
        .astype(str)
    )

    out["_pathway_key"] = (
        out["pathway"]
        .map(normalize_name)
    )

    out[f"{cohort_prefix}_delta_elpd"] = (
        finite_numeric(df[delta_col])
    )

    if delta_se_col is not None:
        out[f"{cohort_prefix}_delta_elpd_se"] = (
            finite_numeric(df[delta_se_col])
        )
    else:
        out[f"{cohort_prefix}_delta_elpd_se"] = np.nan

    out[f"{cohort_prefix}_theta"] = (
        finite_numeric(df[theta_col])
    )

    if score_col is not None:
        out[f"{cohort_prefix}_constraint_score"] = (
            finite_numeric(df[score_col])
        )
    else:
        out[f"{cohort_prefix}_constraint_score"] = np.nan

    out[f"{cohort_prefix}_constraint_class"] = (
        df[class_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if half_life_col is not None:
        out[f"{cohort_prefix}_half_life_months"] = (
            finite_numeric(df[half_life_col])
        )
    else:
        out[f"{cohort_prefix}_half_life_months"] = np.nan

    return out


adult = load_cohort(
    ADULT_FILE,
    "adult",
)

pediatric = load_cohort(
    PEDIATRIC_FILE,
    "pediatric",
)


# ============================================================
# Merge cohorts
# ============================================================

comparison = adult.merge(
    pediatric.drop(columns=["pathway"]),
    on="_pathway_key",
    how="inner",
)

# ============================================================
# Merge project pathway metadata
# ============================================================

meta_columns = [
    "_pathway_key",
    meta_pathway_col,
]

if meta_category_col is not None:
    meta_columns.append(
        meta_category_col
    )

if meta_order_col is not None:
    meta_columns.append(
        meta_order_col
    )

meta_for_merge = (
    meta[meta_columns]
    .drop_duplicates("_pathway_key")
    .copy()
)

# Rename BEFORE merging to avoid pathway_x / pathway_y collisions
rename_map = {
    meta_pathway_col: "configured_pathway",
}

if meta_category_col is not None:
    rename_map[
        meta_category_col
    ] = "category"

if meta_order_col is not None:
    rename_map[
        meta_order_col
    ] = "configured_order"

meta_for_merge = (
    meta_for_merge
    .rename(columns=rename_map)
)

comparison = comparison.merge(
    meta_for_merge,
    on="_pathway_key",
    how="left",
)

if "category" not in comparison.columns:
    comparison["category"] = "Unclassified"


print("\nComparison columns after metadata merge:")
print(list(comparison.columns))

if "configured_pathway" not in comparison.columns:
    raise RuntimeError(
        "configured_pathway was not created during metadata merge."
    )

n_configured = (
    comparison["configured_pathway"]
    .notna()
    .sum()
)

print(
    f"Configured pathway metadata matched: "
    f"{n_configured}/{len(comparison)}"
)

if n_configured != len(comparison):
    missing = comparison.loc[
        comparison["configured_pathway"].isna(),
        "pathway",
    ].tolist()

    print("\nMissing pathway metadata:")
    for pathway in missing:
        print("  ", pathway)

    raise RuntimeError(
        "Not all pathways matched project metadata."
    )


# ============================================================
# Calculate native integrated ranks
# ============================================================

def rank_descending(series):
    """
    Rank larger values as stronger support.
    """
    return (
        series
        .rank(
            method="min",
            ascending=False,
            na_option="bottom",
        )
        .astype(float)
    )


if comparison[
    "adult_constraint_score"
].notna().sum() > 0:

    comparison["adult_rank"] = rank_descending(
        comparison["adult_constraint_score"]
    )

else:

    comparison["adult_rank"] = rank_descending(
        comparison["adult_delta_elpd"]
    )


if comparison[
    "pediatric_constraint_score"
].notna().sum() > 0:

    comparison["pediatric_rank"] = rank_descending(
        comparison["pediatric_constraint_score"]
    )

else:

    comparison["pediatric_rank"] = rank_descending(
        comparison["pediatric_delta_elpd"]
    )


# ============================================================
# Biological strong / non-strong classification
# ============================================================

comparison["adult_strong"] = (
    comparison["adult_constraint_class"]
    == STRONG_CLASS
)

comparison["pediatric_strong"] = (
    comparison["pediatric_constraint_class"]
    == STRONG_CLASS
)


def biological_class(row):

    ped = bool(row["pediatric_strong"])
    adult = bool(row["adult_strong"])

    if ped and adult:
        return "Conserved strong constraint"

    if ped and not adult:
        return "Pediatric-specific strong"

    if adult and not ped:
        return "Adult-specific strong"

    return "Non-strong in both"


comparison["biological_class"] = (
    comparison.apply(
        biological_class,
        axis=1,
    )
)


# ============================================================
# Cross-cohort difference metrics
# ============================================================

comparison["delta_elpd_difference"] = (
    comparison["pediatric_delta_elpd"]
    - comparison["adult_delta_elpd"]
)

comparison["absolute_delta_elpd_difference"] = (
    comparison["delta_elpd_difference"].abs()
)

comparison["constraint_rank_shift"] = (
    comparison["adult_rank"]
    - comparison["pediatric_rank"]
)

# Positive:
# stronger / more OU-supported in pediatric AML
#
# Negative:
# stronger / more OU-supported in adult AML


# ============================================================
# Save master comparison table
# ============================================================

comparison.to_csv(
    SOURCE_DIR
    / "Figure4_pathway_comparison.csv",
    index=False,
)


# ============================================================
# Biological-class summary
# ============================================================

class_order = [
    "Conserved strong constraint",
    "Pediatric-specific strong",
    "Adult-specific strong",
    "Non-strong in both",
]

class_summary = (
    comparison[
        "biological_class"
    ]
    .value_counts()
    .reindex(
        class_order,
        fill_value=0,
    )
    .rename_axis(
        "biological_class"
    )
    .reset_index(
        name="n_pathways"
    )
)

class_summary.to_csv(
    SOURCE_DIR
    / "Figure4_biological_classes.csv",
    index=False,
)


# ============================================================
# Category-level summary
# ============================================================

category_summary = (
    comparison
    .groupby(
        "category",
        dropna=False,
    )
    .agg(
        n_pathways=(
            "configured_pathway",
            "size",
        ),
        mean_pediatric_delta_elpd=(
            "pediatric_delta_elpd",
            "mean",
        ),
        mean_adult_delta_elpd=(
            "adult_delta_elpd",
            "mean",
        ),
        mean_delta_elpd_difference=(
            "delta_elpd_difference",
            "mean",
        ),
    )
    .reset_index()
)

category_summary.to_csv(
    SOURCE_DIR
    / "Figure4_category_summary.csv",
    index=False,
)


# ============================================================
# Top cohort-biased pathways
# ============================================================

top_biased = (
    comparison
    .sort_values(
        "absolute_delta_elpd_difference",
        ascending=False,
    )
    .head(TOP_BIASED_N)
    .copy()
)

top_biased.to_csv(
    SOURCE_DIR
    / "Figure4_top_cohort_biased_pathways.csv",
    index=False,
)


# ============================================================
# Statistics
# ============================================================

valid_elpd = (
    comparison[
        [
            "adult_delta_elpd",
            "pediatric_delta_elpd",
        ]
    ]
    .dropna()
)

if len(valid_elpd) >= 3:

    rho_elpd, p_elpd = spearmanr(
        valid_elpd["adult_delta_elpd"],
        valid_elpd["pediatric_delta_elpd"],
    )

else:

    rho_elpd = np.nan
    p_elpd = np.nan


valid_rank = (
    comparison[
        [
            "adult_rank",
            "pediatric_rank",
        ]
    ]
    .dropna()
)

if len(valid_rank) >= 3:

    rho_rank, p_rank = spearmanr(
        valid_rank["adult_rank"],
        valid_rank["pediatric_rank"],
    )

else:

    rho_rank = np.nan
    p_rank = np.nan


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(
    figsize=(14.0, 9.2)
)

gs = fig.add_gridspec(
    2,
    2,
    height_ratios=[1.0, 1.0],
    width_ratios=[1.0, 1.0],
    hspace=0.42,
    wspace=0.36,
)

axA = fig.add_subplot(
    gs[0, 0]
)

axB = fig.add_subplot(
    gs[0, 1]
)

axC = fig.add_subplot(
    gs[1, 0]
)

axD = fig.add_subplot(
    gs[1, 1]
)


# ============================================================
# Panel A
# DeltaELPD landscape
# ============================================================

panel_label(
    axA,
    "A",
)

axA.set_title(
    "Pathway-level OU evidence differs between cohorts",
    fontweight="bold",
    pad=8,
)

x = comparison["adult_delta_elpd"]
y = comparison["pediatric_delta_elpd"]

axA.scatter(
    x,
    y,
    s=34,
    alpha=0.72,
    edgecolor="white",
    linewidth=0.45,
)

# Zero evidence lines
axA.axhline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.55",
)

axA.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.55",
)

# Equality line
xy_valid = (
    np.isfinite(x)
    & np.isfinite(y)
)

if xy_valid.any():

    lo = np.nanmin(
        np.concatenate(
            [
                x[xy_valid].values,
                y[xy_valid].values,
            ]
        )
    )

    hi = np.nanmax(
        np.concatenate(
            [
                x[xy_valid].values,
                y[xy_valid].values,
            ]
        )
    )

    margin = 0.06 * (hi - lo)

    lo -= margin
    hi += margin

    axA.plot(
        [lo, hi],
        [lo, hi],
        linestyle=":",
        linewidth=1.0,
        color="0.45",
        zorder=0,
    )

    axA.set_xlim(
        lo,
        hi,
    )

    axA.set_ylim(
        lo,
        hi,
    )


# Label strongest cross-cohort differences
label_df = (
    comparison
    .sort_values(
        "absolute_delta_elpd_difference",
        ascending=False,
    )
    .head(4)
)

label_offsets = [
    (5, 2),
    (5, -1),
    (5, 3),
    (5, -12),
]

for (_, row), offset in zip(
    label_df.iterrows(),
    label_offsets,
):

    axA.annotate(
        short_pathway_name(
            row["configured_pathway"]
        ),
        (
            row["adult_delta_elpd"],
            row["pediatric_delta_elpd"],
        ),
        xytext=offset,
        textcoords="offset points",
        fontsize=7,
        ha="left",
    )


axA.set_xlabel(
    r"Adult AML $\Delta$ELPD (OU − Brownian)"
)

axA.set_ylabel(
    r"Pediatric AML $\Delta$ELPD (OU − Brownian)"
)

clean_spines(axA)

axA.text(
    0.04,
    0.105,
    rf"Spearman $\rho$ = {rho_elpd:.2f}",
    transform=axA.transAxes,
    ha="left",
    va="top",
    fontsize=8.5,
)

axA.text(
    0.88,
    0.07,
    "adult-biased",
    transform=axA.transAxes,
    ha="center",
    fontsize=8.5,
    color="0.35",
)

axA.text(
    0.12,
    0.83,
    "pediatric-biased",
    transform=axA.transAxes,
    ha="center",
    fontsize=8.5,
    color="0.35",
)


# ============================================================
# Panel B
# Rank concordance
# ============================================================

panel_label(
    axB,
    "B",
)

axB.set_title(
    "Integrated constraint ranks are only partly conserved",
    fontweight="bold",
    pad=8,
)

axB.scatter(
    comparison["adult_rank"],
    comparison["pediatric_rank"],
    s=34,
    alpha=0.70,
    edgecolor="white",
    linewidth=0.45,
)

# Equality line
max_rank = max(
    comparison["adult_rank"].max(),
    comparison["pediatric_rank"].max(),
)

axB.plot(
    [1, max_rank],
    [1, max_rank],
    linestyle=":",
    linewidth=1.0,
    color="0.45",
)

axB.set_xlim(
    0,
    max_rank + 2,
)

axB.set_ylim(
    0,
    max_rank + 2,
)

# Reverse ranks so strong is top-right / intuitive
axB.invert_xaxis()
axB.invert_yaxis()

axB.set_xlabel(
    "Adult AML integrated constraint rank (1 = strongest)"
)

axB.set_ylabel(
    "Pediatric AML integrated constraint rank (1 = strongest)"
)

clean_spines(axB)

axB.text(
    0.04,
    0.105,
    rf"Spearman $\rho$ = {rho_rank:.2f}",
    transform=axB.transAxes,
    ha="left",
    va="top",
    fontsize=8.5,
)

# ------------------------------------------------------------
# Label pathways with largest cross-cohort rank shifts
# ------------------------------------------------------------

rank_label_df = (
    comparison
    .assign(
        abs_rank_shift=lambda d:
            d["constraint_rank_shift"].abs()
    )
    .sort_values(
        "abs_rank_shift",
        ascending=False,
    )
    .head(4)
)

# Manually stagger labels to avoid overlap.
# Offsets are in display points, so inverted axes do not matter.
rank_offsets = [
    (15, -5),
    (24, -0.2),
    (1, -10),
    (9, -8),
]

for (_, row), (dx, dy) in zip(
    rank_label_df.iterrows(),
    rank_offsets,
):

    axB.annotate(
        short_pathway_name(
            row["configured_pathway"],
            max_length=24,
        ),
        (
            row["adult_rank"],
            row["pediatric_rank"],
        ),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=6.8,
        ha="left",
        va="center",
        annotation_clip=False,
        arrowprops=dict(
            arrowstyle="-",
            linewidth=0.6,
            color="0.45",
            shrinkA=2,
            shrinkB=3,
        ),
    )


# ============================================================
# Panel C
# 2x2 biological classification
# ============================================================

panel_label(
    axC,
    "C",
)

axC.set_title(
    "Strong pathway constraints define cohort-specific regimes",
    fontweight="bold",
    pad=8,
)

axC.set_xlim(
    0,
    2,
)

axC.set_ylim(
    0,
    2,
)

# Quadrant backgrounds
quadrants = [
    # x0, y0, label
    (
        0,
        1,
        "Pediatric-specific\nstrong constraint",
    ),
    (
        1,
        1,
        "Conserved\nstrong constraint",
    ),
    (
        0,
        0,
        "Non-strong\nin both",
    ),
    (
        1,
        0,
        "Adult-specific\nstrong constraint",
    ),
]

for x0, y0, label in quadrants:

    axC.add_patch(
        plt.Rectangle(
            (x0, y0),
            1,
            1,
            facecolor="0.96",
            edgecolor="white",
            linewidth=2,
        )
    )

    axC.text(
        x0 + 0.5,
        y0 + 0.78,
        label,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
    )


# Counts
class_to_position = {
    "Pediatric-specific strong": (
        0.5,
        1.42,
    ),
    "Conserved strong constraint": (
        1.5,
        1.42,
    ),
    "Non-strong in both": (
        0.5,
        0.42,
    ),
    "Adult-specific strong": (
        1.5,
        0.42,
    ),
}

for cls, (xx, yy) in class_to_position.items():

    n = int(
        (
            comparison[
                "biological_class"
            ]
            == cls
        ).sum()
    )

    axC.text(
        xx,
        yy,
        f"n = {n}",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )


# Names of strong pathways
for cls, (xx, yy) in class_to_position.items():

    if cls == "Non-strong in both":
        continue

    names = (
        comparison.loc[
            comparison[
                "biological_class"
            ]
            == cls,
            "configured_pathway",
        ]
        .astype(str)
        .map(pretty_pathway_name)
        .tolist()
    )

    if names:

        text = "\n".join(
            names[:5]
        )

        if len(names) > 5:
            text += "\n…"

        axC.text(
            xx,
            yy - 0.23,
            text,
            ha="center",
            va="top",
            fontsize=7.3,
        )


axC.set_xticks(
    [0.5, 1.5]
)

axC.set_xticklabels(
    [
        "Adult non-strong",
        "Adult strong",
    ]
)

axC.set_yticks(
    [0.5, 1.5]
)

axC.set_yticklabels(
    [
        "Pediatric non-strong",
        "Pediatric strong",
    ],
    rotation=90,
    va="center",
)

for spine in axC.spines.values():
    spine.set_visible(False)

axC.tick_params(
    length=0,
)


# ============================================================
# Panel D
# Largest pediatric-adult differences
# ============================================================

panel_label(
    axD,
    "D",
)

axD.set_title(
    "Distinct pathway programs drive pediatric–adult divergence",
    fontweight="bold",
    pad=8,
)

plot_df = (
    top_biased
    .sort_values(
        "delta_elpd_difference",
        ascending=True,
    )
    .copy()
)

labels = [
    short_pathway_name(x)
    for x in plot_df[
        "configured_pathway"
    ]
]

ypos = np.arange(
    len(plot_df)
)

values = (
    plot_df[
        "delta_elpd_difference"
    ].values
)

# Horizontal zero line
axD.axvline(
    0,
    linestyle="--",
    linewidth=0.9,
    color="0.45",
)

# Lollipop stems
for y, value in zip(
    ypos,
    values,
):

    axD.plot(
        [0, value],
        [y, y],
        linewidth=1.1,
        color="0.55",
    )

# End points
axD.scatter(
    values,
    ypos,
    s=42,
    alpha=0.80,
    edgecolor="white",
    linewidth=0.5,
    zorder=3,
)

axD.set_yticks(
    ypos
)

axD.set_yticklabels(
    labels
)

axD.set_xlabel(
    r"Pediatric − adult $\Delta$ELPD"
)

clean_spines(axD)

axD.text(
    0.02,
    0.98,
    "adult-biased",
    transform=axD.transAxes,
    ha="left",
    va="bottom",
    fontsize=7.5,
    fontweight="bold",
)

axD.text(
    0.98,
    0.98,
    "pediatric-biased",
    transform=axD.transAxes,
    ha="right",
    va="bottom",
    fontsize=7.5,
    fontweight="bold",
)


# ============================================================
# Overall title
# ============================================================

fig.suptitle(
    "Pediatric and adult AML differ in molecular pathway constraint architecture",
    fontsize=15,
    fontweight="bold",
    y=0.995,
)


# ============================================================
# Figure footer
# ============================================================

fig.text(
    0.5,
    0.012,
    "Figure 4 uses the original cohort-specific analyses; "
    "strictly harmonized cross-cohort validation is evaluated separately in Figure 5.",
    ha="center",
    fontsize=8,
    color="0.35",
)


# ============================================================
# Save
# ============================================================

plt.savefig(
    f"{OUTPUT_STEM}.png",
    dpi=600,
    bbox_inches="tight",
)

plt.savefig(
    f"{OUTPUT_STEM}.pdf",
    bbox_inches="tight",
)

plt.savefig(
    f"{OUTPUT_STEM}.svg",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Console summary
# ============================================================

print("\n" + "=" * 72)
print("Figure 4 generated")
print("=" * 72)

print(f"{OUTPUT_STEM}.png")
print(f"{OUTPUT_STEM}.pdf")
print(f"{OUTPUT_STEM}.svg")

print("\nSource data:")
print(SOURCE_DIR)

print("\nCross-cohort DeltaELPD concordance:")
print(
    f"Spearman rho = {rho_elpd:.4f}, "
    f"p = {p_elpd:.4g}"
)

print("\nIntegrated constraint-rank concordance:")
print(
    f"Spearman rho = {rho_rank:.4f}, "
    f"p = {p_rank:.4g}"
)

print("\nBiological 2x2 classification:")
print(
    class_summary.to_string(
        index=False
    )
)

print("\nStrongly constrained pathways:")

for cls in [
    "Conserved strong constraint",
    "Pediatric-specific strong",
    "Adult-specific strong",
]:

    pathways = (
        comparison.loc[
            comparison[
                "biological_class"
            ]
            == cls,
            "configured_pathway",
        ]
        .tolist()
    )

    print(
        f"\n{cls}: "
        f"{len(pathways)}"
    )

    for pathway in pathways:
        print(
            "  ",
            pathway,
        )

print("\nLargest pediatric-adult DeltaELPD differences:")

print(
    top_biased[
        [
            "configured_pathway",
            "pediatric_delta_elpd",
            "adult_delta_elpd",
            "delta_elpd_difference",
            "pediatric_constraint_class",
            "adult_constraint_class",
        ]
    ]
    .to_string(
        index=False
    )
)
