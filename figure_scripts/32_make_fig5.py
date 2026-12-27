"""
Figure 5. Harmonized analysis stress-tests cross-cohort pathway dynamics

32_make_fig5.py

Scientific purpose
------------------
Figure 4 compares the original pediatric and adult AML analyses and
therefore permits genuine differences in cohort structure.

Figure 5 asks a stricter methodological question:

Which apparent pathway-dynamical signals survive when the adult cohort
is deliberately reconstructed to resemble the pediatric analysis as
closely as possible?

Panels
------
A. Harmonization funnel / methodological stress test
B. Harmonized pediatric-adult DeltaELPD concordance
C. Shared signals surviving harmonization
D. Largest harmonized rank shifts
E. Harmonized class / diagnostic summary

Primary Step-27 inputs
----------------------
cross_cohort/27_pediatric_adult_harmonized_comparison/

    pediatric_adult_harmonized_pathway_comparison.csv
    pediatric_adult_harmonized_shared_signals.csv
    pediatric_adult_harmonized_rank_shifts.csv
    pediatric_adult_harmonized_class_frequencies.csv
    pediatric_adult_harmonized_diagnostic_summary.csv
    pediatric_adult_harmonized_summary_metrics.csv

Supporting workflow provenance
------------------------------
Adult AML harmonization:
    Step 23
        GSE116256_harmonized_diagnosis_followup_pairs_malignant_ge10.csv

    Step 24
        GSE116256_harmonized_59_pathway_scores_long_malignant_ge10.csv

    Step 25
        GSE116256_harmonized_transitions_malignant_ge10.csv

    Step 26
        GSE116256_reduced_OU_vs_Brownian_results_malignant_ge10.csv

Pediatric comparator:
    Step 20 reduced OU-vs-Brownian malignant_ge20

Outputs
-------
figures/Figure5_Harmonized_Methodological_Stress_Test.png
figures/Figure5_Harmonized_Methodological_Stress_Test.pdf
figures/Figure5_Harmonized_Methodological_Stress_Test.svg

figures/Figure5_source_data/
    Figure5_harmonized_pathway_comparison.csv
    Figure5_surviving_signals.csv
    Figure5_rank_shifts.csv

Run
---
conda activate tme_ou

cd /Users/seung-hwan.kim/Desktop/Molecular_Pathways_OU_Levy_Model

MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
python 32_make_fig5.py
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

STEP27_DIR = (
    PROJECT_ROOT
    / "cross_cohort"
    / "27_pediatric_adult_harmonized_comparison"
)

COMPARISON_FILE = (
    STEP27_DIR
    / "pediatric_adult_harmonized_pathway_comparison.csv"
)

SHARED_SIGNALS_FILE = (
    STEP27_DIR
    / "pediatric_adult_harmonized_shared_signals.csv"
)

RANK_SHIFTS_FILE = (
    STEP27_DIR
    / "pediatric_adult_harmonized_rank_shifts.csv"
)

CLASS_FREQ_FILE = (
    STEP27_DIR
    / "pediatric_adult_harmonized_class_frequencies.csv"
)

DIAGNOSTIC_FILE = (
    STEP27_DIR
    / "pediatric_adult_harmonized_diagnostic_summary.csv"
)

SUMMARY_METRICS_FILE = (
    STEP27_DIR
    / "pediatric_adult_harmonized_summary_metrics.csv"
)

PATHWAY_METADATA_FILE = (
    PROJECT_ROOT
    / "config"
    / "pathway_metadata.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_STEM = (
    OUTPUT_DIR
    / "Figure5_Harmonized_Methodological_Stress_Test"
)

SOURCE_DIR = (
    OUTPUT_DIR
    / "Figure5_source_data"
)

SOURCE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

TOP_SHARED_N = 10
TOP_SHIFT_N = 10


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


def finite_numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def find_column(
    df,
    candidates,
    required=False,
):
    """
    Find a column using exact normalized names first,
    followed by partial normalized matching.
    """

    normalized = {
        normalize_name(c): c
        for c in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in normalized:
            return normalized[key]

    for candidate in candidates:
        key = normalize_name(candidate)

        for norm, original in normalized.items():

            if key in norm or norm in key:
                return original

    if required:
        raise KeyError(
            "\nCould not identify required column.\n"
            f"Candidates: {candidates}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    return None


def panel_label(ax, label):
    ax.text(
        -0.10,
        1.07,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def pretty_pathway_name(name):
    return (
        str(name)
        .replace("_", " ")
        .title()
        .replace("Nfkb", "NF-κB")
        .replace("E2f", "E2F")
        .replace("G1s", "G1/S")
        .replace("P53", "p53")
        .replace("Jak Stat", "JAK–STAT")
        .replace(
            "Wnt Beta Catenin",
            "WNT/β-catenin",
        )
        .replace(
            "Interferon Gamma",
            "Interferon-γ",
        )
        .replace("Dna", "DNA")
        .replace("Rna", "RNA")
    )


def short_pathway_name(
    name,
    max_length=27,
):

    label = pretty_pathway_name(name)

    if len(label) <= max_length:
        return label

    return (
        label[: max_length - 1]
        + "…"
    )


def load_optional_csv(path):
    """
    Load optional Step-27 outputs without failing the
    whole figure if one secondary table is absent.
    """

    if not path.exists():
        warnings.warn(
            f"Optional file not found:\n{path}"
        )
        return None

    df = pd.read_csv(path)

    print(
        "\nLoaded:",
        path.name,
        f"({len(df)} rows)"
    )

    print(
        "Columns:",
        list(df.columns),
    )

    return df


# ============================================================
# Load primary comparison
# ============================================================

if not COMPARISON_FILE.exists():

    raise FileNotFoundError(
        "Step-27 harmonized pathway comparison "
        f"was not found:\n{COMPARISON_FILE}"
    )

comparison_raw = pd.read_csv(
    COMPARISON_FILE
)

print("\n" + "=" * 72)
print("STEP-27 HARMONIZED PATHWAY COMPARISON")
print("=" * 72)

print("\nRows:")
print(len(comparison_raw))

print("\nColumns:")
print(list(comparison_raw.columns))


# ============================================================
# Identify harmonized comparison columns
# ============================================================

pathway_col = find_column(
    comparison_raw,
    [
        "pathway",
        "pathway_name",
    ],
    required=True,
)


adult_delta_col = find_column(
    comparison_raw,
    [
        "adult_delta_elpd",
        "adult_delta_elpd_ou_minus_bm",
        "delta_elpd_adult",
        "adult_elpd_difference",
    ],
    required=True,
)


pediatric_delta_col = find_column(
    comparison_raw,
    [
        "pediatric_delta_elpd",
        "pediatric_delta_elpd_ou_minus_bm",
        "delta_elpd_pediatric",
        "pediatric_elpd_difference",
    ],
    required=True,
)


adult_rank_col = find_column(
    comparison_raw,
    [
        "adult_ou_rank",
        "adult_rank",
        "adult_constraint_rank",
        "rank_adult",
    ],
)

pediatric_rank_col = find_column(
    comparison_raw,
    [
        "pediatric_ou_rank",
        "pediatric_rank",
        "pediatric_constraint_rank",
        "rank_pediatric",
    ],
)


adult_class_col = find_column(
    comparison_raw,
    [
        "adult_constraint_class",
        "adult_model_class",
        "adult_class",
    ],
)


pediatric_class_col = find_column(
    comparison_raw,
    [
        "pediatric_constraint_class",
        "pediatric_model_class",
        "pediatric_class",
    ],
)


shared_signal_col = find_column(
    comparison_raw,
    [
        "shared_signal",
        "is_shared_signal",
        "shared",
        "replicated",
        "concordant_signal",
    ],
)


# ============================================================
# Standardized comparison table
# ============================================================

comparison = pd.DataFrame()

comparison["pathway"] = (
    comparison_raw[pathway_col]
    .astype(str)
)

comparison["adult_delta_elpd"] = (
    finite_numeric(
        comparison_raw[adult_delta_col]
    )
)

comparison["pediatric_delta_elpd"] = (
    finite_numeric(
        comparison_raw[pediatric_delta_col]
    )
)


# Rank from file if available,
# otherwise derive from DeltaELPD.
if adult_rank_col is not None:

    comparison["adult_rank"] = finite_numeric(
        comparison_raw[adult_rank_col]
    )

else:

    comparison["adult_rank"] = (
        comparison["adult_delta_elpd"]
        .rank(
            method="min",
            ascending=False,
        )
    )


if pediatric_rank_col is not None:

    comparison["pediatric_rank"] = finite_numeric(
        comparison_raw[
            pediatric_rank_col
        ]
    )

else:

    comparison["pediatric_rank"] = (
        comparison[
            "pediatric_delta_elpd"
        ]
        .rank(
            method="min",
            ascending=False,
        )
    )


if adult_class_col is not None:

    comparison["adult_class"] = (
        comparison_raw[
            adult_class_col
        ]
        .astype(str)
    )

else:

    comparison["adult_class"] = ""


if pediatric_class_col is not None:

    comparison["pediatric_class"] = (
        comparison_raw[
            pediatric_class_col
        ]
        .astype(str)
    )

else:

    comparison["pediatric_class"] = ""


if shared_signal_col is not None:

    comparison["shared_signal"] = (
        comparison_raw[
            shared_signal_col
        ]
    )

else:

    comparison["shared_signal"] = np.nan


comparison["delta_elpd_difference"] = (
    comparison[
        "pediatric_delta_elpd"
    ]
    - comparison[
        "adult_delta_elpd"
    ]
)


comparison["absolute_delta_elpd_difference"] = (
    comparison[
        "delta_elpd_difference"
    ]
    .abs()
)


comparison["rank_shift"] = (
    comparison[
        "adult_rank"
    ]
    - comparison[
        "pediatric_rank"
    ]
)


comparison["absolute_rank_shift"] = (
    comparison[
        "rank_shift"
    ]
    .abs()
)


comparison.to_csv(
    SOURCE_DIR
    / "Figure5_harmonized_pathway_comparison.csv",
    index=False,
)


# ============================================================
# Load Step-27 supporting tables
# ============================================================

shared_raw = load_optional_csv(
    SHARED_SIGNALS_FILE
)

rank_raw = load_optional_csv(
    RANK_SHIFTS_FILE
)

class_raw = load_optional_csv(
    CLASS_FREQ_FILE
)

diagnostic_raw = load_optional_csv(
    DIAGNOSTIC_FILE
)

summary_raw = load_optional_csv(
    SUMMARY_METRICS_FILE
)


# ============================================================
# Harmonized concordance statistics
# ============================================================

valid = (
    comparison[
        [
            "adult_delta_elpd",
            "pediatric_delta_elpd",
        ]
    ]
    .dropna()
)

if len(valid) >= 3:

    rho_elpd, p_elpd = spearmanr(
        valid["adult_delta_elpd"],
        valid[
            "pediatric_delta_elpd"
        ],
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
        valid_rank[
            "pediatric_rank"
        ],
    )

else:

    rho_rank = np.nan
    p_rank = np.nan


# ============================================================
# Shared / surviving signals
# ============================================================

def build_surviving_signals():

    # --------------------------------------------
    # Prefer Step-27 explicit shared-signals file
    # --------------------------------------------

    if (
        shared_raw is not None
        and len(shared_raw) > 0
    ):

        shared_pathway_col = find_column(
            shared_raw,
            [
                "pathway",
                "pathway_name",
            ],
            required=True,
        )

        shared_adult_col = find_column(
            shared_raw,
            [
                "adult_delta_elpd",
                "delta_elpd_adult",
            ],
            required=True,
        )

        shared_ped_col = find_column(
            shared_raw,
            [
                "pediatric_delta_elpd",
                "delta_elpd_pediatric",
            ],
            required=True,
        )

        shared_signal_class_col = find_column(
            shared_raw,
            [
                "shared_signal",
            ],
            required=True,
        )

        # Use the native Step-27 definition of a replicated OU signal
        keep = (
            shared_raw[shared_signal_class_col]
            .astype(str)
            .str.strip()
            .str.lower()
            == "shared_ou_supported"
        )

        out = pd.DataFrame(
            {
                "pathway":
                    shared_raw.loc[
                        keep,
                        shared_pathway_col,
                    ].astype(str),

                "adult_delta_elpd":
                    finite_numeric(
                        shared_raw.loc[
                            keep,
                            shared_adult_col,
                        ]
                    ),

                "pediatric_delta_elpd":
                    finite_numeric(
                        shared_raw.loc[
                            keep,
                            shared_ped_col,
                        ]
                    ),
            }
        )

        print(
            "\nNative Step-27 shared OU-supported signals:",
            len(out),
        )

        return out

    raise RuntimeError(
        "Explicit Step-27 shared-signals table is required "
        "for Figure 5 validation."
    )


    # --------------------------------------------
    # Fallback:
    # shared positive OU evidence in both cohorts
    # --------------------------------------------

    warnings.warn(
        "Explicit shared-signals table unavailable. "
        "Panel C is using pathways with positive "
        "DeltaELPD in both harmonized cohorts."
    )

    return (
        comparison.loc[
            (
                comparison[
                    "adult_delta_elpd"
                ] > 0
            )
            & (
                comparison[
                    "pediatric_delta_elpd"
                ] > 0
            ),
            [
                "pathway",
                "adult_delta_elpd",
                "pediatric_delta_elpd",
            ],
        ]
        .copy()
    )


survivors = build_surviving_signals()


if len(survivors):

    survivors["mean_delta_elpd"] = (
        survivors[
            [
                "adult_delta_elpd",
                "pediatric_delta_elpd",
            ]
        ]
        .mean(
            axis=1,
            skipna=True,
        )
    )

    survivors = (
        survivors
        .sort_values(
            "mean_delta_elpd",
            ascending=False,
        )
        .reset_index(drop=True)
    )


survivors.to_csv(
    SOURCE_DIR
    / "Figure5_surviving_signals.csv",
    index=False,
)


# ============================================================
# Rank-shift table
# ============================================================

if rank_raw is not None and len(rank_raw):

    rank_pathway_col = find_column(
        rank_raw,
        [
            "pathway",
            "pathway_name",
        ],
    )

    rank_shift_col = find_column(
        rank_raw,
        [
            "rank_difference_adult_minus_pediatric",
            "rank_shift",
            "adult_pediatric_rank_shift",
            "pediatric_adult_rank_shift",
        ],
    )

    if (
        rank_pathway_col is not None
        and rank_shift_col is not None
    ):

        rank_shift_df = pd.DataFrame(
            {
                "pathway":
                    rank_raw[
                        rank_pathway_col
                    ].astype(str),

                "rank_shift":
                    finite_numeric(
                        rank_raw[
                            rank_shift_col
                        ]
                    ),
            }
        )

        rank_shift_df[
            "absolute_rank_shift"
        ] = (
            rank_shift_df[
                "rank_shift"
            ].abs()
        )

    else:

        rank_shift_df = (
            comparison[
                [
                    "pathway",
                    "rank_shift",
                    "absolute_rank_shift",
                ]
            ]
            .copy()
        )

else:

    rank_shift_df = (
        comparison[
            [
                "pathway",
                "rank_shift",
                "absolute_rank_shift",
            ]
        ]
        .copy()
    )


rank_shift_df.to_csv(
    SOURCE_DIR
    / "Figure5_rank_shifts.csv",
    index=False,
)


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(
    figsize=(14.2, 10.0)
)

# 3 panel regions separated by dedicated narrow spacer columns
gs = fig.add_gridspec(
    2,
    8,
    height_ratios=[
        1.0,
        1.0,
    ],
    width_ratios=[
        1.0, 1.0,   # A
        0.19,        # spacer A ↔ B
        1.0, 1.0,   # B / D
        0.40,        # spacer B ↔ C
        1.0, 1.0,   # C / E
    ],
    hspace=0.43,
    wspace=0.35,
)

axA = fig.add_subplot(
    gs[:, 0:2]
)

axB = fig.add_subplot(
    gs[0, 3:5]
)

axC = fig.add_subplot(
    gs[0, 6:8]
)

axD = fig.add_subplot(
    gs[1, 3:5]
)

axE = fig.add_subplot(
    gs[1, 6:8]
)


# ============================================================
# Panel A
# Harmonization funnel
# ============================================================

panel_label(
    axA,
    "A",
)

axA.set_title(
    "Deliberate harmonization stress-tests\ncohort effects",
    fontweight="bold",
    pad=10,
)

axA.set_xlim(
    0,
    1,
)

axA.set_ylim(
    0,
    1,
)

axA.axis("off")


funnel_steps = [
    (
        "Adult AML",
        "GSE116256",
    ),
    (
        "Matched longitudinal design",
        "diagnosis → follow-up pairing",
    ),
    (
        "Matched cellular support",
        "same malignant-cell threshold",
    ),
    (
        "Matched molecular\nrepresentation",
        "same 59 pathways",
    ),
    (
        "Matched dynamics",
        "same transition construction",
    ),
    (
        "Matched stochastic\nmodel",
        "reduced OU vs Brownian",
    ),
    (
        "Direct cross-cohort\nvalidation",
        "pediatric ↔ adult",
    ),
]


y_positions = np.linspace(
    0.90,
    0.10,
    len(funnel_steps),
)


for i, (
    title,
    subtitle,
) in enumerate(
    funnel_steps
):

    y = y_positions[i]

    # progressively narrower boxes
    width = (
        0.82
        - 0.055 * i
    )

    x0 = (
        0.5
        - width / 2
    )

    height = 0.085

    rect = plt.Rectangle(
        (
            x0,
            y - height / 2,
        ),
        width,
        height,
        facecolor="0.95",
        edgecolor="0.35",
        linewidth=1.0,
    )

    axA.add_patch(
        rect
    )

    axA.text(
        0.5,
        y + 0.012,
        title,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

    axA.text(
        0.5,
        y - 0.020,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.5,
        color="0.35",
    )

    if i < (
        len(funnel_steps) - 1
    ):

        next_y = y_positions[
            i + 1
        ]

        axA.annotate(
            "",
            xy=(
                0.5,
                next_y
                + height / 2,
            ),
            xytext=(
                0.5,
                y
                - height / 2,
            ),
            arrowprops=dict(
                arrowstyle="-|>",
                linewidth=1.0,
                color="0.40",
            ),
        )


axA.text(
    0.5,
    -0.015,
    "Goal: isolate reproducible pathway dynamics\nfrom cohort-specific design effects",
    transform=axA.transAxes,
    ha="center",
    va="top",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel B
# Harmonized DeltaELPD concordance
# ============================================================

panel_label(
    axB,
    "B",
)

axB.set_title(
    "Harmonized pathway-level OU evidence",
    fontweight="bold",
    pad=8,
)


x = comparison[
    "adult_delta_elpd"
]

y = comparison[
    "pediatric_delta_elpd"
]


axB.scatter(
    x,
    y,
    s=34,
    alpha=0.72,
    edgecolor="white",
    linewidth=0.45,
)


axB.axhline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.55",
)

axB.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.55",
)


xy_valid = (
    np.isfinite(x)
    & np.isfinite(y)
)


if xy_valid.any():

    values = np.concatenate(
        [
            x[xy_valid].values,
            y[xy_valid].values,
        ]
    )

    lo = np.nanmin(values)
    hi = np.nanmax(values)

    margin = (
        0.07
        * (hi - lo)
    )

    lo -= margin
    hi += margin

    axB.plot(
        [lo, hi],
        [lo, hi],
        linestyle=":",
        linewidth=1.0,
        color="0.45",
    )

    axB.set_xlim(
        lo,
        hi,
    )

    axB.set_ylim(
        lo,
        hi,
    )


axB.set_xlabel(
    r"Adult AML harmonized $\Delta$ELPD"
)

axB.set_ylabel(
    r"Pediatric AML $\Delta$ELPD"
)

clean_spines(
    axB
)


axB.text(
    0.04,
    0.95,
    rf"Spearman $\rho$ = {rho_elpd:.2f}",
    transform=axB.transAxes,
    ha="left",
    va="top",
    fontsize=8.5,
)


# Label only strongest concordant / discordant examples
label_df = (
    comparison
    .sort_values(
        "absolute_delta_elpd_difference",
        ascending=False,
    )
    .head(4)
)


label_offsets = [
    (5, 6),
    (5, -5),
    (5, 7),
    (5, -10),
]


for (_, row), offset in zip(
    label_df.iterrows(),
    label_offsets,
):

    axB.annotate(
        short_pathway_name(
            row["pathway"],
            max_length=22,
        ),
        (
            row["adult_delta_elpd"],
            row["pediatric_delta_elpd"],
        ),
        xytext=offset,
        textcoords="offset points",
        fontsize=6.8,
        ha="left",
    )


# ============================================================
# Panel C
# Shared / surviving signals
# ============================================================

panel_label(
    axC,
    "C",
)

axC.set_title(
    "Signals surviving strict harmonization",
    fontweight="bold",
    pad=8,
)


if len(survivors):

    plot_survivors = (
        survivors
        .head(
            TOP_SHARED_N
        )
        .sort_values(
            "mean_delta_elpd",
            ascending=True,
        )
    )

    ypos = np.arange(
        len(plot_survivors)
    )

    labels = [
        short_pathway_name(x)
        for x in plot_survivors[
            "pathway"
        ]
    ]


    axC.scatter(
        plot_survivors[
            "adult_delta_elpd"
        ],
        ypos - 0.10,
        s=30,
        marker="^",
        label="Adult AML",
    )


    axC.scatter(
        plot_survivors[
            "pediatric_delta_elpd"
        ],
        ypos + 0.10,
        s=30,
        marker="o",
        label="Pediatric AML",
    )


    # Connect adult/pediatric estimates
    for y0, (_, row) in zip(
        ypos,
        plot_survivors.iterrows(),
    ):

        axC.plot(
            [
                row[
                    "adult_delta_elpd"
                ],
                row[
                    "pediatric_delta_elpd"
                ],
            ],
            [
                y0,
                y0,
            ],
            linewidth=0.8,
            color="0.70",
            zorder=0,
        )


    axC.axvline(
        0,
        linestyle="--",
        linewidth=0.8,
        color="0.55",
    )


    axC.set_yticks(
        ypos
    )

    axC.set_yticklabels(
        labels
    )

    axC.set_xlabel(
        r"Harmonized $\Delta$ELPD"
    )

    axC.legend(
        frameon=False,
        loc="best",
    )


else:

    axC.text(
        0.5,
        0.5,
        "No shared signals were identified\nunder the Step-27 criterion.",
        transform=axC.transAxes,
        ha="center",
        va="center",
        fontsize=10,
    )

    axC.set_xticks([])
    axC.set_yticks([])


clean_spines(
    axC
)


# ============================================================
# Panel D
# Rank shifts under harmonization
# ============================================================

panel_label(axD, "D")
axD.set_title(
    "Harmonization reveals design-sensitive pathways",
    fontweight="bold",
    pad=10,
    x=0.60,
)


rank_plot = (
    rank_shift_df
    .sort_values(
        "absolute_rank_shift",
        ascending=False,
    )
    .head(
        TOP_SHIFT_N
    )
    .sort_values(
        "rank_shift",
        ascending=True,
    )
)


ypos = np.arange(
    len(rank_plot)
)

rank_values = (
    rank_plot[
        "rank_shift"
    ].values
)


axD.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.50",
)


for yy, value in zip(
    ypos,
    rank_values,
):

    axD.plot(
        [
            0,
            value,
        ],
        [
            yy,
            yy,
        ],
        linewidth=1.0,
        color="0.60",
    )


axD.scatter(
    rank_values,
    ypos,
    s=35,
    alpha=0.80,
    edgecolor="white",
    linewidth=0.4,
)


axD.set_yticks(
    ypos
)

axD.set_yticklabels(
    [
        short_pathway_name(x)
        for x in rank_plot[
            "pathway"
        ]
    ]
)


axD.set_xlabel(
    "Adult − pediatric harmonized rank"
)

clean_spines(
    axD
)


axD.text(
    0.02,
    0.99,
    "adult-favored",
    transform=axD.transAxes,
    ha="left",
    va="bottom",
    fontsize=7.5,
    fontweight="bold",
)


axD.text(
    0.98,
    0.99,
    "pediatric-favored",
    transform=axD.transAxes,
    ha="right",
    va="bottom",
    fontsize=7.5,
    fontweight="bold",
)


# ============================================================
# Panel E
# Validation summary
# ============================================================

panel_label(
    axE,
    "E",
)

axE.set_title(
    "What survives the methodological stress test?",
    fontweight="bold",
    pad=8,
    x=0.57,
)

axE.axis(
    "off"
)


# --------------------------------------------
# Build summary values
# --------------------------------------------

n_pathways = len(
    comparison
)

n_survivors = len(
    survivors
)

n_positive_both = int(
    (
        (
            comparison[
                "adult_delta_elpd"
            ] > 0
        )
        & (
            comparison[
                "pediatric_delta_elpd"
            ] > 0
        )
    )
    .sum()
)

median_abs_diff = (
    comparison[
        "absolute_delta_elpd_difference"
    ]
    .median()
)


summary_lines = [
    (
        "Pathways tested",
        f"{n_pathways}",
    ),
    (
        "Shared OU-supported signals",
        f"{n_survivors}",
    ),
    (
        "OU-favored in both cohorts",
        f"{n_positive_both}",
    ),
    (
        "Harmonized ΔELPD concordance",
        rf"ρ = {rho_elpd:.2f}",
    ),
    (
        "Harmonized rank concordance",
        rf"ρ = {rho_rank:.2f}",
    ),
    (
        "Median |pediatric − adult ΔELPD|",
        f"{median_abs_diff:.2f}",
    ),
]


y0 = 0.87
dy = 0.125


for i, (
    label,
    value,
) in enumerate(
    summary_lines
):

    y = (
        y0
        - i * dy
    )

    axE.text(
        0.05,
        y,
        label,
        transform=axE.transAxes,
        ha="left",
        va="center",
        fontsize=8.5,
        color="0.35",
    )

    axE.text(
        0.95,
        y,
        value,
        transform=axE.transAxes,
        ha="right",
        va="center",
        fontsize=12,
        fontweight="bold",
    )

    if i < (
        len(summary_lines) - 1
    ):

        axE.plot(
            [
                0.05,
                0.95,
            ],
            [
                y - 0.058,
                y - 0.058,
            ],
            transform=axE.transAxes,
            linewidth=0.6,
            color="0.88",
        )


axE.text(
    0.5,
    0.04,
    "Validation asks which conclusions persist after\nmatching cohort construction and model design.",
    transform=axE.transAxes,
    ha="center",
    va="bottom",
    fontsize=7.7,
    color="0.35",
    wrap=True,
)


# ============================================================
# Overall title
# ============================================================

fig.suptitle(
    "A harmonized cross-cohort analysis stress-tests pathway dynamical signals",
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
    "Unlike Figure 4, Figure 5 deliberately aligns longitudinal pairing, "
    "malignant-cell support, pathway representation, transition construction, "
    "and OU/Brownian modeling before pediatric–adult comparison.",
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

plt.close(
    fig
)


# ============================================================
# Console summary
# ============================================================

print("\n" + "=" * 72)
print("FIGURE 5 GENERATED")
print("=" * 72)

print(
    f"{OUTPUT_STEM}.png"
)

print(
    f"{OUTPUT_STEM}.pdf"
)

print(
    f"{OUTPUT_STEM}.svg"
)


print("\nSource data:")
print(
    SOURCE_DIR
)


print("\nHarmonized DeltaELPD concordance:")

print(
    f"Spearman rho = {rho_elpd:.4f}, "
    f"p = {p_elpd:.4g}"
)


print("\nHarmonized rank concordance:")

print(
    f"Spearman rho = {rho_rank:.4f}, "
    f"p = {p_rank:.4g}"
)


print("\nShared / surviving signals:")

if len(survivors):

    print(
        survivors[
            [
                "pathway",
                "adult_delta_elpd",
                "pediatric_delta_elpd",
            ]
        ]
        .head(
            20
        )
        .to_string(
            index=False
        )
    )

else:

    print(
        "No surviving signals identified."
    )


print("\nLargest harmonized rank shifts:")

print(
    rank_shift_df
    .sort_values(
        "absolute_rank_shift",
        ascending=False,
    )
    .head(15)
    .to_string(
        index=False
    )
)
