"""
Figure 6. Systematic dynamical screening prioritizes reproducible
pathway control candidates

33_figure6_systematic_pathway_prioritization.py

Scientific purpose
------------------
This figure does NOT begin with NF-kB.

Instead:

    59 pathways screened
        ↓
    OU-supported pathways identified
        ↓
    cross-cohort reproducibility tested
        ↓
    diagnostic robustness evaluated
        ↓
    shared dynamical candidates prioritized
        ↓
    NF-kB emerges among leading shared candidates

The final panel introduces a translational hypothesis:

Evolutionarily constrained pathways may represent control points whose
perturbation changes the stability of malignant cellular states.

IMPORTANT
---------
OU evidence does NOT establish druggability, therapeutic efficacy,
causality, or essentiality.

Primary input
-------------
cross_cohort/27_pediatric_adult_harmonized_comparison/
    pediatric_adult_harmonized_pathway_comparison.csv

Outputs
-------
figures/Figure6_Systematic_Pathway_Prioritization.png
figures/Figure6_Systematic_Pathway_Prioritization.pdf
figures/Figure6_Systematic_Pathway_Prioritization.svg

figures/Figure6_source_data/
    Figure6_shared_candidate_ranking.csv
    Figure6_screen_summary.csv
    Figure6_NFKB_summary.csv

Run
---
conda activate tme_ou

/Molecular_Pathways_OU_Levy_Model

MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
python 33_figure6_systematic_pathway_prioritization.py
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(
    "/Users/seung-hwan.kim/Desktop/Molecular_Pathways_OU_Levy_Model"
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

OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_STEM = (
    OUTPUT_DIR
    / "Figure6_Systematic_Pathway_Prioritization"
)

SOURCE_DIR = (
    OUTPUT_DIR
    / "Figure6_source_data"
)

SOURCE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

NFKB_KEY = "nfkb_signaling"

TOP_DUMBBELL_N = 8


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


def parse_bool_series(series):
    """
    Robustly parse Boolean-like values from CSV files.
    """

    def parse_one(x):

        if pd.isna(x):
            return np.nan

        if isinstance(x, (bool, np.bool_)):
            return bool(x)

        s = str(x).strip().lower()

        if s in {
            "true",
            "t",
            "1",
            "yes",
            "y",
        }:
            return True

        if s in {
            "false",
            "f",
            "0",
            "no",
            "n",
        }:
            return False

        return np.nan

    return series.apply(parse_one)


def find_column(
    df,
    candidates,
    required=False,
):

    normalized = {
        normalize_name(c): c
        for c in df.columns
    }

    # Exact normalized match
    for candidate in candidates:

        key = normalize_name(candidate)

        if key in normalized:
            return normalized[key]

    # Partial normalized match
    for candidate in candidates:

        key = normalize_name(candidate)

        for norm, original in normalized.items():

            if (
                key in norm
                or norm in key
            ):
                return original

    if required:

        raise KeyError(
            "\nCould not identify required column.\n"
            f"Candidates: {candidates}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    return None


def panel_label(
    ax,
    label,
    x=-0.12,
    y=1.07,
):

    ax.text(
        x,
        y,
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
        .replace("G2m", "G2/M")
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
        .replace("Prc2 Ezh2", "PRC2/EZH2")
        .replace("Dna", "DNA")
        .replace("Rna", "RNA")
    )


def short_pathway_name(
    name,
    max_length=28,
):

    label = pretty_pathway_name(
        name
    )

    if len(label) <= max_length:
        return label

    return (
        label[: max_length - 1]
        + "…"
    )


# ============================================================
# Load Step-27 comparison
# ============================================================

if not COMPARISON_FILE.exists():

    raise FileNotFoundError(
        "Missing Step-27 harmonized comparison:\n"
        f"{COMPARISON_FILE}"
    )


raw = pd.read_csv(
    COMPARISON_FILE
)


print("\n" + "=" * 72)
print("FIGURE 6: SYSTEMATIC PATHWAY PRIORITIZATION")
print("=" * 72)

print("\nRows:")
print(len(raw))

print("\nColumns:")
print(list(raw.columns))


# ============================================================
# Column detection
# ============================================================

pathway_col = find_column(
    raw,
    [
        "pathway",
        "pathway_name",
    ],
    required=True,
)


adult_delta_col = find_column(
    raw,
    [
        "adult_delta_elpd",
        "delta_elpd_adult",
    ],
    required=True,
)


pediatric_delta_col = find_column(
    raw,
    [
        "pediatric_delta_elpd",
        "delta_elpd_pediatric",
    ],
    required=True,
)


adult_rank_col = find_column(
    raw,
    [
        "adult_ou_rank",
        "adult_rank",
    ],
)


pediatric_rank_col = find_column(
    raw,
    [
        "pediatric_ou_rank",
        "pediatric_rank",
    ],
)


shared_signal_col = find_column(
    raw,
    [
        "shared_signal",
    ],
    required=True,
)


both_strict_col = find_column(
    raw,
    [
        "both_strict_diagnostic_pass",
    ],
)


both_sampling_col = find_column(
    raw,
    [
        "both_sampling_pass",
    ],
)


both_psis_col = find_column(
    raw,
    [
        "both_psis_caution_or_better",
    ],
)


adult_diag_col = find_column(
    raw,
    [
        "adult_diagnostic_status",
    ],
)


pediatric_diag_col = find_column(
    raw,
    [
        "pediatric_diagnostic_status",
    ],
)


# ============================================================
# Standardize table
# ============================================================

df = pd.DataFrame()


df["pathway"] = (
    raw[pathway_col]
    .astype(str)
)


df["_pathway_key"] = (
    df["pathway"]
    .map(normalize_name)
)


df["adult_delta_elpd"] = (
    finite_numeric(
        raw[adult_delta_col]
    )
)


df["pediatric_delta_elpd"] = (
    finite_numeric(
        raw[pediatric_delta_col]
    )
)


# Native OU ranks
if adult_rank_col is not None:

    df["adult_rank"] = finite_numeric(
        raw[adult_rank_col]
    )

else:

    df["adult_rank"] = (
        df["adult_delta_elpd"]
        .rank(
            method="min",
            ascending=False,
        )
    )


if pediatric_rank_col is not None:

    df["pediatric_rank"] = finite_numeric(
        raw[pediatric_rank_col]
    )

else:

    df["pediatric_rank"] = (
        df["pediatric_delta_elpd"]
        .rank(
            method="min",
            ascending=False,
        )
    )


df["shared_signal"] = (
    raw[shared_signal_col]
    .astype(str)
    .str.strip()
)


# Diagnostics
if both_strict_col is not None:

    df["both_strict_diagnostic_pass"] = (
        parse_bool_series(
            raw[both_strict_col]
        )
    )

else:

    df[
        "both_strict_diagnostic_pass"
    ] = np.nan


if both_sampling_col is not None:

    df["both_sampling_pass"] = (
        parse_bool_series(
            raw[both_sampling_col]
        )
    )

else:

    df["both_sampling_pass"] = np.nan


if both_psis_col is not None:

    df[
        "both_psis_caution_or_better"
    ] = (
        parse_bool_series(
            raw[both_psis_col]
        )
    )

else:

    df[
        "both_psis_caution_or_better"
    ] = np.nan


if adult_diag_col is not None:

    df["adult_diagnostic_status"] = (
        raw[adult_diag_col]
        .astype(str)
    )

else:

    df["adult_diagnostic_status"] = ""


if pediatric_diag_col is not None:

    df[
        "pediatric_diagnostic_status"
    ] = (
        raw[pediatric_diag_col]
        .astype(str)
    )

else:

    df[
        "pediatric_diagnostic_status"
    ] = ""


# ============================================================
# Define screen stages
# ============================================================

df["ou_favored_both"] = (
    (df["adult_delta_elpd"] > 0)
    &
    (
        df[
            "pediatric_delta_elpd"
        ] > 0
    )
)


df["shared_ou_supported"] = (
    df["shared_signal"]
    .str.lower()
    == "shared_ou_supported"
)


# ============================================================
# Diagnostic annotation
# ============================================================

def diagnostic_category(row):
    """
    Diagnostic status is used as an annotation, not as a new
    pathway-selection rule.
    """

    strict = row[
        "both_strict_diagnostic_pass"
    ]

    sampling = row[
        "both_sampling_pass"
    ]

    psis = row[
        "both_psis_caution_or_better"
    ]

    if pd.notna(strict) and bool(strict):
        return "Strict diagnostic pass"

    if (
        pd.notna(sampling)
        and bool(sampling)
        and pd.notna(psis)
        and bool(psis)
    ):
        return "Sampling pass / PSIS caution"

    return "Diagnostic caution"


df["diagnostic_category"] = (
    df.apply(
        diagnostic_category,
        axis=1,
    )
)


# ============================================================
# Shared candidate prioritization
# ============================================================

shared = (
    df.loc[
        df["shared_ou_supported"]
    ]
    .copy()
)


if len(shared) == 0:

    raise RuntimeError(
        "No native shared_OU_supported pathways "
        "were identified."
    )


# ------------------------------------------------------------
# Descriptive shared-evidence summary
#
# IMPORTANT:
# This is NOT a new statistical test or constraint classifier.
#
# It simply summarizes the magnitude of OU evidence across
# the two harmonized cohorts for visualization/prioritization.
# ------------------------------------------------------------

shared["mean_shared_delta_elpd"] = (
    shared[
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


shared["minimum_shared_delta_elpd"] = (
    shared[
        [
            "adult_delta_elpd",
            "pediatric_delta_elpd",
        ]
    ]
    .min(
        axis=1,
        skipna=True,
    )
)


shared = (
    shared
    .sort_values(
        [
            "mean_shared_delta_elpd",
            "minimum_shared_delta_elpd",
        ],
        ascending=[
            False,
            False,
        ],
    )
    .reset_index(
        drop=True
    )
)


shared[
    "shared_candidate_rank"
] = (
    np.arange(
        len(shared)
    )
    + 1
)


# ============================================================
# NF-kB summary
# ============================================================

nfkb = shared.loc[
    shared["_pathway_key"]
    == NFKB_KEY
].copy()


if len(nfkb) == 0:

    warnings.warn(
        "NF-kB signaling was not present in the "
        "native shared_OU_supported set."
    )

    nfkb_row = None

else:

    nfkb_row = nfkb.iloc[0]


# ============================================================
# Save source data
# ============================================================

shared.to_csv(
    SOURCE_DIR
    / "Figure6_shared_candidate_ranking.csv",
    index=False,
)


screen_summary = pd.DataFrame(
    {
        "stage": [
            "Pathways screened",
            "OU-favored in both cohorts",
            "Shared OU-supported signals",
            "Shared signals with strict diagnostic pass",
        ],
        "n_pathways": [
            len(df),
            int(
                df[
                    "ou_favored_both"
                ].sum()
            ),
            len(shared),
            int(
                (
                    shared[
                        "both_strict_diagnostic_pass"
                    ]
                    == True
                ).sum()
            ),
        ],
    }
)


screen_summary.to_csv(
    SOURCE_DIR
    / "Figure6_screen_summary.csv",
    index=False,
)


if nfkb_row is not None:

    pd.DataFrame(
        [
            nfkb_row
        ]
    ).to_csv(
        SOURCE_DIR
        / "Figure6_NFKB_summary.csv",
        index=False,
    )


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(
    figsize=(15.2, 9.8)
)


# Dedicated spacer columns
gs = fig.add_gridspec(
    2,
    10,
    height_ratios=[1.0, 0.95],
    width_ratios=[
        1.0, 1.0,       # A
        0.60,            # A ↔ B spacer

        1.0, 1.0,       # B / D
        0.60,            # B ↔ C spacer

        1.0, 1.0,       # C / E
        0.08, 0.08,     # outer breathing room
    ],
    hspace=0.55,
    wspace=0.28,
)

axA = fig.add_subplot(gs[:, 0:2])
axB = fig.add_subplot(gs[0, 3:5])
axC = fig.add_subplot(gs[0, 6:8])
axD = fig.add_subplot(gs[1, 3:5])
axE = fig.add_subplot(gs[1, 6:8])


# ============================================================
# Panel A
# Systematic screen
# ============================================================

panel_label(
    axA,
    "A",
    x=-0.13,
)


axA.set_title(
    "Unbiased dynamical screening precedes\ncandidate selection",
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

axA.axis(
    "off"
)


n_screened = len(df)

n_ou_both = int(
    df[
        "ou_favored_both"
    ].sum()
)

n_shared = len(
    shared
)

n_strict_shared = int(
    (
        shared[
            "both_strict_diagnostic_pass"
        ]
        == True
    ).sum()
)


pipeline_steps = [
    (
        "Systematic pathway screen",
        f"{n_screened} pathways",
    ),
    (
        "OU evidence evaluated",
        f"{n_ou_both} OU-favored in both cohorts",
    ),
    (
        "Cross-cohort reproducibility",
        f"{n_shared} shared OU-supported signals",
    ),
    (
        "Diagnostic robustness tested",
        f"{n_strict_shared}/{n_shared} strict diagnostic pass",
    ),
    (
        "Shared candidates prioritized",
        "cross-cohort OU evidence\n+ diagnostics annotated",
    ),
    (
        "Mechanistic hypotheses\ngenerated",
        "candidate control pathways",
    ),
]


y_positions = np.linspace(
    0.88,
    0.17,
    len(pipeline_steps),
)


for i, (
    title,
    subtitle,
) in enumerate(
    pipeline_steps
):

    y = y_positions[i]

    width = (
        0.82
        - 0.045 * i
    )

    height = 0.095

    x0 = (
        0.5
        - width / 2
    )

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
        y + 0.014,
        title,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
    )


    axA.text(
        0.5,
        y - 0.022,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.4,
        color="0.35",
    )


    if i < len(
        pipeline_steps
    ) - 1:

        next_y = (
            y_positions[
                i + 1
            ]
        )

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
    0.055,
    "Candidates emerge from the screen; "
    "they are not selected a priori.",
    ha="center",
    va="center",
    fontsize=8,
    fontweight="bold",
)


# ============================================================
# Panel B
# Shared-candidate prioritization spectrum
# ============================================================

panel_label(
    axB,
    "B",
)


axB.set_title(
    "Shared dynamical candidates form\na prioritization spectrum",
    fontweight="bold",
    pad=8,
)


plot_b = (
    shared
    .sort_values(
        "mean_shared_delta_elpd",
        ascending=True,
    )
    .copy()
)


ypos = np.arange(
    len(plot_b)
)


# stems
for yy, (_, row) in zip(
    ypos,
    plot_b.iterrows(),
):

    axB.plot(
        [
            0,
            row[
                "mean_shared_delta_elpd"
            ],
        ],
        [
            yy,
            yy,
        ],
        linewidth=1.0,
        color="0.72",
        zorder=0,
    )


# diagnostic groups
strict = (
    plot_b[
        "diagnostic_category"
    ]
    == "Strict diagnostic pass"
)


caution = ~strict


axB.scatter(
    plot_b.loc[
        caution,
        "mean_shared_delta_elpd",
    ],
    ypos[caution.values],
    s=38,
    facecolor="white",
    edgecolor="0.25",
    linewidth=1.0,
    label="Diagnostic caution",
    zorder=3,
)


axB.scatter(
    plot_b.loc[
        strict,
        "mean_shared_delta_elpd",
    ],
    ypos[strict.values],
    s=38,
    edgecolor="white",
    linewidth=0.4,
    label="Strict diagnostic pass",
    zorder=3,
)


# Highlight NF-kB separately
nfkb_mask_b = (
    plot_b[
        "_pathway_key"
    ]
    == NFKB_KEY
)


if nfkb_mask_b.any():

    nfkb_y = ypos[
        nfkb_mask_b.values
    ][0]

    nfkb_x = (
        plot_b.loc[
            nfkb_mask_b,
            "mean_shared_delta_elpd",
        ]
        .iloc[0]
    )

    axB.scatter(
        [nfkb_x],
        [nfkb_y],
        s=95,
        marker="D",
        facecolor="none",
        edgecolor="black",
        linewidth=1.4,
        zorder=5,
    )


axB.set_yticks(
    ypos
)


axB.set_yticklabels(
    [
        short_pathway_name(
            x,
            max_length=24,
        )
        for x in plot_b[
            "pathway"
        ]
    ]
)


# Bold NF-kB tick label only
for tick, key in zip(
    axB.get_yticklabels(),
    plot_b["_pathway_key"],
):

    if key == NFKB_KEY:
        tick.set_fontweight(
            "bold"
        )


axB.set_xlabel(
    "Mean harmonized ΔELPD across cohorts"
)


axB.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.50",
)


clean_spines(
    axB
)


axB.legend(
    frameon=False,
    loc="lower right",
    fontsize=7,
)


axB.text(
    0.5,
    -0.18,
    "Mean ΔELPD is used only as a descriptive "
    "cross-cohort prioritization summary.",
    transform=axB.transAxes,
    ha="center",
    fontsize=7.2,
    color="0.35",
)


# ============================================================
# Panel C
# Adult/pediatric evidence for top shared candidates
# ============================================================

panel_label(
    axC,
    "C",
)


axC.set_title(
    "Leading candidates retain OU\nsupport across cohorts",
    fontweight="bold",
    pad=8,
)


plot_c = (
    shared
    .head(
        TOP_DUMBBELL_N
    )
    .sort_values(
        "mean_shared_delta_elpd",
        ascending=True,
    )
)


ypos = np.arange(
    len(plot_c)
)


for yy, (_, row) in zip(
    ypos,
    plot_c.iterrows(),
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
            yy,
            yy,
        ],
        linewidth=0.9,
        color="0.72",
        zorder=0,
    )


axC.scatter(
    plot_c[
        "adult_delta_elpd"
    ],
    ypos - 0.08,
    marker="^",
    s=34,
    label="Adult AML",
)


axC.scatter(
    plot_c[
        "pediatric_delta_elpd"
    ],
    ypos + 0.08,
    marker="o",
    s=34,
    label="Pediatric AML",
)


axC.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.50",
)


axC.set_yticks(
    ypos
)


axC.set_yticklabels(
    [
        short_pathway_name(
            x,
            max_length=24,
        )
        for x in plot_c[
            "pathway"
        ]
    ]
)


for tick, key in zip(
    axC.get_yticklabels(),
    plot_c["_pathway_key"],
):

    if key == NFKB_KEY:
        tick.set_fontweight(
            "bold"
        )


axC.set_xlabel(
    "Harmonized ΔELPD"
)


clean_spines(
    axC
)


axC.legend(
    frameon=False,
    loc="lower right",
)


# ============================================================
# Panel D
# NF-kB evidence card
# ============================================================

panel_label(
    axD,
    "D",
)


axD.set_title(
    "NF-κB emerges from the screen\nas a leading shared candidate",
    fontweight="bold",
    pad=8,
)


axD.axis(
    "off"
)


if nfkb_row is not None:

    nfkb_rank = int(
        nfkb_row[
            "shared_candidate_rank"
        ]
    )

    adult_delta = float(
        nfkb_row[
            "adult_delta_elpd"
        ]
    )

    pediatric_delta = float(
        nfkb_row[
            "pediatric_delta_elpd"
        ]
    )

    adult_rank = (
        int(
            nfkb_row[
                "adult_rank"
            ]
        )
        if pd.notna(
            nfkb_row[
                "adult_rank"
            ]
        )
        else None
    )

    pediatric_rank = (
        int(
            nfkb_row[
                "pediatric_rank"
            ]
        )
        if pd.notna(
            nfkb_row[
                "pediatric_rank"
            ]
        )
        else None
    )

    diagnostic_text = str(
        nfkb_row[
            "diagnostic_category"
        ]
    )


    card_rows = [
        (
            "Shared-candidate rank",
            f"{nfkb_rank} of {len(shared)}",
        ),
        (
            "Pediatric ΔELPD",
            f"{pediatric_delta:.2f}",
        ),
        (
            "Adult ΔELPD",
            f"{adult_delta:.2f}",
        ),
        (
            "Pediatric OU rank",
            (
                str(
                    pediatric_rank
                )
                if pediatric_rank
                is not None
                else "NA"
            ),
        ),
        (
            "Adult OU rank",
            (
                str(
                    adult_rank
                )
                if adult_rank
                is not None
                else "NA"
            ),
        ),
        (
            "Diagnostics",
            diagnostic_text,
        ),
    ]


    y0 = 0.88
    dy = 0.125
    
    for i, (label, value) in enumerate(card_rows):
    
        yy = y0 - i * dy
    
        # Left-hand label
        axD.text(
            0.04,
            yy,
            label,
            transform=axD.transAxes,
            ha="left",
            va="center",
            fontsize=8.3,
            color="0.35",
        )
    
        # Right-hand value
        if label == "Diagnostics":
            value_x = 0.94
            value_size = 9.2
        else:
            value_x = 0.96
            value_size = 10.5
    
        axD.text(
            value_x,
            yy,
            value,
            transform=axD.transAxes,
            ha="right",
            va="center",
            fontsize=value_size,
            fontweight="bold",
            color="black",
        )
    
        # Separator line
        if i < len(card_rows) - 1:
            axD.plot(
                [0.04, 0.96],
                [yy - 0.055, yy - 0.055],
                transform=axD.transAxes,
                linewidth=0.6,
                color="0.88",
            )


    axD.text(
        0.5,
        0.045,
        "NF-κB was not preselected; its priority "
        "emerges from systematic cross-cohort screening.",
        transform=axD.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="0.35",
        wrap=True,
    )


else:

    axD.text(
        0.5,
        0.5,
        "NF-κB was not classified as a native\n"
        "shared OU-supported signal.",
        transform=axD.transAxes,
        ha="center",
        va="center",
        fontsize=10,
    )


# ============================================================
# Panel E
# Translational hypothesis
# ============================================================

panel_label(
    axE,
    "E",
)


axE.set_title(
    "Constrained pathways motivate\na testable state-control hypothesis",
    fontweight="bold",
    pad=8,
)


axE.set_xlim(
    -2.6,
    2.6,
)

axE.set_ylim(
    -0.25,
    1.65,
)

axE.axis(
    "off"
)


# ------------------------------------------------------------
# Left: relatively stable malignant-state landscape
# ------------------------------------------------------------

x_left = np.linspace(
    -2.3,
    -0.3,
    200,
)

center_left = -1.3

potential_left = (
    0.36
    * (
        x_left
        - center_left
    ) ** 2
    + 0.20
)


axE.plot(
    x_left,
    potential_left,
    linewidth=1.8,
)


# state point
axE.scatter(
    [
        center_left
    ],
    [
        0.20
    ],
    s=70,
    zorder=4,
)


axE.text(
    center_left,
    0.03,
    "stable malignant\npathway state",
    ha="center",
    va="top",
    fontsize=8,
)


axE.text(
    center_left,
    1.25,
    "constrained state",
    ha="center",
    fontsize=8.5,
    fontweight="bold",
)


# ------------------------------------------------------------
# Perturbation / control-point hypothesis
# ------------------------------------------------------------

axE.annotate(
    "",
    xy=(
        0.55,
        0.72,
    ),
    xytext=(
        -0.35,
        0.72,
    ),
    arrowprops=dict(
        arrowstyle="-|>",
        linewidth=1.5,
        color="0.35",
    ),
)


axE.text(
    0.10,
    0.82,
    "perturb candidate\ncontrol pathway",
    ha="center",
    fontsize=8,
    fontweight="bold",
)


# ------------------------------------------------------------
# Right: altered landscape
# ------------------------------------------------------------

x_right = np.linspace(
    0.55,
    2.35,
    200,
)

center_right = 1.65

potential_right = (
    0.16
    * (
        x_right
        - center_right
    ) ** 2
    + 0.34
)


axE.plot(
    x_right,
    potential_right,
    linewidth=1.8,
)


axE.scatter(
    [
        center_right
    ],
    [
        0.34
    ],
    s=70,
    facecolor="white",
    edgecolor="black",
    linewidth=1.0,
    zorder=4,
)


axE.text(
    center_right,
    0.14,
    "altered state\nstability",
    ha="center",
    va="top",
    fontsize=8,
)


axE.text(
    center_right,
    1.25,
    "perturbed landscape",
    ha="center",
    fontsize=8.5,
    fontweight="bold",
)


# ------------------------------------------------------------
# Hypothesis statement
# ------------------------------------------------------------

axE.text(
    0.5,
    -0.12,
    "Hypothesis: perturbing evolutionarily constrained pathway\n"
    "control points may alter the stability of malignant cellular states.",
    transform=axE.transAxes,
    ha="center",
    va="top",
    fontsize=8,
    fontweight="bold",
    wrap=True,
)


axE.text(
    0.5,
    -0.25,
    "OU support prioritizes hypotheses; it does not by itself\n"
    "establish causality, druggability, or therapeutic efficacy.",
    transform=axE.transAxes,
    ha="center",
    va="top",
    fontsize=7.3,
    color="0.35",
    wrap=True,
)


# ============================================================
# Overall title
# ============================================================

fig.suptitle(
    "Systematic dynamical screening prioritizes reproducible pathway control candidates",
    fontsize=15,
    fontweight="bold",
    y=0.995,
)


# ============================================================
# Figure footer
# ============================================================

fig.text(
    0.5,
    0.0,
    "Candidate prioritization follows the full pathway screen and "
    "harmonized cross-cohort validation; NF-κB is shown as an emergent "
    "example rather than an a priori target.",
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
print("FIGURE 6 GENERATED")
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


print("\nScreen summary:")

print(
    screen_summary.to_string(
        index=False
    )
)


print(
    "\nNative shared OU-supported pathways:",
    len(shared),
)


print("\nShared candidate prioritization:")

print(
    shared[
        [
            "shared_candidate_rank",
            "pathway",
            "adult_delta_elpd",
            "pediatric_delta_elpd",
            "mean_shared_delta_elpd",
            "minimum_shared_delta_elpd",
            "diagnostic_category",
        ]
    ]
    .to_string(
        index=False
    )
)


if nfkb_row is not None:

    print("\nNF-kB summary:")

    print(
        pd.DataFrame(
            [nfkb_row]
        )[
            [
                "shared_candidate_rank",
                "pathway",
                "adult_delta_elpd",
                "pediatric_delta_elpd",
                "adult_rank",
                "pediatric_rank",
                "mean_shared_delta_elpd",
                "diagnostic_category",
            ]
        ]
        .to_string(
            index=False
        )
    )
