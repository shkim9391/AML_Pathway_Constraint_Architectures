"""
22_plot_adult_vs_pediatric_constraint_spectra.py

Create two publication-ready figures comparing adult and pediatric AML
pathway constraint spectra.

Figure A: pathways ordered by adult ranking in both panels
    - makes pathway-specific class changes easiest to see

Figure B: each cohort ordered by its own ranking
    - shows the internal constraint spectrum of each cohort

Inputs
------
Adult:
GSE116256/outputs/15_OU_vs_Brownian/malignant_ge10/
adult_AML_malignant_ge10_pathway_constraint_spectrum.csv

Pediatric:
GSE235063/outputs/20_GSE235063_reduced_OU_vs_Brownian/malignant_ge20/
pediatric_AML_malignant_ge20_pathway_constraint_spectrum.csv

Outputs
-------
GSE235063/outputs/22_adult_vs_pediatric_constraint_spectra/
├── Figure_adult_ranked_constraint_spectra.png
├── Figure_adult_ranked_constraint_spectra.pdf
├── Figure_cohort_specific_ranked_constraint_spectra.png
├── Figure_cohort_specific_ranked_constraint_spectra.pdf
└── figure_pathway_order_tables.xlsx

Run
---
/Molecular_Pathways_OU_Levy_Model

python GSE235063/22_plot_adult_vs_pediatric_constraint_spectra.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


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

OUT_DIR = (
    PROJECT_ROOT
    / "GSE235063"
    / "outputs"
    / "22_adult_vs_pediatric_constraint_spectra"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Deliberately color-blind-friendly and consistent across figures.
CLASS_COLORS = {
    "strong": "#D55E00",
    "weak": "#0072B2",
    "indeterminate": "#BDBDBD",
}

CLASS_LABELS = {
    "strong": "Strongly constrained",
    "weak": "Weakly constrained",
    "indeterminate": "Indeterminate / influential",
}

CLASS_RANK = {
    "strong": 0,
    "weak": 1,
    "indeterminate": 2,
}

BAR_HEIGHT = 0.78
FIGURE_WIDTH = 12.5
DPI = 300


def normalize_constraint_class(value: object) -> str:
    text = str(value).strip().lower()

    if text == "strongly_constrained":
        return "strong"

    if text == "weakly_constrained":
        return "weak"

    # All unresolved, influential, drift-like, unreliable, or
    # OU-disfavored classes are grouped as indeterminate for this figure.
    return "indeterminate"


def load_spectrum(
    path: Path,
    cohort: str,
) -> pd.DataFrame:
    if not path.exists():
        sys.exit(
            f"ERROR: Missing {cohort} spectrum:\n{path}"
        )

    frame = pd.read_csv(path)

    required = {
        "pathway",
        "constraint_class",
        "constraint_score",
        "delta_elpd_OU_minus_BM",
        "prob_theta_gt_threshold",
    }

    missing = required.difference(
        frame.columns
    )

    if missing:
        sys.exit(
            f"ERROR: {cohort} spectrum is missing columns:\n"
            + ", ".join(sorted(missing))
        )

    frame = frame.copy()

    frame["display_class"] = (
        frame["constraint_class"]
        .map(normalize_constraint_class)
    )

    frame["class_rank"] = (
        frame["display_class"]
        .map(CLASS_RANK)
        .astype(int)
    )

    numeric_columns = [
        "constraint_score",
        "delta_elpd_OU_minus_BM",
        "prob_theta_gt_threshold",
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame["cohort"] = cohort

    return frame


def rank_spectrum(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Rank pathways by:
    1. displayed constraint class
    2. constraint score
    3. delta ELPD
    4. posterior probability of theta above threshold
    5. pathway name
    """
    return (
        frame.sort_values(
            [
                "class_rank",
                "constraint_score",
                "delta_elpd_OU_minus_BM",
                "prob_theta_gt_threshold",
                "pathway",
            ],
            ascending=[
                True,
                False,
                False,
                False,
                True,
            ],
        )
        .reset_index(drop=True)
        .assign(
            spectrum_rank=lambda x:
            np.arange(1, len(x) + 1)
        )
    )


def prepare_shared_pathways(
    adult: pd.DataFrame,
    pediatric: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    shared = sorted(
        set(adult["pathway"])
        .intersection(
            pediatric["pathway"]
        )
    )

    if not shared:
        sys.exit(
            "ERROR: No shared pathways were found."
        )

    adult_shared = adult.loc[
        adult["pathway"].isin(shared)
    ].copy()

    pediatric_shared = pediatric.loc[
        pediatric["pathway"].isin(shared)
    ].copy()

    return adult_shared, pediatric_shared


def add_class_backgrounds(
    ax: plt.Axes,
    ordered: pd.DataFrame,
) -> None:
    """
    Add subtle background bands to clarify class blocks.
    """
    classes = ordered[
        "display_class"
    ].tolist()

    if not classes:
        return

    start = 0
    current = classes[0]

    for index in range(
        1,
        len(classes) + 1,
    ):
        at_end = index == len(classes)
        changed = (
            not at_end
            and classes[index] != current
        )

        if at_end or changed:
            ax.axhspan(
                start - 0.5,
                index - 0.5,
                color=CLASS_COLORS[current],
                alpha=0.045,
                linewidth=0,
                zorder=0,
            )

            if not at_end:
                ax.axhline(
                    index - 0.5,
                    linewidth=0.8,
                    color="#666666",
                    alpha=0.5,
                    zorder=1,
                )

                start = index
                current = classes[index]


def plot_panel(
    ax: plt.Axes,
    ordered: pd.DataFrame,
    title: str,
    show_ylabels: bool,
) -> None:
    y = np.arange(
        len(ordered)
    )

    colors = (
        ordered["display_class"]
        .map(CLASS_COLORS)
        .tolist()
    )

    # Equal-length bars encode class membership only.
    ax.barh(
        y,
        np.ones(len(ordered)),
        height=BAR_HEIGHT,
        color=colors,
        edgecolor="white",
        linewidth=0.45,
        zorder=2,
    )

    add_class_backgrounds(
        ax,
        ordered,
    )

    ax.set_xlim(
        0,
        1.0,
    )

    ax.set_ylim(
        len(ordered) - 0.5,
        -0.5,
    )

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=12,
    )

    ax.set_xticks([])

    ax.set_yticks(y)

    if show_ylabels:
        ax.set_yticklabels(
            ordered["pathway"],
            fontsize=7.2,
        )
    else:
        ax.set_yticklabels([])

    ax.tick_params(
        axis="y",
        length=0,
        pad=3,
    )

    for spine in [
        "top",
        "right",
        "bottom",
        "left",
    ]:
        ax.spines[spine].set_visible(
            False
        )


def legend_handles() -> list[Patch]:
    return [
        Patch(
            facecolor=CLASS_COLORS[key],
            edgecolor="none",
            label=CLASS_LABELS[key],
        )
        for key in [
            "strong",
            "weak",
            "indeterminate",
        ]
    ]


def save_figure(
    figure: plt.Figure,
    stem: str,
) -> None:
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"

    figure.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    print(
        f"Saved: {png_path}"
    )

    print(
        f"Saved: {pdf_path}"
    )


def plot_adult_ranked(
    adult_ranked: pd.DataFrame,
    pediatric: pd.DataFrame,
) -> pd.DataFrame:
    adult_order = (
        adult_ranked["pathway"]
        .tolist()
    )

    pediatric_aligned = (
        pediatric.set_index("pathway")
        .loc[adult_order]
        .reset_index()
    )

    adult_aligned = (
        adult_ranked.set_index("pathway")
        .loc[adult_order]
        .reset_index()
    )

    n_pathways = len(adult_order)

    figure_height = max(
        13.5,
        0.235 * n_pathways,
    )

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(
            FIGURE_WIDTH,
            figure_height,
        ),
        sharey=True,
        gridspec_kw={
            "wspace": 0.06,
        },
    )

    plot_panel(
        axes[0],
        adult_aligned,
        "Adult AML constraint spectrum",
        show_ylabels=True,
    )

    plot_panel(
        axes[1],
        pediatric_aligned,
        "Pediatric AML constraint spectrum",
        show_ylabels=False,
    )

    fig.suptitle(
        "Pathways aligned by adult AML constraint ranking",
        fontsize=17,
        fontweight="bold",
        y=0.995,
    )

    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(
            0.5,
            -0.01,
        ),
    )

    fig.text(
        0.5,
        -0.035,
        (
            "Colors indicate cohort-specific constraint class; "
            "bar length is constant and does not represent raw OU parameter magnitude."
        ),
        ha="center",
        va="top",
        fontsize=9,
    )

    save_figure(
        fig,
        "Figure_adult_ranked_constraint_spectra",
    )

    plt.close(fig)

    order_table = pd.DataFrame(
        {
            "adult_rank": np.arange(
                1,
                n_pathways + 1,
            ),
            "pathway": adult_order,
            "adult_constraint_class": (
                adult_aligned[
                    "constraint_class"
                ].values
            ),
            "adult_display_class": (
                adult_aligned[
                    "display_class"
                ].values
            ),
            "pediatric_constraint_class": (
                pediatric_aligned[
                    "constraint_class"
                ].values
            ),
            "pediatric_display_class": (
                pediatric_aligned[
                    "display_class"
                ].values
            ),
            "class_changed": (
                adult_aligned[
                    "display_class"
                ].values
                != pediatric_aligned[
                    "display_class"
                ].values
            ),
        }
    )

    return order_table


def plot_cohort_specific(
    adult_ranked: pd.DataFrame,
    pediatric_ranked: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_pathways = max(
        len(adult_ranked),
        len(pediatric_ranked),
    )

    figure_height = max(
        13.5,
        0.235 * n_pathways,
    )

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(
            FIGURE_WIDTH,
            figure_height,
        ),
        sharey=False,
        gridspec_kw={
            "wspace": 0.38,
        },
    )

    plot_panel(
        axes[0],
        adult_ranked,
        "Adult AML\ncohort-specific ranking",
        show_ylabels=True,
    )

    plot_panel(
        axes[1],
        pediatric_ranked,
        "Pediatric AML\ncohort-specific ranking",
        show_ylabels=True,
    )

    fig.suptitle(
        "Cohort-specific pathway constraint spectra",
        fontsize=17,
        fontweight="bold",
        y=0.995,
    )

    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(
            0.5,
            -0.01,
        ),
    )

    fig.text(
        0.5,
        -0.035,
        (
            "Each cohort is ranked independently by constraint class, "
            "constraint score, ΔELPD, and posterior theta support."
        ),
        ha="center",
        va="top",
        fontsize=9,
    )

    save_figure(
        fig,
        "Figure_cohort_specific_ranked_constraint_spectra",
    )

    plt.close(fig)

    adult_order_table = adult_ranked[
        [
            "spectrum_rank",
            "pathway",
            "constraint_class",
            "display_class",
            "constraint_score",
            "delta_elpd_OU_minus_BM",
            "prob_theta_gt_threshold",
        ]
    ].copy()

    pediatric_order_table = (
        pediatric_ranked[
            [
                "spectrum_rank",
                "pathway",
                "constraint_class",
                "display_class",
                "constraint_score",
                "delta_elpd_OU_minus_BM",
                "prob_theta_gt_threshold",
            ]
        ].copy()
    )

    return (
        adult_order_table,
        pediatric_order_table,
    )


def main() -> int:
    adult = load_spectrum(
        ADULT_PATH,
        "Adult AML",
    )

    pediatric = load_spectrum(
        PEDIATRIC_PATH,
        "Pediatric AML",
    )

    adult, pediatric = (
        prepare_shared_pathways(
            adult,
            pediatric,
        )
    )

    adult_ranked = rank_spectrum(
        adult
    )

    pediatric_ranked = rank_spectrum(
        pediatric
    )

    aligned_table = plot_adult_ranked(
        adult_ranked,
        pediatric,
    )

    (
        adult_order_table,
        pediatric_order_table,
    ) = plot_cohort_specific(
        adult_ranked,
        pediatric_ranked,
    )

    aligned_table.to_csv(
        OUT_DIR
        / "adult_ranked_alignment_table.csv",
        index=False,
    )

    adult_order_table.to_csv(
        OUT_DIR
        / "adult_cohort_specific_order.csv",
        index=False,
    )

    pediatric_order_table.to_csv(
        OUT_DIR
        / "pediatric_cohort_specific_order.csv",
        index=False,
    )

    workbook_path = (
        OUT_DIR
        / "figure_pathway_order_tables.xlsx"
    )

    try:
        with pd.ExcelWriter(
            workbook_path,
            engine="openpyxl",
        ) as writer:
            aligned_table.to_excel(
                writer,
                sheet_name="Adult_Ranked_Alignment",
                index=False,
            )

            adult_order_table.to_excel(
                writer,
                sheet_name="Adult_Own_Ranking",
                index=False,
            )

            pediatric_order_table.to_excel(
                writer,
                sheet_name="Pediatric_Own_Ranking",
                index=False,
            )

        print(
            f"Saved: {workbook_path}"
        )

    except ImportError:
        print(
            "WARNING: openpyxl is not installed; "
            "CSV order tables were written instead."
        )

    print()
    print("=" * 72)
    print(
        "ADULT VS PEDIATRIC CONSTRAINT FIGURES COMPLETE"
    )
    print("=" * 72)
    print(
        f"Shared pathways: {len(adult_ranked)}"
    )
    print(
        "Adult display classes:"
    )
    print(
        adult_ranked[
            "display_class"
        ]
        .value_counts()
        .to_string()
    )
    print(
        "\nPediatric display classes:"
    )
    print(
        pediatric_ranked[
            "display_class"
        ]
        .value_counts()
        .to_string()
    )
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
