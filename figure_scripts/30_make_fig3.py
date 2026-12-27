"""
Figure 3. Pathways span a continuum of evolutionary constraint

30_make_fig3.py

Central question
----------------
Which molecular pathways behave as dynamically constrained
Ornstein-Uhlenbeck processes rather than unconstrained Brownian processes?

Panels
------
A. Adult AML integrated pathway constraint spectrum
B. Pediatric AML integrated pathway constraint spectrum
C. Restoring strength (theta) versus predictive OU evidence (DeltaELPD)
D. Return half-life distribution
E. Integrated pathway constraint evidence classes

Visual logic
------------
DeltaELPD:
    predictive evidence favoring OU over Brownian motion

theta:
    OU restoring rate

return half-life:
    ln(2) / theta

diagnostics:
    empirical fit/convergence information, when available in source files

IMPORTANT
---------
The figure does NOT define pathway constraint using DeltaELPD alone.

Inputs
------
Adult AML:
    GSE116256/outputs/15_OU_vs_Brownian/malignant_ge20/
        adult_AML_malignant_ge20_pathway_constraint_spectrum.csv

    Optional annotated analysis:
    GSE116256/outputs/16_constraint_spectrum_analysis/
        malignant_ge20_annotated_constraint_spectrum.csv

Pediatric AML:
    GSE235063/outputs/20_GSE235063_reduced_OU_vs_Brownian/malignant_ge20/
        pediatric_AML_malignant_ge20_pathway_constraint_spectrum.csv

Project metadata:
    config/pathway_metadata.csv

Outputs
-------
figures/Figure3_Pathway_Constraint_Spectrum.png
figures/Figure3_Pathway_Constraint_Spectrum.pdf
figures/Figure3_Pathway_Constraint_Spectrum.svg

figures/Figure3_source_data/
    Figure3_integrated_constraint_spectrum.csv
    Figure3_constraint_class_summary.csv

Run
---
conda activate tme_ou

/Molecular_Pathways_OU_Levy_Model

MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
python 30_make_fig3.py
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
    "/Molecular_Pathways_OU_Levy_Model"
)

OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_STEM = (
    OUTPUT_DIR
    / "Figure3_Pathway_Constraint_Spectrum"
)

SOURCE_DIR = OUTPUT_DIR / "Figure3_source_data"
SOURCE_DIR.mkdir(parents=True, exist_ok=True)


ADULT_RAW_FILE = (
    PROJECT_ROOT
    / "GSE116256"
    / "outputs"
    / "15_OU_vs_Brownian"
    / "malignant_ge20"
    / "adult_AML_malignant_ge20_pathway_constraint_spectrum.csv"
)

ADULT_ANNOTATED_FILE = (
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


# ============================================================
# Figure thresholds
# ============================================================
#
# These are DISPLAY / descriptive classification thresholds.
#
# DeltaELPD > 0 means OU predicts better than Brownian,
# but a small positive DeltaELPD is not necessarily strong evidence.
#
# We therefore distinguish:
#
#   strong:   DeltaELPD >= 2 and theta > 0 and diagnostics acceptable
#   moderate: 0 < DeltaELPD < 2 and theta > 0 and diagnostics acceptable
#   weak:     DeltaELPD <= 0, theta <= 0, or diagnostics fail
#
# If diagnostics are unavailable, the classification is explicitly
# labeled as evidence-only rather than diagnostic-supported.
#
# You can later replace DELTA_ELPD_STRONG = 2.0 with a criterion based
# on SE(DeltaELPD) if your final statistical reporting uses that rule.
# ============================================================

DELTA_ELPD_STRONG = 2.0


# ============================================================
# Plot style
# ============================================================

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 7,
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


def panel_label(ax, label):
    ax.text(
        -0.10,
        1.08,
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


def find_column(
    df,
    candidates,
    required=False,
):
    """
    Find a column from semantic candidate names.

    Exact normalized match is attempted first,
    followed by substring matching.
    """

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

            if (
                key in norm
                or norm in key
            ):
                return original

    if required:

        raise KeyError(
            "\nCould not find required column.\n"
            f"Candidates: {candidates}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    return None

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

        if s in {"true", "t", "1", "yes", "y"}:
            return True

        if s in {"false", "f", "0", "no", "n"}:
            return False

        return np.nan

    return series.apply(parse_one)

def finite_numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )

def pretty_pathway_name(name):
    return (
        str(name)
        .replace("_", " ")
        .title()
        .replace("Nfkb", "NF-κB")
        .replace("E2f", "E2F")
        .replace("P53", "p53")
        .replace("Jak Stat", "JAK–STAT")
        .replace("Wnt Beta Catenin", "WNT/β-catenin")
        .replace("Interferon Gamma", "Interferon-γ")
    )



# ============================================================
# Load pathway metadata
# ============================================================

if not PATHWAY_METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Missing pathway metadata:\n"
        f"{PATHWAY_METADATA_FILE}"
    )

pathway_meta = pd.read_csv(
    PATHWAY_METADATA_FILE
)

pathway_col_meta = find_column(
    pathway_meta,
    [
        "pathway",
        "pathway_name",
        "name",
    ],
    required=True,
)

metadata_category_col = find_column(
    pathway_meta,
    [
        "category",
        "pathway_category",
        "group",
    ],
)

metadata_description_col = find_column(
    pathway_meta,
    [
        "description",
        "pathway_description",
    ],
)

metadata_order_col = find_column(
    pathway_meta,
    [
        "pathway_order",
        "order",
        "rank",
    ],
)

pathway_meta = pathway_meta.copy()

pathway_meta["_pathway_key"] = (
    pathway_meta[pathway_col_meta]
    .astype(str)
    .map(normalize_name)
)

expected_pathways = (
    pathway_meta[pathway_col_meta]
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
# Load cohort spectrum tables
# ============================================================

def load_spectrum(
    path,
    cohort,
):
    """
    Load and standardize one pathway constraint spectrum table.
    """

    if not path.exists():

        raise FileNotFoundError(
            f"Missing spectrum file for {cohort}:\n{path}"
        )

    df = pd.read_csv(path)

    print("\n" + "=" * 72)
    print(f"{cohort} constraint spectrum")
    print("=" * 72)
    print("File:")
    print(path)
    print("\nColumns:")
    print(list(df.columns))
    print("\nRows:", len(df))

    pathway_col = find_column(
        df,
        [
            "pathway",
            "pathway_name",
            "feature",
            "module",
        ],
        required=True,
    )

    theta_col = find_column(
        df,
        [
            "theta",
            "ou_theta",
            "theta_hat",
            "theta_mean",
            "restoring_strength",
            "restoring_rate",
        ],
        required=True,
    )

    delta_elpd_col = find_column(
        df,
        [
            "delta_elpd",
            "elpd_diff",
            "delta_loo",
            "delta_loo_elpd",
            "ou_minus_brownian_elpd",
            "elpd_ou_minus_brownian",
            "deltaelpd",
        ],
        required=True,
    )

    # Optional uncertainty of model comparison
    delta_elpd_se_col = find_column(
        df,
        [
            "delta_elpd_approx_se",
            "delta_elpd_se",
            "elpd_diff_se",
            "se_delta_elpd",
            "se_elpd_diff",
            "delta_loo_se",
        ],
    )

    # Optional model label
    model_col = find_column(
        df,
        [
            "preferred_model",
            "best_model",
            "model_class",
            "winning_model",
            "selected_model",
        ],
    )

    # --------------------------------------------------------
    # Native analysis outputs
    # --------------------------------------------------------

    native_constraint_class_col = find_column(
        df,
        [
            "constraint_class",
        ],
    )

    constraint_score_col = find_column(
        df,
        [
            "constraint_score",
        ],
    )

    diagnostic_flag_col = find_column(
        df,
        [
            "diagnostic_flag",
        ],
    )

    is_constrained_col = find_column(
        df,
        [
            "is_constrained",
        ],
    )

    theta_support_class_col = find_column(
        df,
        [
            "theta_support_class",
        ],
    )

    loo_reliable_col = find_column(
        df,
        [
            "loo_reliable",
        ],
    )

    loo_requires_exact_refit_col = find_column(
        df,
        [
            "loo_requires_exact_refit",
        ],
    )

    ou_sampler_reliable_col = find_column(
        df,
        [
            "ou_sampler_reliable",
        ],
    )

    bm_sampler_reliable_col = find_column(
        df,
        [
            "bm_sampler_reliable",
        ],
    )


    # --------------------------------------------------------
    # Precomputed return half-life
    # --------------------------------------------------------

    half_life_col = find_column(
        df,
        [
            "return_half_life_months_median",
            "return_half_life",
            "half_life",
            "theta_half_life",
            "restoration_half_life",
        ],
    )

    half_life_low_col = find_column(
        df,
        [
            "return_half_life_months_hdi_2.5",
        ],
    )

    half_life_high_col = find_column(
        df,
        [
            "return_half_life_months_hdi_97.5",
        ],
    )

    # Diagnostics
    pareto_col = find_column(
        df,
        [
            "pareto_k_max",
            "max_pareto_k",
            "pareto_k",
            "loo_pareto_k",
        ],
    )

    rhat_col = find_column(
        df,
        [
            "rhat_max",
            "max_rhat",
            "r_hat",
            "rhat",
        ],
    )

    ess_col = find_column(
        df,
        [
            "ess_min",
            "min_ess",
            "ess_bulk",
            "effective_sample_size",
        ],
    )

    diagnostic_col = find_column(
        df,
        [
            "diagnostic_status",
            "diagnostics",
            "diagnostic_pass",
            "fit_status",
            "converged",
            "convergence_status",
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

    out["cohort"] = cohort

    out["theta"] = finite_numeric(
        df[theta_col]
    )

    # --------------------------------------------------------
    # Native constraint results from Steps 16 / 20
    # --------------------------------------------------------

    if native_constraint_class_col is not None:
        out["native_constraint_class"] = (
            df[native_constraint_class_col]
            .astype(str)
        )
    else:
        out["native_constraint_class"] = ""

    if constraint_score_col is not None:
        out["constraint_score"] = finite_numeric(
            df[constraint_score_col]
        )
    else:
        out["constraint_score"] = np.nan

    if diagnostic_flag_col is not None:
        out["diagnostic_flag"] = (
            df[diagnostic_flag_col]
            .astype(str)
        )
    else:
        out["diagnostic_flag"] = ""

    if is_constrained_col is not None:
        out["is_constrained_native"] = (
            df[is_constrained_col]
        )
    else:
        out["is_constrained_native"] = np.nan

    if theta_support_class_col is not None:
        out["theta_support_class"] = (
            df[theta_support_class_col]
            .astype(str)
        )
    else:
        out["theta_support_class"] = ""

    if loo_reliable_col is not None:
        out["loo_reliable"] = parse_bool_series(
            df[loo_reliable_col]
        )
    else:
        out["loo_reliable"] = np.nan

    if loo_requires_exact_refit_col is not None:
        out["loo_requires_exact_refit"] = parse_bool_series(
            df[loo_requires_exact_refit_col]
        )
    else:
        out["loo_requires_exact_refit"] = np.nan

    if ou_sampler_reliable_col is not None:
        out["ou_sampler_reliable"] = parse_bool_series(
            df[ou_sampler_reliable_col]
        )
    else:
        out["ou_sampler_reliable"] = np.nan

    if bm_sampler_reliable_col is not None:
        out["bm_sampler_reliable"] = parse_bool_series(
            df[bm_sampler_reliable_col]
        )
    else:
        out["bm_sampler_reliable"] = np.nan


    out["delta_elpd"] = finite_numeric(
        df[delta_elpd_col]
    )

    if delta_elpd_se_col is not None:
        out["delta_elpd_se"] = finite_numeric(
            df[delta_elpd_se_col]
        )
    else:
        out["delta_elpd_se"] = np.nan

    if model_col is not None:
        out["preferred_model"] = (
            df[model_col]
            .astype(str)
        )
    else:
        out["preferred_model"] = ""

    # --------------------------------------------------------
    # Return half-life
    # --------------------------------------------------------

    if half_life_col is not None:

        out["return_half_life"] = finite_numeric(
            df[half_life_col]
        )

        out["return_half_life_units"] = "months"

    else:

        # Fallback only if no precomputed value exists
        out["return_half_life"] = np.where(
            out["theta"] > 0,
            np.log(2.0) / out["theta"],
            np.nan,
        )

        out["return_half_life_units"] = "model time units"

    if half_life_low_col is not None:
        out["return_half_life_low"] = finite_numeric(
            df[half_life_low_col]
        )
    else:
        out["return_half_life_low"] = np.nan

    if half_life_high_col is not None:
        out["return_half_life_high"] = finite_numeric(
            df[half_life_high_col]
        )
    else:
        out["return_half_life_high"] = np.nan

     # ========================================================
    # Raw diagnostic quantities
    # ========================================================

    out["pareto_k_max"] = (
        finite_numeric(df[pareto_col])
        if pareto_col is not None
        else np.nan
    )

    out["rhat_max"] = (
        finite_numeric(df[rhat_col])
        if rhat_col is not None
        else np.nan
    )

    out["ess_min"] = (
        finite_numeric(df[ess_col])
        if ess_col is not None
        else np.nan
    )

    if diagnostic_col is not None:
        out["diagnostic_raw"] = (
            df[diagnostic_col]
            .astype(str)
        )
    else:
        out["diagnostic_raw"] = ""


    # ========================================================
    # Native diagnostic interpretation
    # ========================================================

    out["diagnostic_available"] = False
    out["diagnostic_pass"] = True

    # --------------------------------------------------------
    # Adult workflow:
    # use Step-16 diagnostic_flag directly
    # --------------------------------------------------------

    if diagnostic_flag_col is not None:

        out["diagnostic_available"] = True

        flag = (
            out["diagnostic_flag"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        # Print native values so the interpretation is auditable
        print(
            f"\n{cohort} native diagnostic_flag values:"
        )
        print(
            flag.value_counts(dropna=False).to_string()
        )

        # Native warning/failure terminology.
        # Do NOT infer failure from raw Pareto-k alone.
        fail_tokens = [
            "fail",
            "failed",
            "warning",
            "concern",
            "unreliable",
            "poor",
            "nonconverged",
            "not_converged",
        ]

        out["diagnostic_pass"] = ~flag.apply(
            lambda x: any(
                token in x
                for token in fail_tokens
            )
        )

    # --------------------------------------------------------
    # Pediatric workflow:
    # use Step-20 explicit reliability fields
    # --------------------------------------------------------

    elif (
        loo_reliable_col is not None
        or ou_sampler_reliable_col is not None
        or bm_sampler_reliable_col is not None
    ):

        out["diagnostic_available"] = True

        pass_mask = pd.Series(
            True,
            index=out.index,
            dtype=bool,
        )

        if loo_reliable_col is not None:

            known = out["loo_reliable"].notna()

            pass_mask.loc[known] &= (
                out.loc[
                    known,
                    "loo_reliable",
                ].astype(bool)
            )

        if ou_sampler_reliable_col is not None:

            known = out["ou_sampler_reliable"].notna()

            pass_mask.loc[known] &= (
                out.loc[
                    known,
                    "ou_sampler_reliable",
                ].astype(bool)
            )

        if bm_sampler_reliable_col is not None:

            known = out["bm_sampler_reliable"].notna()

            pass_mask.loc[known] &= (
                out.loc[
                    known,
                    "bm_sampler_reliable",
                ].astype(bool)
            )

        out["diagnostic_pass"] = pass_mask

        # Exact LOO refit need is retained separately.
        # It is NOT automatically treated as failed diagnostics.

    return out


# Prefer annotated adult file if available
if ADULT_ANNOTATED_FILE.exists():

    adult_file_used = ADULT_ANNOTATED_FILE

else:

    adult_file_used = ADULT_RAW_FILE


adult = load_spectrum(
    adult_file_used,
    "Adult AML",
)

pediatric = load_spectrum(
    PEDIATRIC_FILE,
    "Pediatric AML",
)


# ============================================================
# Merge pathway metadata
# ============================================================

meta_keep = [
    "_pathway_key",
    pathway_col_meta,
]

if metadata_category_col is not None:
    meta_keep.append(metadata_category_col)

if metadata_description_col is not None:
    meta_keep.append(metadata_description_col)

if metadata_order_col is not None:
    meta_keep.append(metadata_order_col)

meta_small = (
    pathway_meta[meta_keep]
    .drop_duplicates("_pathway_key")
)

rename_meta = {
    pathway_col_meta: "configured_pathway",
}

if metadata_category_col is not None:
    rename_meta[metadata_category_col] = "category"

if metadata_description_col is not None:
    rename_meta[metadata_description_col] = "description"

if metadata_order_col is not None:
    rename_meta[metadata_order_col] = "configured_order"

meta_small = meta_small.rename(
    columns=rename_meta
)

adult = adult.merge(
    meta_small,
    on="_pathway_key",
    how="left",
)

pediatric = pediatric.merge(
    meta_small,
    on="_pathway_key",
    how="left",
)


# ============================================================
# Validate pathway matching
# ============================================================

for cohort_name, df in [
    ("Adult AML", adult),
    ("Pediatric AML", pediatric),
]:

    n_matched = df["configured_pathway"].notna().sum()

    print(
        f"\n{cohort_name}: "
        f"{n_matched}/{len(df)} pathways matched "
        f"to project metadata."
    )

    if n_matched != 59:

        unmatched = df.loc[
            df["configured_pathway"].isna(),
            "pathway",
        ]

        if len(unmatched):

            print("Unmatched pathways:")

            for p in unmatched:
                print("  ", p)


# ============================================================
# Integrated constraint classification
# ============================================================

def classify_constraint(row):
    """
    Descriptive evidence classification.

    This classification intentionally integrates:
      - OU predictive evidence
      - restoring rate
      - available diagnostics

    It does NOT sum theta and DeltaELPD.
    """

    theta = row["theta"]
    delta = row["delta_elpd"]

    if (
        not np.isfinite(theta)
        or not np.isfinite(delta)
    ):
        return "Insufficient"

    if theta <= 0:
        return "Weak / unconstrained"

    if row["diagnostic_available"]:
        if not bool(row["diagnostic_pass"]):
            return "Diagnostic concern"

    if delta >= DELTA_ELPD_STRONG:
        return "Strong constraint"

    if delta > 0:
        return "Moderate constraint"

    return "Weak / unconstrained"


def choose_constraint_class(row):
    native = str(
        row.get("native_constraint_class", "")
    ).strip()

    if native and native.lower() != "nan":
        return native

    return classify_constraint(row)


adult["constraint_class"] = adult.apply(
    choose_constraint_class,
    axis=1,
)

pediatric["constraint_class"] = pediatric.apply(
    choose_constraint_class,
    axis=1,
)


# ============================================================
# Ranking
# ============================================================

def rank_constraint(df):
    """
    Rank pathways by the native integrated constraint score.

    DeltaELPD remains the plotted model-evidence axis, while theta
    is encoded by point size and diagnostic status is shown separately.
    """

    out = df.copy()

    out = out.sort_values(
        [
            "constraint_score",
            "delta_elpd",
            "theta",
        ],
        ascending=[
            False,
            False,
            False,
        ],
        na_position="last",
    ).reset_index(drop=True)

    out["constraint_rank"] = np.arange(len(out)) + 1

    return out


adult = rank_constraint(adult)
pediatric = rank_constraint(pediatric)


# ============================================================
# Normalize point size by theta
# ============================================================

def theta_point_sizes(theta):
    """
    Convert theta to visually stable point sizes.
    """

    x = np.asarray(theta, dtype=float)

    finite = np.isfinite(x) & (x > 0)

    sizes = np.full(
        len(x),
        24.0,
        dtype=float,
    )

    if finite.sum() < 2:
        return sizes

    lo = np.nanpercentile(
        x[finite],
        5,
    )

    hi = np.nanpercentile(
        x[finite],
        95,
    )

    if hi <= lo:
        hi = lo + 1e-8

    scaled = (
        np.clip(x, lo, hi) - lo
    ) / (hi - lo)

    sizes[finite] = (
        28
        + 110 * scaled[finite]
    )

    return sizes


adult["point_size"] = theta_point_sizes(
    adult["theta"]
)

pediatric["point_size"] = theta_point_sizes(
    pediatric["theta"]
)


# ============================================================
# Combined source data
# ============================================================

integrated = pd.concat(
    [
        adult,
        pediatric,
    ],
    ignore_index=True,
)

integrated.to_csv(
    SOURCE_DIR
    / "Figure3_integrated_constraint_spectrum.csv",
    index=False,
)


# ============================================================
# Diagnostic summary
# ============================================================

print("\n" + "=" * 72)
print("Diagnostic availability")
print("=" * 72)

print(
    integrated.groupby("cohort")[
        "diagnostic_available"
    ]
    .agg(["sum", "count"])
    .to_string()
)


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(
    figsize=(14.2, 10.0)
)

gs = fig.add_gridspec(
    nrows=3,
    ncols=6,
    height_ratios=[
        1.05,
        1.05,
        0.88,
    ],
    hspace=0.62,
    wspace=0.85,
)

axA = fig.add_subplot(
    gs[0, :]
)

axB = fig.add_subplot(
    gs[1, :]
)

axC = fig.add_subplot(
    gs[2, 0:2]
)

axD = fig.add_subplot(
    gs[2, 2:4]
)

axE = fig.add_subplot(
    gs[2, 4:6]
)


# ============================================================
# Spectrum panel helper
# ============================================================

def plot_constraint_spectrum(
    ax,
    df,
    cohort,
    panel_letter,
):

    panel_label(
        ax,
        panel_letter,
    )

    ax.set_title(
        f"{cohort} pathway constraint spectrum",
        fontweight="bold",
        pad=8,
    )

    # zero evidence reference
    ax.axhline(
        0,
        linestyle="--",
        linewidth=1.0,
        color="0.45",
        zorder=0,
    )

    # strong-evidence display threshold
    ax.axhline(
        DELTA_ELPD_STRONG,
        linestyle=":",
        linewidth=0.9,
        color="0.65",
        zorder=0,
    )

    x = df["constraint_rank"].values
    y = df["delta_elpd"].values
    sizes = df["point_size"].values

    diagnostic_pass = (
        ~df["diagnostic_available"]
        | df["diagnostic_pass"]
    )

    # diagnostic-supported / diagnostic-unavailable
    good = diagnostic_pass

    ax.scatter(
        x[good],
        y[good],
        s=sizes[good],
        alpha=0.78,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )

    # Explicit diagnostic concern
    bad = (
        df["diagnostic_available"]
        & ~df["diagnostic_pass"]
    )

    if bad.any():

        ax.scatter(
            x[bad],
            y[bad],
            s=sizes[bad],
            facecolor="none",
            edgecolor="black",
            linewidth=1.1,
            marker="X",
            zorder=4,
            label="Diagnostic concern",
        )

    # Connect ranked spectrum subtly
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

#    ax.plot(
#        x[valid],
#        y[valid],
#        linewidth=0.7,
#        alpha=0.35,
#        zorder=1,
#    )

    # --------------------------------------------------------
    # Label strongest pathways
    # --------------------------------------------------------

    strong_to_label = (
        df[
            np.isfinite(df["delta_elpd"])
        ]
        .head(4)
    )

    for _, row in strong_to_label.iterrows():

        label = (
            row["configured_pathway"]
            if pd.notna(
                row.get(
                    "configured_pathway",
                    np.nan,
                )
            )
            else row["pathway"]
        )

        label = pretty_pathway_name(label)

        ax.annotate(
            label,
            (
                row["constraint_rank"],
                row["delta_elpd"],
            ),
            xytext=(6, 19),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=7,
            rotation=11,
        )

    # --------------------------------------------------------
    # Directional interpretation
    # --------------------------------------------------------

    ax.text(
        0.04, 1.09,
        "higher integrated constraint support",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
    )
    
    ax.text(
        0.99, 1.09,
        "lower / indeterminate support",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
    )

    # Arrow
    ax.annotate(
        "",
        xy=(0.97, 1.035),
        xytext=(0.14, 1.035),
        xycoords=ax.transAxes,
        arrowprops=dict(
            arrowstyle="-|>",
            linewidth=0.9,
            color="0.35",
        ),
        annotation_clip=False,
    )

    ax.set_xlabel("Integrated pathway constraint rank")

    ax.set_ylabel(
        r"$\Delta$ELPD"
        "\n"
        "(OU − Brownian)"
    )

    ax.set_xlim(
        0,
        len(df) + 1,
    )

    clean_spines(ax)

    # Point size legend for theta
    finite_theta = df.loc[
        np.isfinite(df["theta"])
        & (df["theta"] > 0),
        "theta",
    ]

    if len(finite_theta) >= 3:

        qs = finite_theta.quantile(
            [0.25, 0.50, 0.75]
        )

        handles = []

        labels = []

        for q in qs:

            size = theta_point_sizes(
                np.array([finite_theta.min(), q, finite_theta.max()])
            )[1]

            handles.append(
                ax.scatter(
                    [],
                    [],
                    s=size,
                    alpha=0.65,
                    edgecolor="white",
                    linewidth=0.5,
                )
            )

            labels.append(
                rf"$\theta$={q:.2g}"
            )

        ax.legend(
            handles,
            labels,
            title="Restoring rate",
            frameon=False,
            loc="upper right",
            ncol=3,
            fontsize=7,
            title_fontsize=7.5,
        )

    # --------------------------------------------------------
    # Explanatory footer
    # --------------------------------------------------------

    if cohort == "Pediatric AML":

        footer = (
            "Point size encodes restoring rate "
            r"($\theta$); X denotes LOO-sensitive predictive comparison"
        )

    elif cohort == "Adult AML":

        footer = (
            "Point size encodes restoring rate "
            r"($\theta$); native diagnostic flags are retained in source data"
        )

    else:

        footer = (
            "Point size encodes restoring rate "
            r"($\theta$)"
        )

    ax.text(
        0.5,
        -0.26,
        footer,
        transform=ax.transAxes,
        ha="center",
        fontsize=7.4,
        color="0.35",
    )


# ============================================================
# Panel A
# Adult spectrum
# ============================================================

plot_constraint_spectrum(
    axA,
    adult,
    "Adult AML",
    "A",
)


# ============================================================
# Panel B
# Pediatric spectrum
# ============================================================

plot_constraint_spectrum(
    axB,
    pediatric,
    "Pediatric AML",
    "B",
)


# ============================================================
# Panel C
# theta vs DeltaELPD
# ============================================================

panel_label(
    axC,
    "C",
)

axC.set_title(
    "Restoring strength and OU evidence",
    fontweight="bold",
    pad=8,
)

for cohort, marker in [
    ("Pediatric AML", "o"),
    ("Adult AML", "^"),
]:

    sub = integrated[
        integrated["cohort"]
        == cohort
    ]

    valid = (
        np.isfinite(sub["theta"])
        & np.isfinite(sub["delta_elpd"])
    )

    axC.scatter(
        sub.loc[valid, "theta"],
        sub.loc[valid, "delta_elpd"],
        s=30,
        marker=marker,
        alpha=0.70,
        edgecolor="white",
        linewidth=0.4,
        label=cohort,
    )

axC.axhline(
    0,
    linestyle="--",
    linewidth=0.9,
    color="0.45",
)

axC.set_xlabel(
    r"Restoring rate, $\theta$"
)

axC.set_ylabel(
    r"$\Delta$ELPD (OU − Brownian)"
)

axC.legend(
    frameon=False,
    loc="best",
)

clean_spines(axC)

axC.text(
    0.5,
    -0.30,
    r"$\theta$ quantifies restoring strength; "
    r"$\Delta$ELPD quantifies predictive support",
    transform=axC.transAxes,
    ha="center",
    fontsize=7.3,
    color="0.35",
)


# ============================================================
# Panel D
# Return half-life
# ============================================================

panel_label(
    axD,
    "D",
)

axD.set_title(
    "Pathway return timescales",
    fontweight="bold",
    pad=8,
)

half_life_data = []

half_life_labels = []

for cohort in [
    "Pediatric AML",
    "Adult AML",
]:

    x = integrated.loc[
        (integrated["cohort"] == cohort)
        & np.isfinite(
            integrated["return_half_life"]
        )
        & (
            integrated["return_half_life"] > 0
        ),
        "return_half_life",
    ].values

    if len(x):

        half_life_data.append(x)
        half_life_labels.append(cohort)


if half_life_data:

    positions = np.arange(
        1,
        len(half_life_data) + 1,
    )

    axD.boxplot(
        half_life_data,
        positions=positions,
        tick_labels=half_life_labels,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(
            facecolor="0.90",
            edgecolor="0.30",
        ),
        medianprops=dict(
            color="black",
            linewidth=1.4,
        ),
        whiskerprops=dict(
            color="0.35",
        ),
        capprops=dict(
            color="0.35",
        ),
    )

    for xpos, values in zip(
        positions,
        half_life_data,
    ):

        jitter = rng.normal(
            0,
            0.05,
            size=len(values),
        )

        axD.scatter(
            np.repeat(
                xpos,
                len(values),
            ) + jitter,
            values,
            s=13,
            alpha=0.45,
            edgecolor="none",
        )

axD.set_ylabel(
    "Return half-life (months)"
)

clean_spines(axD)

axD.text(
    0.5,
    -0.22,
    r"Return half-life = $\ln(2)/\theta$; shorter values indicate faster restoration",
    transform=axD.transAxes,
    ha="center",
    fontsize=7.3,
    color="0.35",
)


# ============================================================
# Panel E
# Integrated evidence classes
# ============================================================

panel_label(
    axE,
    "E",
)

axE.set_title(
    "Native pathway constraint classes",
    fontweight="bold",
    pad=8,
)

class_order = [
    "strongly_constrained",
    "weakly_constrained",
    "indeterminate_or_drift_like",
    "indeterminate_or_influential",
]

class_summary = (
    integrated
    .groupby(
        [
            "cohort",
            "constraint_class",
        ]
    )
    .size()
    .reset_index(name="n")
)

class_summary.to_csv(
    SOURCE_DIR
    / "Figure3_constraint_class_summary.csv",
    index=False,
)

cohorts = [
    "Pediatric AML",
    "Adult AML",
]

x = np.arange(
    len(class_order)
)

width = 0.36

for j, cohort in enumerate(cohorts):

    counts = []

    for cls in class_order:

        hit = class_summary[
            (
                class_summary["cohort"]
                == cohort
            )
            & (
                class_summary["constraint_class"]
                == cls
            )
        ]

        counts.append(
            int(hit["n"].iloc[0])
            if len(hit)
            else 0
        )

    offset = (
        -width / 2
        if j == 0
        else width / 2
    )

    axE.bar(
        x + offset,
        counts,
        width=width,
        alpha=0.82,
        label=cohort,
    )

axE.set_xticks(x)

axE.set_xticklabels(
    [
        "Strongly\nconstrained",
        "Weakly\nconstrained",
        "Indeterminate /\ndrift-like",
        "Indeterminate /\ninfluential",
    ],
    rotation=0,
)

axE.set_ylabel(
    "Number of pathways"
)

axE.legend(
    frameon=False,
    loc="best",
)

clean_spines(axE)

axE.text(
    0.5,
    -0.26,
    "Native constraint classes from the cohort-specific modeling workflows",
    transform=axE.transAxes,
    ha="center",
    fontsize=7.3,
    color="0.35",
)


# ============================================================
# Overall title
# ============================================================

fig.suptitle(
    "Molecular pathways span a continuum of evolutionary constraint",
    fontsize=15,
    fontweight="bold",
    y=0.995,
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
print("Figure 3 generated")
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
print(SOURCE_DIR)

print("\nConstraint classes:")
print(
    class_summary
    .pivot(
        index="constraint_class",
        columns="cohort",
        values="n",
    )
    .fillna(0)
    .to_string()
)

print("\nTop 10 adult pathways:")
print(
    adult[
        [
            "constraint_rank",
            "pathway",
            "delta_elpd",
            "theta",
            "return_half_life",
            "constraint_class",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print("\nTop 10 pediatric pathways:")
print(
    pediatric[
        [
            "constraint_rank",
            "pathway",
            "delta_elpd",
            "theta",
            "return_half_life",
            "constraint_class",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print("\nNative constraint classes:")
print(
    integrated.groupby(
        ["cohort", "constraint_class"]
    )
    .size()
    .to_string()
)
