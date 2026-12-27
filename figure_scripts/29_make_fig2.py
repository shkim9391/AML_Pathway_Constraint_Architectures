"""
Figure 2. Longitudinal AML occupies structured pathway-state space

29_make_fig2.py

Question
--------
Do pathway states change systematically through disease evolution?

Panels
------
A. Joint pediatric/adult pathway-state space
B. Longitudinal patient trajectories
C. Longitudinal displacement magnitudes
D. Pathway-state heterogeneity and reliability
E. Diagnosis -> follow-up/relapse transition structure

Primary inputs
--------------
Pediatric AML:
    GSE235063/outputs/19_GSE235063_pathway_transitions/
        pediatric_AML_malignant_ge20_pathway_state_matrix.csv
        pediatric_AML_malignant_ge20_pathway_transitions.csv
        pediatric_AML_malignant_ge20_patient_support.csv

Adult AML:
    GSE116256/outputs/13_pathway_state_space/
        adult_AML_malignant_ge20_pathway_state_matrix.csv

    GSE116256/outputs/14_pathway_transitions/
        adult_AML_malignant_ge20_pathway_transitions.csv

Optional reliability inputs from earlier state-space workflow:
    pathway_state_space/sample_pathway_heterogeneity.csv
    pathway_state_space/sample_pathway_reliability.csv

Outputs
-------
figures/Figure2_Longitudinal_AML_Pathway_State_Space.png
figures/Figure2_Longitudinal_AML_Pathway_State_Space.pdf
figures/Figure2_Longitudinal_AML_Pathway_State_Space.svg

Run:
conda activate tme_ou
/Molecular_Pathways_OU_Levy_Model

MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
python 29_make_fig2.py
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(
    "/Molecular_Pathways_OU_Levy_Model"
)

OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_STEM = OUTPUT_DIR / "Figure2_Longitudinal_AML_Pathway_State_Space"

PED_STATE_FILE = (
    PROJECT_ROOT
    / "GSE235063"
    / "outputs"
    / "19_GSE235063_pathway_transitions"
    / "pediatric_AML_malignant_ge20_pathway_state_matrix.csv"
)

PED_TRANSITION_FILE = (
    PROJECT_ROOT
    / "GSE235063"
    / "outputs"
    / "19_GSE235063_pathway_transitions"
    / "pediatric_AML_malignant_ge20_pathway_transitions.csv"
)

ADULT_STATE_FILE = (
    PROJECT_ROOT
    / "GSE116256"
    / "outputs"
    / "13_pathway_state_space"
    / "adult_AML_malignant_ge20_pathway_state_matrix.csv"
)

ADULT_TRANSITION_FILE = (
    PROJECT_ROOT
    / "GSE116256"
    / "outputs"
    / "14_pathway_transitions"
    / "adult_AML_malignant_ge20_pathway_transitions.csv"
)

HETEROGENEITY_FILE = (
    PROJECT_ROOT
    / "pathway_state_space"
    / "sample_pathway_heterogeneity.csv"
)

RELIABILITY_FILE = (
    PROJECT_ROOT
    / "pathway_state_space"
    / "sample_pathway_reliability.csv"
)

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

PATHWAY_METADATA_FILE = (
    PROJECT_ROOT
    / "config"
    / "pathway_metadata.csv"
)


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

def panel_label(ax, label):
    ax.text(
        -0.16,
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


def normalize_name(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).lower()).strip("_")


def find_column(df, candidates, required=False):
    """
    Find a column from candidate semantic names.

    First exact normalized match, then substring match.
    """
    normalized = {normalize_name(c): c for c in df.columns}

    for cand in candidates:
        key = normalize_name(cand)
        if key in normalized:
            return normalized[key]

    for cand in candidates:
        key = normalize_name(cand)
        for norm, original in normalized.items():
            if key in norm or norm in key:
                return original

    if required:
        raise KeyError(
            f"Could not identify required column from {candidates}.\n"
            f"Available columns:\n{list(df.columns)}"
        )

    return None


def load_expected_pathways(path):
    """
    Load authoritative pathway names from project metadata.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing pathway metadata:\n{path}"
        )

    meta = pd.read_csv(path)

    print("\nPathway metadata columns:")
    print(list(meta.columns))

    pathway_col = find_column(
        meta,
        [
            "pathway",
            "pathway_name",
            "name",
            "pathway_id",
            "module",
        ],
        required=True,
    )

    pathways = (
        meta[pathway_col]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    print(
        f"Authoritative pathway list: {len(pathways)}"
    )

    return pathways


def canonical_stage(value):
    """
    Convert heterogeneous disease-stage labels into a compact common system.
    """
    if pd.isna(value):
        return "Unknown"

    s = str(value).strip().lower()

    # Diagnosis
    if any(
        token in s
        for token in [
            "diagnosis",
            "diagnostic",
            "dx",
            "baseline",
            "initial",
            "presentation",
        ]
    ):
        return "Diagnosis"

    # Relapse
    if any(
        token in s
        for token in [
            "relapse",
            "relapsed",
            "rel",
            "refractory",
            "recurrence",
        ]
    ):
        return "Relapse"

    # Follow-up / treatment
    if any(
        token in s
        for token in [
            "follow",
            "post",
            "treatment",
            "therapy",
            "remission",
            "later",
        ]
    ):
        return "Follow-up"

    return str(value)


STAGE_ORDER = {
    "Diagnosis": 0,
    "Follow-up": 1,
    "Relapse": 2,
    "Unknown": 3,
}


def infer_state_metadata(df):
    """
    Infer sample, patient, stage, and time columns from a pathway-state matrix.
    """
    sample_col = find_column(
        df,
        [
            "sample_id",
            "sample",
            "sample_name",
            "sampleid",
            "specimen_id",
            "library_id",
            "gsm",
        ],
    )

    patient_col = find_column(
        df,
        [
            "patient_id",
            "patient",
            "subject_id",
            "subject",
            "participant_id",
            "participant",
            "donor_id",
            "donor",
        ],
    )

    stage_col = find_column(
        df,
        [
            "stage",
            "disease_stage",
            "clinical_stage",
            "timepoint_type",
            "sample_stage",
            "status",
            "disease_status",
        ],
    )

    time_col = find_column(
        df,
        [
            "time",
            "time_days",
            "days",
            "day",
            "elapsed_days",
            "followup_days",
            "timepoint",
            "visit_number",
            "visit",
        ],
    )

    return sample_col, patient_col, stage_col, time_col


def identify_pathway_columns(df, metadata_columns):
    """
    Identify pathway-score columns.

    Preference:
      - numeric
      - not metadata
      - not obvious QC/count/time/index fields
    """

    exclude_tokens = [
        "count",
        "cell",
        "n_",
        "fraction",
        "percent",
        "pct",
        "time",
        "day",
        "visit",
        "age",
        "index",
        "unnamed",
        "support",
        "qc",
        "coverage",
    ]

    metadata_columns = {
        c for c in metadata_columns if c is not None
    }

    candidate_cols = []

    for col in df.columns:
        if col in metadata_columns:
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        norm = normalize_name(col)

        if any(tok in norm for tok in exclude_tokens):
            continue

        candidate_cols.append(col)

    return candidate_cols


def load_state_matrix(path, cohort):
    if not path.exists():
        raise FileNotFoundError(f"Missing state matrix:\n{path}")

    df = pd.read_csv(path)

    sample_col, patient_col, stage_col, time_col = infer_state_metadata(df)

    metadata_cols = [
        sample_col,
        patient_col,
        stage_col,
        time_col,
    ]

    pathways = identify_pathway_columns(df, metadata_cols)

    print("\n" + "=" * 70)
    print(f"{cohort} state matrix")
    print("=" * 70)
    print(f"File: {path}")
    print(f"Rows: {len(df)}")
    print(f"Sample column:  {sample_col}")
    print(f"Patient column: {patient_col}")
    print(f"Stage column:   {stage_col}")
    print(f"Time column:    {time_col}")
    print(
        f"Automatically detected numeric pathway-like columns "
        f"(diagnostic only): {len(pathways)}"
    )

    if len(pathways) < 20:
        warnings.warn(
            f"Only {len(pathways)} pathway-like numeric columns identified "
            f"for {cohort}. Inspect the printed column list."
        )

    # standardized metadata names
    out = df.copy()

    if sample_col is not None:
        out["_sample"] = out[sample_col].astype(str)
    else:
        out["_sample"] = [
            f"{cohort}_{i:04d}" for i in range(len(out))
        ]

    if patient_col is not None:
        out["_patient"] = out[patient_col].astype(str)
    else:
        out["_patient"] = out["_sample"]

    if stage_col is not None:
        out["_stage"] = out[stage_col].map(canonical_stage)
    else:
        out["_stage"] = "Unknown"

    if time_col is not None:
        out["_time"] = pd.to_numeric(
            out[time_col],
            errors="coerce",
        )
    else:
        out["_time"] = np.nan

    out["_cohort"] = cohort

    return out, pathways


def load_authoritative_transitions(path, cohort):
    """
    Load the transition table generated by the original cohort workflow.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing authoritative transition file:\n{path}"
        )

    df = pd.read_csv(path)

    print("\n" + "=" * 70)
    print(f"{cohort} authoritative transition table")
    print("=" * 70)
    print(f"File: {path}")
    print(f"Rows: {len(df)}")
    print("Columns:")
    print(list(df.columns))

    df["_cohort"] = cohort

    return df


# ============================================================
# Load authoritative 59-pathway configuration
# ============================================================

expected_pathways = load_expected_pathways(
    PATHWAY_METADATA_FILE
)

if len(expected_pathways) != 59:
    raise RuntimeError(
        f"Expected 59 configured pathways, but pathway_metadata.csv "
        f"contains {len(expected_pathways)} unique pathways."
    )


# ============================================================
# Load state matrices
# ============================================================

ped, ped_pathways = load_state_matrix(
    PED_STATE_FILE,
    "Pediatric AML",
)

adult, adult_pathways = load_state_matrix(
    ADULT_STATE_FILE,
    "Adult AML",
)


# ============================================================
# Harmonize pathways using authoritative configuration
# ============================================================

ped_column_map = {
    normalize_name(c): c
    for c in ped.columns
}

adult_column_map = {
    normalize_name(c): c
    for c in adult.columns
}

common_pathways = []
pathway_mapping = []

for pathway in expected_pathways:

    key = normalize_name(pathway)

    ped_col = ped_column_map.get(key)
    adult_col = adult_column_map.get(key)

    if ped_col is not None and adult_col is not None:
        common_pathways.append(pathway)

        pathway_mapping.append(
            {
                "pathway": pathway,
                "pediatric_column": ped_col,
                "adult_column": adult_col,
            }
        )

print("\n" + "=" * 70)
print("Authoritative pathway harmonization")
print("=" * 70)
print(f"Expected pathways: {len(expected_pathways)}")
print(f"Matched pathways:  {len(common_pathways)}")

ped_rename = {}
adult_rename = {}

for row in pathway_mapping:
    ped_rename[row["pediatric_column"]] = row["pathway"]
    adult_rename[row["adult_column"]] = row["pathway"]

ped = ped.rename(columns=ped_rename)
adult = adult.rename(columns=adult_rename)

if len(common_pathways) != len(expected_pathways):

    missing = [
        p for p in expected_pathways
        if p not in common_pathways
    ]

    print("\nMissing pathways:")
    for p in missing:
        print("  ", p)

    raise RuntimeError(
        f"Only {len(common_pathways)} of "
        f"{len(expected_pathways)} configured pathways were matched."
    )

print("\n✓ All 59 configured pathways matched across both cohorts.")


# ============================================================
# Joint standardized PCA
# ============================================================

combined = pd.concat(
    [ped, adult],
    ignore_index=True,
)

X = combined[common_pathways].apply(
    pd.to_numeric,
    errors="coerce",
)

# Median-impute very occasional missing pathway scores
X = X.fillna(X.median())

scaler = StandardScaler()
Xz = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=RANDOM_SEED)
coords = pca.fit_transform(Xz)

combined["PC1"] = coords[:, 0]
combined["PC2"] = coords[:, 1]

pc1_var = 100 * pca.explained_variance_ratio_[0]
pc2_var = 100 * pca.explained_variance_ratio_[1]


# ============================================================
# Build empirical sequential transitions from state matrices
# ============================================================

def order_patient_states(df):
    """
    Determine longitudinal ordering within cohort and patient.

    Prefer numeric time where available.
    Otherwise use canonical disease-stage order.
    """

    out = df.copy()

    out["_stage_order"] = out["_stage"].map(
        STAGE_ORDER
    ).fillna(9)

    sort_cols = [
        "_cohort",
        "_patient",
        "_time",
        "_stage_order",
        "_sample",
    ]

    sort_cols = [
        c for c in sort_cols
        if c in out.columns
    ]

    out = out.sort_values(
        sort_cols,
        na_position="last",
    )

    return out


combined_ordered = order_patient_states(
    combined
).reset_index(drop=True)


def create_transition_table(df, pathway_columns):
    rows = []

    for (cohort, patient), g in df.groupby(
        ["_cohort", "_patient"]
    ):
        if len(g) < 2:
            continue

        g = order_patient_states(g)

        for i in range(len(g) - 1):
            a = g.iloc[i]
            b = g.iloc[i + 1]

            xa = a[pathway_columns].astype(float).values
            xb = b[pathway_columns].astype(float).values

            # Standardized using the joint scaling already learned
            xa_z = scaler.transform(
                pd.DataFrame(
                    [xa],
                    columns=pathway_columns,
                )
            )[0]

            xb_z = scaler.transform(
                pd.DataFrame(
                    [xb],
                    columns=pathway_columns,
                )
            )[0]

            displacement = np.linalg.norm(xb_z - xa_z)

            stage_from = a["_stage"]
            stage_to = b["_stage"]

            rows.append(
                {
                    "cohort": cohort,
                    "patient": patient,
                    "sample_from": a["_sample"],
                    "sample_to": b["_sample"],
                    "stage_from": stage_from,
                    "stage_to": stage_to,
                    "transition_type": (
                        f"{stage_from} → {stage_to}"
                    ),
                    "PC1_from": a["PC1"],
                    "PC2_from": a["PC2"],
                    "PC1_to": b["PC1"],
                    "PC2_to": b["PC2"],
                    "displacement": displacement,
                }
            )

    return pd.DataFrame(rows)


transitions = create_transition_table(
    combined_ordered,
    common_pathways,
)

if len(transitions) == 0:
    raise RuntimeError(
        "No longitudinal transitions could be constructed from the "
        "state matrices. Check patient/stage/time metadata."
    )

print("\nConstructed longitudinal transitions:", len(transitions))
print(
    transitions.groupby("cohort")
    .size()
    .to_string()
)


# ============================================================
# Optional Step-6 heterogeneity/reliability data
# ============================================================

reliability_panel = None

if HETEROGENEITY_FILE.exists() and RELIABILITY_FILE.exists():

    het = pd.read_csv(HETEROGENEITY_FILE)
    rel = pd.read_csv(RELIABILITY_FILE)

    het_sample = find_column(
        het,
        ["sample_id", "sample", "sample_name"],
    )
    rel_sample = find_column(
        rel,
        ["sample_id", "sample", "sample_name"],
    )

    het_value = find_column(
        het,
        [
            "heterogeneity",
            "pathway_heterogeneity",
            "mean_heterogeneity",
            "state_heterogeneity",
            "dispersion",
        ],
    )

    rel_value = find_column(
        rel,
        [
            "reliability",
            "reliability_weight",
            "sample_reliability",
            "weight",
        ],
    )

    if (
        het_sample is not None
        and rel_sample is not None
        and het_value is not None
        and rel_value is not None
    ):
        reliability_panel = (
            het[[het_sample, het_value]]
            .rename(
                columns={
                    het_sample: "_sample",
                    het_value: "heterogeneity",
                }
            )
            .merge(
                rel[[rel_sample, rel_value]].rename(
                    columns={
                        rel_sample: "_sample",
                        rel_value: "reliability",
                    }
                ),
                on="_sample",
                how="inner",
            )
        )

        print(
            "\nLoaded heterogeneity/reliability samples:",
            len(reliability_panel),
        )


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(figsize=(14.0, 9.3))

gs = fig.add_gridspec(
    2,
    6,
    height_ratios=[1.00, 0.90],
    hspace=0.43,
    wspace=0.75,
)

axA = fig.add_subplot(gs[0, 0:2])
axB = fig.add_subplot(gs[0, 2:4])
axC = fig.add_subplot(gs[0, 4:6])

axD = fig.add_subplot(gs[1, 0:3])
axE = fig.add_subplot(gs[1, 3:6])


# ============================================================
# Panel A
# Joint pathway-state space
# ============================================================

panel_label(axA, "A")

axA.set_title(
    "AML occupies structured pathway-state space",
    fontweight="bold",
    pad=8,
)

# Plot each cohort separately
for cohort, marker in [
    ("Pediatric AML", "o"),
    ("Adult AML", "^"),
]:
    sub = combined[combined["_cohort"] == cohort]

    axA.scatter(
        sub["PC1"],
        sub["PC2"],
        s=34,
        marker=marker,
        alpha=0.72,
        edgecolor="white",
        linewidth=0.4,
        label=cohort,
    )

axA.set_xlabel(f"Pathway-state PC1 ({pc1_var:.1f}%)")
axA.set_ylabel(f"Pathway-state PC2 ({pc2_var:.1f}%)")

axA.legend(
    frameon=False,
    loc="best",
)

clean_spines(axA)

axA.text(
    0.5,
    -0.20,
    f"Joint PCA of {len(common_pathways)} shared pathway activities",
    transform=axA.transAxes,
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel B
# Longitudinal patient trajectories
# ============================================================

panel_label(axB, "B")

axB.set_title(
    "Individual patients traverse pathway-state space",
    fontweight="bold",
    pad=8,
)

# Background points
axB.scatter(
    combined["PC1"],
    combined["PC2"],
    s=13,
    alpha=0.18,
    edgecolor="none",
)

# Select patients with the strongest longitudinal support
patient_support = (
    combined_ordered
    .groupby(["_cohort", "_patient"])
    .size()
    .reset_index(name="n_states")
)

patient_support = patient_support[
    patient_support["n_states"] >= 2
]

# Up to 4 best-supported patients per cohort
selected_pairs = []

for cohort in ["Pediatric AML", "Adult AML"]:
    x = (
        patient_support[
            patient_support["_cohort"] == cohort
        ]
        .sort_values("n_states", ascending=False)
        .head(4)
    )

    selected_pairs.extend(
        list(zip(x["_cohort"], x["_patient"]))
    )

markers = {
    "Diagnosis": "o",
    "Follow-up": "s",
    "Relapse": "D",
    "Unknown": "o",
}

for cohort, patient in selected_pairs:

    g = combined_ordered[
        (combined_ordered["_cohort"] == cohort)
        & (combined_ordered["_patient"] == patient)
    ]

    g = order_patient_states(g)

    axB.plot(
        g["PC1"],
        g["PC2"],
        "-",
        linewidth=1.3,
        alpha=0.75,
    )

    # Direction arrows
    for i in range(len(g) - 1):
        axB.annotate(
            "",
            xy=(g.iloc[i + 1]["PC1"], g.iloc[i + 1]["PC2"]),
            xytext=(g.iloc[i]["PC1"], g.iloc[i]["PC2"]),
            arrowprops=dict(
                arrowstyle="-|>",
                linewidth=1.0,
                alpha=0.65,
            ),
        )

    # Stage-specific markers
    for _, row in g.iterrows():
        axB.scatter(
            row["PC1"],
            row["PC2"],
            s=32,
            marker=markers.get(row["_stage"], "o"),
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )

axB.set_xlabel(f"Pathway-state PC1 ({pc1_var:.1f}%)")
axB.set_ylabel(f"Pathway-state PC2 ({pc2_var:.1f}%)")

clean_spines(axB)

axB.text(
    0.5,
    -0.20,
    "Arrows connect sequential observations within individual patients",
    transform=axB.transAxes,
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel C
# Displacement magnitudes
# ============================================================

panel_label(axC, "C")

axC.set_title(
    "Longitudinal pathway-state displacement",
    fontweight="bold",
    pad=8,
)

cohort_order = [
    c
    for c in ["Pediatric AML", "Adult AML"]
    if c in transitions["cohort"].unique()
]

data_by_cohort = [
    transitions.loc[
        transitions["cohort"] == cohort,
        "displacement",
    ].dropna().values
    for cohort in cohort_order
]

positions = np.arange(1, len(cohort_order) + 1)

bp = axC.boxplot(
    data_by_cohort,
    positions=positions,
    widths=0.48,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(
        linewidth=1.5,
        color="black",
    ),
    boxprops=dict(
        facecolor="0.90",
        edgecolor="0.30",
    ),
    whiskerprops=dict(
        color="0.35",
    ),
    capprops=dict(
        color="0.35",
    ),
)

# individual observations
for xpos, values in zip(positions, data_by_cohort):
    jitter = rng.normal(0, 0.055, size=len(values))

    axC.scatter(
        np.repeat(xpos, len(values)) + jitter,
        values,
        s=15,
        alpha=0.55,
        edgecolor="none",
    )

cohort_labels = []

for cohort in cohort_order:
    n = (
        transitions["cohort"] == cohort
    ).sum()

    cohort_labels.append(
        f"{cohort}\n(n={n} transitions)"
    )

axC.set_xticks(positions)
axC.set_xticklabels(cohort_labels)

axC.set_ylabel(
    "Transition displacement\n(standardized 59-pathway space)"
)

clean_spines(axC)

axC.text(
    0.5,
    -0.20,
    "Each point represents one longitudinal patient transition",
    transform=axC.transAxes,
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel D
# Heterogeneity / reliability
# ============================================================

panel_label(axD, "D")

axD.set_title(
    "Within-sample pathway-state dispersion",
    fontweight="bold",
    pad=8,
)

if reliability_panel is not None and len(reliability_panel) >= 3:

    x = pd.to_numeric(
        reliability_panel["heterogeneity"],
        errors="coerce",
    )

    y = pd.to_numeric(
        reliability_panel["reliability"],
        errors="coerce",
    )

    valid = x.notna() & y.notna()

    x = x[valid]
    y = y[valid]

    axD.scatter(
        x,
        y,
        s=30,
        alpha=0.70,
        edgecolor="white",
        linewidth=0.4,
    )

    # Simple linear trend for visualization only
    if len(x) >= 3 and np.std(x) > 0:
        coef = np.polyfit(x, y, 1)
        xx = np.linspace(x.min(), x.max(), 100)
        yy = np.polyval(coef, xx)

        axD.plot(
            xx,
            yy,
            linewidth=1.4,
        )

        r = np.corrcoef(x, y)[0, 1]

        axD.text(
            0.04,
            0.92,
            f"Pearson r = {r:.2f}",
            transform=axD.transAxes,
            fontsize=8.5,
        )

    axD.set_xlabel("Within-sample pathway-state heterogeneity")
    axD.set_ylabel("Sample reliability")

    axD.text(
        0.5,
        -0.17,
        "Reliability weights account for variation in state estimation",
        transform=axD.transAxes,
        ha="center",
        fontsize=7.5,
        color="0.35",
    )

else:
    # Fallback: show per-sample pathway-profile dispersion
    profile_heterogeneity = combined[
        common_pathways
    ].std(axis=1)

    tmp = pd.DataFrame(
        {
            "cohort": combined["_cohort"],
            "heterogeneity": profile_heterogeneity,
        }
    )

    cohorts = [
        "Pediatric AML",
        "Adult AML",
    ]

    vals = [
        tmp.loc[
            tmp["cohort"] == c,
            "heterogeneity",
        ].values
        for c in cohorts
    ]

    axD.boxplot(
        vals,
        tick_labels=cohorts,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(
            facecolor="0.90",
            edgecolor="0.30",
        ),
        medianprops=dict(
            color="black",
        ),
    )

    axD.set_ylabel(
        "Across-pathway profile dispersion"
    )

    axD.text(
        0.5,
        -0.17,
        "Dispersion summarizes within-sample variation across the 59 pathway activities",
        transform=axD.transAxes,
        ha="center",
        fontsize=7.5,
        color="0.35",
    )

clean_spines(axD)


# ============================================================
# Panel E
# Transition structure
# ============================================================

panel_label(axE, "E")

axE.set_title(
    "Cohorts capture distinct longitudinal disease transitions",
    fontweight="bold",
    pad=8,
)

transition_counts = (
    transitions
    .groupby(["transition_type", "cohort"])
    .size()
    .reset_index(name="n")
)

# Keep most frequent biologically interpretable classes
total_counts = (
    transition_counts.groupby("transition_type")["n"]
    .sum()
    .sort_values(ascending=False)
)

transition_types = list(total_counts.index[:6])

x = np.arange(len(transition_types))
width = 0.36

for j, cohort in enumerate(cohort_order):

    values = []

    for transition_type in transition_types:
        hit = transition_counts[
            (transition_counts["transition_type"] == transition_type)
            & (transition_counts["cohort"] == cohort)
        ]

        values.append(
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
        values,
        width=width,
        label=cohort,
        alpha=0.82,
    )

axE.set_xticks(x)
axE.set_xticklabels(
    transition_types,
#    rotation=30,
    ha="center",
)

axE.set_ylabel("Number of longitudinal transitions")

axE.legend(
    frameon=False,
    loc="best",
)

clean_spines(axE)

axE.text(
    0.5,
    -0.17,
    "Transitions are classified from sequential disease-stage observations",
    transform=axE.transAxes,
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Overall title
# ============================================================

fig.suptitle(
    "Longitudinal AML occupies a structured molecular pathway-state space",
    fontsize=15,
    fontweight="bold",
    y=0.995,
)


# ============================================================
# Save derived data for reproducibility
# ============================================================

DERIVED_DIR = OUTPUT_DIR / "Figure2_source_data"
DERIVED_DIR.mkdir(parents=True, exist_ok=True)

combined[
    [
        "_cohort",
        "_patient",
        "_sample",
        "_stage",
        "_time",
        "PC1",
        "PC2",
    ]
].to_csv(
    DERIVED_DIR / "Figure2_joint_pathway_state_coordinates.csv",
    index=False,
)

transitions.to_csv(
    DERIVED_DIR / "Figure2_longitudinal_transitions.csv",
    index=False,
)

pd.DataFrame(
    {
        "pathway": common_pathways,
        "PC1_loading": pca.components_[0],
        "PC2_loading": pca.components_[1],
    }
).to_csv(
    DERIVED_DIR / "Figure2_joint_PCA_loadings.csv",
    index=False,
)

pd.DataFrame(
    {
        "component": ["PC1", "PC2"],
        "variance_explained": [
            pca.explained_variance_ratio_[0],
            pca.explained_variance_ratio_[1],
        ],
    }
).to_csv(
    DERIVED_DIR / "Figure2_joint_PCA_variance.csv",
    index=False,
)


# ============================================================
# Save figure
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

print("\n" + "=" * 70)
print("Figure 2 generated")
print("=" * 70)
print(f"{OUTPUT_STEM}.png")
print(f"{OUTPUT_STEM}.pdf")
print(f"{OUTPUT_STEM}.svg")

print("\nSource data:")
print(DERIVED_DIR)

print("\nJoint PCA variance:")
print(f"PC1: {pc1_var:.2f}%")
print(f"PC2: {pc2_var:.2f}%")

print("\nNumber of shared pathways:")
print(len(common_pathways))

print("\nTransition classes:")
print(
    transitions["transition_type"]
    .value_counts()
    .to_string()
)
