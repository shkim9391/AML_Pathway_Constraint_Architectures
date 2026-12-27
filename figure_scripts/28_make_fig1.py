"""
Figure 1. Molecular Pathway Dynamics framework

28_make_fig1.py

Panels
------
A. Study design: pediatric + adult longitudinal AML
B. Cells -> pathway activity -> patient pathway state
C. Longitudinal transitions through pathway-state space
D. Brownian vs Ornstein-Uhlenbeck conceptual trajectories
E. Pathway constraint: theta and DeltaELPD

This is intentionally a conceptual figure and does not require empirical
result tables. It summarizes the analytical framework developed across
Steps 1-15 and 17-20.

Outputs
-------
Figure1_Molecular_Pathway_Dynamics_Framework.png
Figure1_Molecular_Pathway_Dynamics_Framework.pdf
Figure1_Molecular_Pathway_Dynamics_Framework.svg
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyBboxPatch,
    FancyArrowPatch,
    Ellipse,
)
from matplotlib.lines import Line2D


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(
    "/Molecular_Pathways_OU_Levy_Model"
)

OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_STEM = OUTPUT_DIR / "Figure1_Molecular_Pathway_Dynamics_Framework"

SEED = 42
rng = np.random.default_rng(SEED)


# ============================================================
# Global plotting style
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
# Helper functions
# ============================================================

def clean_axis(ax):
    """Remove standard plot frame for schematic panels."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def panel_label(ax, label):
    """Add publication-style panel label."""
    ax.text(
        -0.04,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def rounded_box(
    ax,
    xy,
    width,
    height,
    text,
    facecolor="white",
    edgecolor="0.25",
    fontsize=8,
    linewidth=1.0,
):
    """Draw a rounded rectangular box with centered text."""
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
    )
    return patch


def arrow(ax, start, end, mutation_scale=11, linewidth=1.2):
    """Draw an arrow between two points."""
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color="0.25",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arr)
    return arr


def draw_cells(ax, center, n=18, spread=0.10):
    """Draw a stylized cluster of single cells."""
    cx, cy = center
    for _ in range(n):
        x = cx + rng.normal(0, spread)
        y = cy + rng.normal(0, spread * 0.70)

        radius = rng.uniform(0.018, 0.028)

        cell = Circle(
            (x, y),
            radius,
            facecolor="0.88",
            edgecolor="0.35",
            linewidth=0.6,
        )
        nucleus = Circle(
            (x + rng.normal(0, 0.004), y + rng.normal(0, 0.004)),
            radius * 0.40,
            facecolor="0.45",
            edgecolor="none",
        )

        ax.add_patch(cell)
        ax.add_patch(nucleus)


def simulate_brownian(n=160, dt=0.04, sigma=0.40):
    """Illustrative Brownian trajectory."""
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = x[i - 1] + sigma * np.sqrt(dt) * rng.normal()
    return x


def simulate_ou(
    n=160,
    dt=0.04,
    theta=1.2,
    mu=0.0,
    sigma=0.35,
    x0=1.0,
):
    """Illustrative OU trajectory."""
    x = np.zeros(n)
    x[0] = x0

    for i in range(1, n):
        x[i] = (
            x[i - 1]
            + theta * (mu - x[i - 1]) * dt
            + sigma * np.sqrt(dt) * rng.normal()
        )

    return x


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(figsize=(14.0, 9.2))

gs = fig.add_gridspec(
    nrows=2,
    ncols=6,
    height_ratios=[1.0, 0.92],
    hspace=0.28,
    wspace=0.55,
)

axA = fig.add_subplot(gs[0, 0:2])
axB = fig.add_subplot(gs[0, 2:4])
axC = fig.add_subplot(gs[0, 4:6])

axD = fig.add_subplot(gs[1, 0:3])
axE = fig.add_subplot(gs[1, 3:6])


# ============================================================
# Panel A
# Study design
# ============================================================

clean_axis(axA)
panel_label(axA, "A")

axA.set_xlim(0, 1)
axA.set_ylim(0, 1)

axA.text(
    0.5,
    0.98,
    "Longitudinal AML study design",
    ha="center",
    va="top",
    fontsize=11,
    fontweight="bold",
)

# Pediatric cohort
rounded_box(
    axA,
    (0.05, 0.71),
    0.38,
    0.16,
    "Pediatric AML\nGSE235063",
    facecolor="0.94",
    fontsize=9,
)

# Adult cohort
rounded_box(
    axA,
    (0.57, 0.71),
    0.38,
    0.16,
    "Adult AML\nGSE116256",
    facecolor="0.94",
    fontsize=9,
)

# Timeline labels
for xpos, title in [(0.24, "Pediatric"), (0.76, "Adult")]:
    y = 0.47

    axA.plot(
        [xpos - 0.15, xpos + 0.15],
        [y, y],
        color="0.30",
        linewidth=1.5,
    )

    timeline_x = [xpos - 0.13, xpos, xpos + 0.13]

    for tx in timeline_x:
        axA.add_patch(
            Circle(
                (tx, y),
                0.025,
                facecolor="white",
                edgecolor="0.20",
                linewidth=1.2,
            )
        )

    axA.text(
        timeline_x[0],
        y - 0.08,
        "DX",
        ha="center",
        va="top",
        fontsize=7.5,
    )

    axA.text(
        timeline_x[1],
        y - 0.08,
        "Follow-up",
        ha="center",
        va="top",
        fontsize=7.5,
    )

    axA.text(
        timeline_x[2],
        y - 0.08,
        "REL /\n          later follow-up",
        ha="center",
        va="top",
        fontsize=7.5,
    )

arrow(axA, (0.43, 0.79), (0.50, 0.79))
arrow(axA, (0.57, 0.79), (0.50, 0.79))

rounded_box(
    axA,
    (0.28, 0.10),
    0.44,
    0.15,
    "Malignant-cell\nlongitudinal states",
    facecolor="white",
    fontsize=9,
)

arrow(axA, (0.24, 0.37), (0.38, 0.25))
arrow(axA, (0.76, 0.37), (0.62, 0.25))

axA.text(
    0.5,
    0.02,
    "Independent cohorts test reproducibility of pathway dynamics",
    ha="center",
    va="bottom",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel B
# Cells -> pathways -> patient state
# ============================================================

clean_axis(axB)
panel_label(axB, "B")

axB.set_xlim(0, 1)
axB.set_ylim(0, 1)

axB.text(
    0.5,
    0.98,
    "From cells to pathway-state vectors",
    ha="center",
    va="top",
    fontsize=11,
    fontweight="bold",
)

# Cells
draw_cells(axB, center=(0.17, 0.58), n=22, spread=0.10)

axB.text(
    0.17,
    0.33,
    "Malignant\nsingle cells",
    ha="center",
    fontsize=8,
)

# Pathway score bars
x0 = 0.42
bar_y = np.linspace(0.42, 0.75, 6)
bar_lengths = [0.10, 0.17, 0.13, 0.22, 0.08, 0.18]

for yy, length in zip(bar_y, bar_lengths):
    axB.plot(
        [x0, x0 + length],
        [yy, yy],
        linewidth=5,
        solid_capstyle="round",
        color="0.45",
    )

axB.text(
    0.52,
    0.33,
    "Pathway\nactivities",
    ha="center",
    fontsize=8,
)

arrow(axB, (0.28, 0.59), (0.39, 0.59))

# State-space vector
vector_origin = np.array([0.73, 0.48])
vector_end = np.array([0.89, 0.73])

axB.plot(
    [0.69, 0.92],
    [0.48, 0.48],
    color="0.55",
    linewidth=0.8,
)
axB.plot(
    [0.73, 0.73],
    [0.43, 0.80],
    color="0.55",
    linewidth=0.8,
)

arrow(
    axB,
    tuple(vector_origin),
    tuple(vector_end),
    mutation_scale=10,
    linewidth=2.0,
)

axB.scatter(
    vector_end[0],
    vector_end[1],
    s=35,
    facecolor="white",
    edgecolor="0.20",
    zorder=4,
)

axB.text(
    0.82,
    0.33,
    "Patient\npathway state",
    ha="center",
    fontsize=8,
)

axB.text(
    0.82,
    0.86,
    r"$\mathbf{x}_i(t) = [x_{i1}(t), x_{i2}(t), \ldots, x_{i59}(t)]$",
    ha="center",
    fontsize=9,
)

arrow(axB, (0.61, 0.59), (0.70, 0.59))

axB.text(
    0.5,
    0.08,
    "Cell-level expression is summarized into interpretable pathway activity",
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel C
# Longitudinal transitions
# ============================================================

clean_axis(axC)
panel_label(axC, "C")

axC.set_xlim(0, 1)
axC.set_ylim(0, 1)

axC.text(
    0.5,
    0.98,
    "Longitudinal pathway-state transitions",
    ha="center",
    va="top",
    fontsize=11,
    fontweight="bold",
)

# Elliptical state cloud
ellipse = Ellipse(
    (0.52, 0.56),
    width=0.70,
    height=0.48,
    angle=10,
    facecolor="0.96",
    edgecolor="0.75",
    linewidth=1.0,
)

axC.add_patch(ellipse)

# background states
bg_x = rng.normal(0.52, 0.14, 45)
bg_y = 0.56 + 0.45 * (bg_x - 0.52) + rng.normal(0, 0.085, 45)

axC.scatter(
    bg_x,
    bg_y,
    s=12,
    facecolor="0.80",
    edgecolor="none",
    alpha=0.7,
)

# patient trajectories
trajectories = [
    np.array([[0.30, 0.47], [0.44, 0.56], [0.60, 0.66]]),
    np.array([[0.39, 0.68], [0.55, 0.61], [0.71, 0.49]]),
    np.array([[0.34, 0.36], [0.52, 0.43], [0.67, 0.58]]),
]

for tr in trajectories:
    axC.plot(
        tr[:, 0],
        tr[:, 1],
        "-o",
        linewidth=1.5,
        markersize=4,
        color="0.25",
    )

    arrow(
        axC,
        tuple(tr[-2]),
        tuple(tr[-1]),
        mutation_scale=9,
        linewidth=1.3,
    )

axC.text(0.12, 0.47, "Pathway state 2", rotation=90, fontsize=8)
axC.text(0.60, 0.28, "Pathway state 1", fontsize=8)

rounded_box(
    axC,
    (0.20, 0.08),
    0.60,
    0.11,
    r"Transition: $\mathbf{x}(t_i) \rightarrow \mathbf{x}(t_{i+1})$",
    fontsize=8.5,
)

axC.text(
    0.5,
    0.01,
    "Irregularly spaced observations define pathway-specific dynamical transitions",
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel D
# Brownian vs OU: conceptual side-by-side comparison
# ============================================================

panel_label(axD, "D")
clean_axis(axD)

axD.set_xlim(0, 1)
axD.set_ylim(0, 1)

axD.text(
    0.5,
    0.98,
    "Alternative dynamical models of pathway evolution",
    ha="center",
    va="top",
    fontsize=11,
    fontweight="bold",
)

# ------------------------------------------------------------
# Left mini-panel: Brownian motion
# ------------------------------------------------------------

axD.text(
    0.25,
    0.86,
    "Brownian",
    ha="center",
    va="center",
    fontsize=10,
    fontweight="bold",
)

axD.text(
    0.25,
    0.79,
    "unconstrained wandering",
    ha="center",
    va="center",
    fontsize=8.5,
    color="0.35",
)

# conceptual Brownian trajectory
n = 120
t = np.linspace(0, 1, n)

brownian = np.zeros(n)
for i in range(1, n):
    brownian[i] = brownian[i - 1] + 0.09 * rng.normal()

# normalize to fit schematic region
brownian = (
    0.48
    + 0.12 * (brownian - np.mean(brownian)) / np.std(brownian)
)

x_bm = 0.07 + 0.36 * t

axD.plot(
    x_bm,
    brownian,
    linewidth=2.0,
)

# start/end markers
axD.scatter(
    [x_bm[0], x_bm[-1]],
    [brownian[0], brownian[-1]],
    s=20,
    zorder=3,
)

# subtle baseline
axD.plot(
    [0.07, 0.43],
    [0.28, 0.28],
    color="0.75",
    linewidth=0.8,
)

axD.text(
    0.25,
    0.16,
    "No preferred state",
    ha="center",
    fontsize=8,
)

# ------------------------------------------------------------
# Right mini-panel: Ornstein-Uhlenbeck
# ------------------------------------------------------------

axD.text(
    0.75,
    0.86,
    "Ornstein–Uhlenbeck",
    ha="center",
    va="center",
    fontsize=10,
    fontweight="bold",
)

axD.text(
    0.75,
    0.79,
    "restoring dynamics",
    ha="center",
    va="center",
    fontsize=8.5,
    color="0.35",
)

# OU equilibrium
mu_y = 0.47

axD.plot(
    [0.57, 0.93],
    [mu_y, mu_y],
    linestyle="--",
    linewidth=1.2,
    color="0.45",
)

axD.text(
    0.94,
    mu_y,
    r"$\mu$",
    va="center",
    fontsize=9,
)

# Construct an illustrative perturbed trajectory that returns toward mu
ou_t = np.linspace(0, 1, n)

ou_curve = (
    mu_y
    + 0.20 * np.exp(-3.2 * ou_t) * np.cos(9 * ou_t)
    + 0.018 * rng.normal(size=n)
)

x_ou = 0.57 + 0.36 * ou_t

axD.plot(
    x_ou,
    ou_curve,
    linewidth=2.0,
)

# perturbation marker
axD.scatter(
    x_ou[0],
    ou_curve[0],
    s=28,
    zorder=3,
)

# restoration arrow
arrow(
    axD,
    (0.69, 0.68),
    (0.73, 0.52),
    mutation_scale=11,
    linewidth=1.2,
)

axD.text(
    0.68,
    0.70,
    "perturbation",
    ha="center",
    fontsize=7.5,
)

axD.text(
    0.76,
    0.37,
    "restoration",
    ha="center",
    fontsize=8,
)

# ------------------------------------------------------------
# Bottom conceptual comparison
# ------------------------------------------------------------

axD.text(
    0.25,
    0.08,
    "Flexible pathway state",
    ha="center",
    fontsize=8.2,
)

axD.text(
    0.75,
    0.08,
    "Constrained pathway state",
    ha="center",
    fontsize=8.2,
)

# central divider
axD.plot(
    [0.50, 0.50],
    [0.13, 0.84],
    color="0.85",
    linewidth=1.0,
)

axD.text(
    0.50,
    0.015,
    "Brownian motion permits persistent displacement; OU dynamics restore deviations toward an equilibrium state",
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Panel E
# theta + DeltaELPD
# ============================================================

clean_axis(axE)
panel_label(axE, "E")

axE.set_xlim(0, 1)
axE.set_ylim(0, 1)

axE.text(
    0.5,
    0.98,
    "Defining the pathway constraint spectrum",
    ha="center",
    va="top",
    fontsize=11,
    fontweight="bold",
)

# OU equation
rounded_box(
    axE,
    (0.05, 0.72),
    0.90,
    0.14,
    r"$dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$",
    facecolor="0.96",
    fontsize=13,
)

# theta conceptual axis
axE.plot(
    [0.10, 0.90],
    [0.50, 0.50],
    color="0.25",
    linewidth=1.8,
)

arrow(
    axE,
    (0.10, 0.50),
    (0.90, 0.50),
    mutation_scale=12,
    linewidth=1.5,
)

axE.text(
    0.10,
    0.58,
    r"low $\theta$",
    ha="center",
    fontsize=9,
)

axE.text(
    0.90,
    0.58,
    r"high $\theta$",
    ha="center",
    fontsize=9,
)

axE.text(
    0.10,
    0.42,
    "weak restoration",
    ha="center",
    fontsize=8,
)

axE.text(
    0.90,
    0.42,
    "strong restoration",
    ha="center",
    fontsize=8,
)

# Model evidence box
rounded_box(
    axE,
    (0.08, 0.17),
    0.36,
    0.13,
    r"$\Delta$ELPD"
    "\n"
    r"$=\mathrm{ELPD}_{OU}-\mathrm{ELPD}_{Brownian}$",
    fontsize=9,
)

rounded_box(
    axE,
    (0.56, 0.17),
    0.36,
    0.13,
    "Pathway constraint\nclassification",
    fontsize=9,
)

arrow(
    axE,
    (0.45, 0.235),
    (0.55, 0.235),
    mutation_scale=10,
)

axE.text(
    0.50,
    0.06,
    "Pathway constraint is supported when restoring dynamics are inferred "
    "($\\theta$ > 0)\nand OU predicts better than Brownian motion "
    "($\\Delta$ELPD > 0)",
    ha="center",
    fontsize=8.2,
)

axE.text(
    0.50,
    0.01,
    "Pathways are ordered along a dynamical constraint spectrum from flexible to strongly restoring states",
    ha="center",
    fontsize=7.5,
    color="0.35",
)


# ============================================================
# Overall figure title
# ============================================================

fig.suptitle(
    "Molecular Pathway Dynamics: inferring pathway-specific evolutionary constraints from longitudinal AML",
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

print("Figure 1 generated:")
print(f"  {OUTPUT_STEM}.png")
print(f"  {OUTPUT_STEM}.pdf")
print(f"  {OUTPUT_STEM}.svg")
