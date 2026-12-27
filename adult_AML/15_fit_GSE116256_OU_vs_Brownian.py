"""
15_fit_GSE116256_OU_vs_Brownian.py

Fit pathway-specific pooled Brownian and treatment-shifted OU models for
GSE116256 adult AML.

Primary analysis:
    malignant_ge10

The model comparison is performed separately for each pathway using exact
continuous-time transition likelihoods and PSIS-LOO.

Brownian model
--------------
x(t + dt) ~ Normal(
    x(t) + drift * dt,
    sigma^2 * dt + measurement_variance
)

OU model
--------
x(t + dt) ~ Normal(
    mu_i(t) + [x(t) - mu_i(t)] exp(-theta dt),
    sigma^2/(2 theta) * [1 - exp(-2 theta dt)]
    + measurement_variance
)

where:
- theta is shared across patients for a pathway
- sigma is shared across patients for a pathway
- mu_i is a partially pooled patient equilibrium
- treatment_shift changes the equilibrium after diagnosis

Outputs
-------
outputs/15_OU_vs_Brownian/
├── adult_AML_malignant_ge10_pathway_constraint_spectrum.csv
├── adult_AML_malignant_ge10_model_run_manifest.csv
└── one subdirectory per pathway with:
    ├── brownian_trace.nc
    ├── ou_trace.nc
    ├── model_comparison_LOO.csv
    ├── posterior_summary.csv
    └── pathway_constraint_summary.csv

Examples
--------
Test one pathway:
python 15_fit_GSE116256_OU_vs_Brownian.py \
  --analysis malignant_ge10 \
  --pathway OXIDATIVE_PHOSPHORYLATION \
  --draws 1000 \
  --tune 1000

Run all pathways:
python 15_fit_GSE116256_OU_vs_Brownian.py \
  --analysis malignant_ge10 \
  --all-pathways \
  --draws 2000 \
  --tune 2000
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import sys
import warnings

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import pytensor.tensor as pt


PROJECT_ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model"
)

ROOT = PROJECT_ROOT / "GSE116256"
TRANSITION_DIR = ROOT / "outputs" / "14_pathway_transitions"
OUT_ROOT = ROOT / "outputs" / "15_OU_vs_Brownian"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

DEFAULT_ANALYSIS = "malignant_ge10"
DEFAULT_DRAWS = 2000
DEFAULT_TUNE = 2000
DEFAULT_CHAINS = 4
DEFAULT_CORES = 4
DEFAULT_TARGET_ACCEPT = 0.99
DEFAULT_SEED = 20260728

THETA_MIN = np.log(2) / 6.0

ANALYSIS_FILES = {
    "malignant_ge10": TRANSITION_DIR / "adult_AML_malignant_ge10_pathway_transitions.csv",
    "malignant_ge20": TRANSITION_DIR / "adult_AML_malignant_ge20_pathway_transitions.csv",
    "primitive_ge10": TRANSITION_DIR / "adult_AML_primitive_ge10_pathway_transitions.csv",
    "primitive_ge20": TRANSITION_DIR / "adult_AML_primitive_ge20_pathway_transitions.csv",
    "all_cells": TRANSITION_DIR / "adult_AML_all_cells_pathway_transitions.csv",
}


parser = argparse.ArgumentParser()

parser.add_argument(
    "--analysis",
    choices=sorted(ANALYSIS_FILES),
    default=DEFAULT_ANALYSIS,
)

group = parser.add_mutually_exclusive_group(required=True)

group.add_argument(
    "--pathway",
    type=str,
)

group.add_argument(
    "--all-pathways",
    action="store_true",
)

parser.add_argument(
    "--draws",
    type=int,
    default=DEFAULT_DRAWS,
)

parser.add_argument(
    "--tune",
    type=int,
    default=DEFAULT_TUNE,
)

parser.add_argument(
    "--chains",
    type=int,
    default=DEFAULT_CHAINS,
)

parser.add_argument(
    "--cores",
    type=int,
    default=DEFAULT_CORES,
)

parser.add_argument(
    "--target-accept",
    type=float,
    default=DEFAULT_TARGET_ACCEPT,
)

parser.add_argument(
    "--seed",
    type=int,
    default=DEFAULT_SEED,
)

parser.add_argument(
    "--min-transitions",
    type=int,
    default=5,
)

parser.add_argument(
    "--resume",
    action="store_true",
    help="Skip pathways with existing pathway_constraint_summary.csv.",
)

args = parser.parse_args()

transition_path = ANALYSIS_FILES[args.analysis]

if not transition_path.exists():
    sys.exit(
        f"ERROR: Transition file not found:\n{transition_path}\n"
        "Run Script 14 first."
    )

transitions = pd.read_csv(transition_path)

required = {
    "pathway",
    "patient_id",
    "delta_months",
    "activity_previous",
    "activity_current",
    "transition_measurement_variance",
    "day_current",
    "eligible_for_modeling",
}

missing = required.difference(transitions.columns)

if missing:
    sys.exit(
        "ERROR: Transition table is missing columns:\n"
        + ", ".join(sorted(missing))
    )

eligible = transitions.loc[
    transitions["eligible_for_modeling"].astype(bool)
].copy()

pathway_counts = (
    eligible.groupby("pathway", observed=True)
    .agg(
        n_transitions=("patient_id", "size"),
        n_patients=("patient_id", "nunique"),
    )
    .reset_index()
)

pathway_counts["eligible_for_run"] = (
    pathway_counts["n_transitions"]
    >= args.min_transitions
)

if args.all_pathways:
    pathways = (
        pathway_counts.loc[
            pathway_counts["eligible_for_run"],
            "pathway",
        ]
        .sort_values()
        .tolist()
    )
else:
    pathways = [args.pathway]

if not pathways:
    sys.exit("ERROR: No pathways selected for modeling.")


def safe_name(name: str) -> str:
    return "".join(
        character
        if character.isalnum() or character in "_-"
        else "_"
        for character in name
    )


def measurement_variance(df: pd.DataFrame) -> np.ndarray:
    values = pd.to_numeric(
        df["transition_measurement_variance"],
        errors="coerce",
    ).to_numpy(float)

    finite = values[
        np.isfinite(values)
        & (values >= 0)
    ]

    fallback = (
        float(np.median(finite))
        if len(finite)
        else 0.01
    )

    return np.where(
        np.isfinite(values)
        & (values >= 0),
        values,
        fallback,
    )


def sample_model(model: pm.Model) -> az.InferenceData:
    with model:
        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=args.cores,
            target_accept=args.target_accept,
            random_seed=args.seed,
            return_inferencedata=True,
        )

        groups = (
            idata.groups()
            if callable(getattr(idata, "groups", None))
            else getattr(idata, "groups", ())
        )

        if "log_likelihood" not in groups:
            idata = pm.compute_log_likelihood(
                idata,
                model=model,
            )

        return idata


def build_brownian(df: pd.DataFrame) -> pm.Model:
    x0 = df["activity_previous"].to_numpy(float)
    x1 = df["activity_current"].to_numpy(float)
    dt = df["delta_months"].to_numpy(float)
    mv = measurement_variance(df)

    with pm.Model() as model:
        sigma = pm.HalfNormal(
            "sigma",
            sigma=1.0,
        )

        drift = pm.Normal(
            "drift",
            mu=0.0,
            sigma=0.5,
        )

        mean = x0 + drift * dt

        variance = (
            sigma**2 * dt
            + mv
            + 1e-8
        )

        pm.Normal(
            "x_next",
            mu=mean,
            sigma=pt.sqrt(variance),
            observed=x1,
        )

    return model


def build_ou(df: pd.DataFrame) -> pm.Model:
    x0 = df["activity_previous"].to_numpy(float)
    x1 = df["activity_current"].to_numpy(float)
    dt = df["delta_months"].to_numpy(float)
    mv = measurement_variance(df)

    patient_categories = pd.Categorical(
        df["patient_id"]
    )

    patient_index = patient_categories.codes
    n_patients = len(
        patient_categories.categories
    )

    post_diagnosis = (
        df["day_current"].to_numpy(float)
        > 0
    ).astype(float)

    with pm.Model() as model:
        log_theta = pm.Normal(
            "log_theta",
            mu=np.log(0.25),
            sigma=1.0,
        )

        theta = pm.Deterministic(
            "theta",
            pt.exp(log_theta),
        )

        sigma = pm.HalfNormal(
            "sigma",
            sigma=1.0,
        )

        mu_population = pm.Normal(
            "mu_population",
            mu=0.0,
            sigma=1.0,
        )

        mu_patient_sd = pm.HalfNormal(
            "mu_patient_sd",
            sigma=0.75,
        )

        mu_patient_offset = pm.Normal(
            "mu_patient_offset",
            mu=0.0,
            sigma=1.0,
            shape=n_patients,
        )

        mu_patient = pm.Deterministic(
            "mu_patient",
            mu_population
            + mu_patient_sd
            * mu_patient_offset,
        )

        treatment_shift = pm.Normal(
            "treatment_shift",
            mu=0.0,
            sigma=1.0,
        )

        mu_transition = (
            mu_patient[patient_index]
            + treatment_shift
            * post_diagnosis
        )

        decay = pt.exp(
            -theta * dt
        )

        mean = (
            mu_transition
            + (
                x0
                - mu_transition
            )
            * decay
        )

        process_variance = (
            sigma**2
            / (2.0 * theta)
            * (
                1.0
                - pt.exp(
                    -2.0 * theta * dt
                )
            )
        )

        pm.Normal(
            "x_next",
            mu=mean,
            sigma=pt.sqrt(
                process_variance
                + mv
                + 1e-8
            ),
            observed=x1,
        )

    return model


def extract_loo_value(loo_result, key: str) -> float:
    """Support legacy ArviZ and newer arviz-stats ELPDData APIs."""
    aliases = {
        "elpd_loo": ("elpd_loo", "elpd"),
        "se": ("se",),
    }

    candidate_keys = aliases.get(key, (key,))

    for candidate in candidate_keys:
        if hasattr(loo_result, candidate):
            value = getattr(loo_result, candidate)
            if value is not None:
                return float(value)

        try:
            value = loo_result[candidate]
            if value is not None:
                return float(value)
        except Exception:
            pass

    if hasattr(loo_result, "to_dict"):
        values = loo_result.to_dict()
        for candidate in candidate_keys:
            if candidate in values and values[candidate] is not None:
                return float(values[candidate])

    available = []
    for candidate in ("elpd_loo", "elpd", "se", "p", "kind"):
        if hasattr(loo_result, candidate):
            available.append(candidate)

    raise AttributeError(
        f"Could not extract {key} from LOO result of type "
        f"{type(loo_result).__name__}. Available attributes: {available}"
    )


def extract_pareto_k_max(loo_result) -> float:
    """Extract maximum Pareto-k across ArviZ API versions."""
    if hasattr(loo_result, "pareto_k"):
        values = np.asarray(loo_result.pareto_k)
        return float(np.nanmax(values))

    try:
        values = np.asarray(loo_result["pareto_k"])
        return float(np.nanmax(values))
    except Exception:
        return np.nan


def extract_rhat_max(idata) -> float:
    """Extract maximum finite R-hat across ArviZ/xarray/DataTree APIs."""
    result = az.rhat(idata)

    # Standard xarray Dataset/DataArray API.
    if hasattr(result, "to_array"):
        try:
            values = np.asarray(result.to_array())
            finite = values[np.isfinite(values)]
            return float(np.max(finite)) if finite.size else np.nan
        except Exception:
            pass

    # New DataTree API: walk child nodes and collect datasets.
    values = []

    if hasattr(result, "children"):
        for child in result.children.values():
            dataset = getattr(child, "dataset", None)

            if dataset is None and hasattr(child, "ds"):
                dataset = child.ds

            if dataset is not None:
                for variable in dataset.data_vars.values():
                    array = np.asarray(variable)
                    finite = array[np.isfinite(array)]
                    if finite.size:
                        values.extend(finite.ravel().tolist())

    # Mapping-like fallback.
    if not values and hasattr(result, "items"):
        try:
            for _, item in result.items():
                if hasattr(item, "to_array"):
                    array = np.asarray(item.to_array())
                    finite = array[np.isfinite(array)]
                    if finite.size:
                        values.extend(finite.ravel().tolist())
        except Exception:
            pass

    return float(np.max(values)) if values else np.nan


def safe_az_summary(idata, var_names):
    """Support ArviZ summary APIs with or without hdi_prob."""
    try:
        return az.summary(
            idata,
            var_names=var_names,
            hdi_prob=0.95,
        )
    except TypeError:
        return az.summary(
            idata,
            var_names=var_names,
        )


def summarize_pathway(
    pathway: str,
    df: pd.DataFrame,
    idata_bm: az.InferenceData,
    idata_ou: az.InferenceData,
) -> dict:
    loo_bm = az.loo(
        idata_bm,
        pointwise=True,
    )

    loo_ou = az.loo(
        idata_ou,
        pointwise=True,
    )

    theta = (
        idata_ou.posterior["theta"]
        .values
        .ravel()
    )

    sigma_ou = (
        idata_ou.posterior["sigma"]
        .values
        .ravel()
    )

    sigma_bm = (
        idata_bm.posterior["sigma"]
        .values
        .ravel()
    )

    drift = (
        idata_bm.posterior["drift"]
        .values
        .ravel()
    )

    shift = (
        idata_ou.posterior["treatment_shift"]
        .values
        .ravel()
    )

    half_life = (
        np.log(2)
        / theta
    )

    delta_elpd = float(
        extract_loo_value(loo_ou, "elpd_loo")
        - extract_loo_value(loo_bm, "elpd_loo")
    )

    delta_se = float(
        np.sqrt(
            extract_loo_value(loo_ou, "se")**2
            + extract_loo_value(loo_bm, "se")**2
        )
    )

    row = {
        "analysis": args.analysis,
        "pathway": pathway,
        "n_transitions": len(df),
        "n_patients": df["patient_id"].nunique(),
        "theta_median": float(np.median(theta)),
        "theta_hdi_2.5": float(np.quantile(theta, 0.025)),
        "theta_hdi_97.5": float(np.quantile(theta, 0.975)),
        "return_half_life_months_median": float(
            np.median(half_life)
        ),
        "return_half_life_months_hdi_2.5": float(
            np.quantile(half_life, 0.025)
        ),
        "return_half_life_months_hdi_97.5": float(
            np.quantile(half_life, 0.975)
        ),
        "prob_theta_gt_threshold": float(
            np.mean(theta > THETA_MIN)
        ),
        "sigma_ou_median": float(
            np.median(sigma_ou)
        ),
        "sigma_brownian_median": float(
            np.median(sigma_bm)
        ),
        "brownian_drift_median": float(
            np.median(drift)
        ),
        "treatment_shift_median": float(
            np.median(shift)
        ),
        "treatment_shift_hdi_2.5": float(
            np.quantile(shift, 0.025)
        ),
        "treatment_shift_hdi_97.5": float(
            np.quantile(shift, 0.975)
        ),
        "loo_ou": extract_loo_value(loo_ou, "elpd_loo"),
        "loo_brownian": extract_loo_value(loo_bm, "elpd_loo"),
        "delta_elpd_OU_minus_BM": delta_elpd,
        "delta_elpd_approx_se": delta_se,
        "pareto_k_ou_max": extract_pareto_k_max(
            loo_ou
        ),
        "pareto_k_bm_max": extract_pareto_k_max(
            loo_bm
        ),
        "ou_divergences": int(
            idata_ou.sample_stats[
                "diverging"
            ].sum()
        ),
        "bm_divergences": int(
            idata_bm.sample_stats[
                "diverging"
            ].sum()
        ),
        "ou_rhat_max": extract_rhat_max(
            idata_ou
        ),
        "bm_rhat_max": extract_rhat_max(
            idata_bm
        ),
    }

    if (
        row["prob_theta_gt_threshold"] >= 0.95
        and delta_elpd > 2.0 * delta_se
    ):
        classification = "strongly_constrained"
    elif (
        row["prob_theta_gt_threshold"] >= 0.80
        and delta_elpd > 0
    ):
        classification = "weakly_constrained"
    elif abs(delta_elpd) <= 2.0 * delta_se:
        classification = "indeterminate_or_drift_like"
    else:
        classification = "OU_disfavored_or_reprogrammed"

    row["constraint_class"] = classification

    row["constraint_score"] = (
        row["prob_theta_gt_threshold"]
        * max(
            0.0,
            delta_elpd,
        )
    )

    return row, loo_bm, loo_ou


analysis_out = OUT_ROOT / args.analysis
analysis_out.mkdir(parents=True, exist_ok=True)

summary_rows = []
run_manifest_rows = []

print("=" * 76)
print("GSE116256 OU VS BROWNIAN MODELING")
print("=" * 76)
print(f"Analysis:       {args.analysis}")
print(f"Pathways:       {len(pathways)}")
print(f"Draws:          {args.draws}")
print(f"Tune:           {args.tune}")
print(f"Chains:         {args.chains}")
print(f"Target accept:  {args.target_accept}")
print(f"Min transitions:{args.min_transitions}")

for index, pathway in enumerate(pathways, start=1):
    df = eligible.loc[
        eligible["pathway"].eq(pathway)
    ].copy()

    print()
    print("-" * 76)
    print(
        f"[{index}/{len(pathways)}] {pathway}: "
        f"{len(df)} transitions, "
        f"{df.patient_id.nunique()} patients"
    )

    if len(df) < args.min_transitions:
        print("Skipping: insufficient transitions.")
        continue

    pathway_dir = (
        analysis_out
        / safe_name(pathway)
    )

    pathway_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        pathway_dir
        / "pathway_constraint_summary.csv"
    )

    if args.resume and summary_path.exists():
        existing = pd.read_csv(summary_path)
        if not existing.empty:
            summary_rows.extend(
                existing.to_dict("records")
            )
            print("Skipping existing completed pathway.")
            continue

    try:
        brownian_model = build_brownian(df)
        idata_bm = sample_model(
            brownian_model
        )

        ou_model = build_ou(df)
        idata_ou = sample_model(
            ou_model
        )

        idata_bm.to_netcdf(
            pathway_dir
            / "brownian_trace.nc"
        )

        idata_ou.to_netcdf(
            pathway_dir
            / "ou_trace.nc"
        )

        row, loo_bm, loo_ou = summarize_pathway(
            pathway,
            df,
            idata_bm,
            idata_ou,
        )

        try:
            comparison = az.compare(
                {
                    "OU": idata_ou,
                    "Brownian": idata_bm,
                },
                ic="loo",
            )
        except TypeError:
            comparison = az.compare(
                {
                    "OU": idata_ou,
                    "Brownian": idata_bm,
                }
            )

        comparison.to_csv(
            pathway_dir
            / "model_comparison_LOO.csv"
        )

        posterior_summary = pd.concat(
            [
                safe_az_summary(
                    idata_ou,
                    var_names=[
                        "theta",
                        "sigma",
                        "mu_population",
                        "mu_patient_sd",
                        "treatment_shift",
                    ],
                ).assign(model="OU"),
                safe_az_summary(
                    idata_bm,
                    var_names=[
                        "sigma",
                        "drift",
                    ],
                ).assign(model="Brownian"),
            ]
        )

        posterior_summary.to_csv(
            pathway_dir
            / "posterior_summary.csv"
        )

        pd.DataFrame([row]).to_csv(
            summary_path,
            index=False,
        )

        summary_rows.append(row)

        run_manifest_rows.append(
            {
                "pathway": pathway,
                "status": "complete",
                "n_transitions": len(df),
                "n_patients": df.patient_id.nunique(),
                "output_directory": str(
                    pathway_dir.resolve()
                ),
            }
        )

        print(
            f"Class: {row['constraint_class']} | "
            f"ΔELPD OU-BM: {row['delta_elpd_OU_minus_BM']:.3f} | "
            f"P(theta>{THETA_MIN:.3f}): "
            f"{row['prob_theta_gt_threshold']:.3f}"
        )

    except Exception as exc:
        warnings.warn(
            f"Pathway {pathway} failed: {exc}"
        )

        run_manifest_rows.append(
            {
                "pathway": pathway,
                "status": "failed",
                "n_transitions": len(df),
                "n_patients": df.patient_id.nunique(),
                "error": str(exc),
                "output_directory": str(
                    pathway_dir.resolve()
                ),
            }
        )

spectrum = pd.DataFrame(
    summary_rows
)

if not spectrum.empty:
    spectrum = spectrum.sort_values(
        [
            "constraint_score",
            "delta_elpd_OU_minus_BM",
            "theta_median",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    )

spectrum_path = (
    analysis_out
    / f"adult_AML_{args.analysis}_pathway_constraint_spectrum.csv"
)

spectrum.to_csv(
    spectrum_path,
    index=False,
)

run_manifest = pd.DataFrame(
    run_manifest_rows
)

run_manifest_path = (
    analysis_out
    / f"adult_AML_{args.analysis}_model_run_manifest.csv"
)

run_manifest.to_csv(
    run_manifest_path,
    index=False,
)

print()
print("=" * 76)
print("OU VS BROWNIAN MODELING COMPLETE")
print("=" * 76)
print(f"Constraint spectrum: {spectrum_path}")
print(f"Run manifest:        {run_manifest_path}")

if not spectrum.empty:
    print()
    print("Top pathways:")
    display = spectrum[
        [
            "pathway",
            "constraint_class",
            "theta_median",
            "return_half_life_months_median",
            "prob_theta_gt_threshold",
            "delta_elpd_OU_minus_BM",
            "delta_elpd_approx_se",
            "pareto_k_ou_max",
            "ou_divergences",
        ]
    ].head(20)

    print(display.to_string(index=False))

print("=" * 76)
