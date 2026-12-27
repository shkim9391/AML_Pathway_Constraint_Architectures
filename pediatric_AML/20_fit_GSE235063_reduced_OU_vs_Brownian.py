"""
20_fit_GSE235063_reduced_OU_vs_Brownian.py

Fit pathway-specific pooled Brownian and pooled post-treatment OU models for
GSE235063 pediatric AML.

Primary analysis:
    malignant_ge20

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
    mu_post + [x(t) - mu_post] exp(-theta dt),
    sigma^2/(2 theta) * [1 - exp(-2 theta dt)]
    + measurement_variance
)

where:
- theta is shared across patients for a pathway
- sigma is shared across patients for a pathway
- mu_post is the pooled post-treatment/relapse equilibrium
- no patient-specific equilibrium is estimated because each patient
  contributes only one diagnosis-to-relapse transition

Outputs
-------
outputs/20_GSE235063_reduced_OU_vs_Brownian/
└── malignant_ge20/
    ├── pediatric_AML_malignant_ge20_pathway_constraint_spectrum.csv
    ├── pediatric_AML_malignant_ge20_model_run_manifest.csv
    └── one subdirectory per pathway

Examples
--------
Test one pathway:
python 20_fit_GSE235063_reduced_OU_vs_Brownian.py \
  --analysis malignant_ge20 \
  --pathway OXIDATIVE_PHOSPHORYLATION \
  --draws 1000 \
  --tune 1000

Run all pathways:
python 20_fit_GSE235063_reduced_OU_vs_Brownian.py \
  --analysis malignant_ge20 \
  --all-pathways \
  --draws 2000 \
  --tune 2500
"""

from __future__ import annotations

from pathlib import Path
import argparse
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

ROOT = PROJECT_ROOT / "GSE235063"

TRANSITION_DIR = (
    ROOT
    / "outputs"
    / "19_GSE235063_pathway_transitions"
)

OUT_ROOT = (
    ROOT
    / "outputs"
    / "20_GSE235063_reduced_OU_vs_Brownian"
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

DEFAULT_ANALYSIS = "malignant_ge20"
DEFAULT_DRAWS = 2000
DEFAULT_TUNE = 2000
DEFAULT_CHAINS = 4
DEFAULT_CORES = 4
DEFAULT_TARGET_ACCEPT = 0.99
DEFAULT_SEED = 20260728

THETA_MIN = np.log(2) / 6.0

ANALYSIS_FILES = {
    "malignant_ge10": (
        TRANSITION_DIR
        / "pediatric_AML_malignant_ge10_pathway_transitions.csv"
    ),
    "malignant_ge20": (
        TRANSITION_DIR
        / "pediatric_AML_malignant_ge20_pathway_transitions.csv"
    ),
    "malignant_ge50": (
        TRANSITION_DIR
        / "pediatric_AML_malignant_ge50_pathway_transitions.csv"
    ),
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
        "Run Script 19 first."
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
    
if not args.all_pathways:
    available_pathways = set(
        pathway_counts["pathway"]
    )

    if args.pathway not in available_pathways:
        sys.exit(
            "ERROR: Requested pathway was not found: "
            f"{args.pathway}"
        )
    
    requested_count = int(
        pathway_counts.loc[
            pathway_counts["pathway"].eq(
                args.pathway
            ),
            "n_transitions",
        ].iloc[0]
    )
    
    if requested_count < args.min_transitions:
        sys.exit(
            f"ERROR: {args.pathway} has only "
            f"{requested_count} transitions; "
            f"minimum required is "
            f"{args.min_transitions}."
        )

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
            sigma=0.50,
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

    with pm.Model() as model:
        theta_raw = pm.Normal(
            "theta_raw",
            mu=0.0,
            sigma=1.0,
        )

        theta = pm.Deterministic(
            "theta",
            pt.exp(
                np.log(0.30)
                + 0.50 * theta_raw
            ),
        )

        sigma = pm.HalfNormal(
            "sigma",
            sigma=0.50,
        )

        mu_post = pm.Normal(
            "mu_post",
            mu=0.0,
            sigma=1.0,
        )

        decay = pt.exp(
            -theta * dt
        )

        mean = (
            mu_post
            + (x0 - mu_post) * decay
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


def extract_rhat_max(
    idata: az.InferenceData,
    var_names: list[str],
) -> float:
    """
    Return the maximum finite R-hat for selected posterior variables.
    """
    try:
        summary = az.summary(
            idata,
            var_names=var_names,
            kind="diagnostics",
        )
    except TypeError:
        summary = az.summary(
            idata,
            var_names=var_names,
        )

    rhat_column = None

    for candidate in [
        "r_hat",
        "rhat",
        "R_hat",
    ]:
        if candidate in summary.columns:
            rhat_column = candidate
            break

    if rhat_column is None:
        return np.nan

    values = pd.to_numeric(
        summary[rhat_column],
        errors="coerce",
    ).to_numpy(float)

    finite = values[
        np.isfinite(values)
    ]

    return (
        float(np.max(finite))
        if finite.size
        else np.nan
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


def extract_loo_value(
    result,
    key: str,
) -> float:
    aliases = {
        "elpd_loo": (
            "elpd_loo",
            "elpd",
        ),
        "se": (
            "se",
        ),
    }

    for candidate in aliases.get(
        key,
        (key,),
    ):
        if hasattr(result, candidate):
            value = getattr(
                result,
                candidate,
            )

            if value is not None:
                return float(value)

        try:
            value = result[candidate]

            if value is not None:
                return float(value)
        except Exception:
            pass

    if hasattr(result, "to_dict"):
        mapping = result.to_dict()

        for candidate in aliases.get(
            key,
            (key,),
        ):
            if candidate in mapping:
                return float(
                    mapping[candidate]
                )

    return np.nan


def extract_loo_i(
    loo_result,
) -> np.ndarray:
    if hasattr(loo_result, "loo_i"):
        return np.asarray(
            loo_result.loo_i,
            dtype=float,
        ).ravel()

    try:
        return np.asarray(
            loo_result["loo_i"],
            dtype=float,
        ).ravel()
    except Exception:
        return np.array(
            [],
            dtype=float,
        )

    
def as_bool(value) -> bool:
    if isinstance(
        value,
        (bool, np.bool_),
    ):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }
    
    
def reclassify_summary_row(
    row: pd.Series,
) -> pd.Series:
    prob_theta = float(
        row[
            "prob_theta_gt_threshold"
        ]
    )

    delta_elpd = float(
        row[
            "delta_elpd_OU_minus_BM"
        ]
    )

    delta_se = float(
        row[
            "delta_elpd_approx_se"
        ]
    )

    loo_reliable = as_bool(
        row["loo_reliable"]
    )

    ou_sampler_reliable = as_bool(
        row["ou_sampler_reliable"]
    )
    
    bm_sampler_reliable = as_bool(
        row["bm_sampler_reliable"]
    )

    diagnostics_pass = bool(
        ou_sampler_reliable
        and bm_sampler_reliable
    )

    loo_strong_support = bool(
        loo_reliable
        and np.isfinite(delta_se)
        and delta_elpd
        > 2.0 * delta_se
    )

    loo_positive_support = bool(
        np.isfinite(delta_elpd)
        and delta_elpd > 0
    )

    if not diagnostics_pass:
        classification = (
            "diagnostically_unreliable"
        )

    elif not loo_reliable:
        classification = (
            "indeterminate_or_influential"
        )

    elif (
        prob_theta >= 0.95
        and loo_strong_support
    ):
        classification = (
            "strongly_constrained"
        )

    elif (
        prob_theta >= 0.80
        and loo_positive_support
    ):
        classification = (
            "weakly_constrained"
        )

    elif (
        not np.isfinite(delta_se)
        or abs(delta_elpd)
        <= 2.0 * delta_se
    ):
        classification = (
            "indeterminate_or_drift_like"
        )

    else:
        classification = (
            "OU_disfavored_or_reprogrammed"
        )

    if prob_theta >= 0.95:
        theta_support_class = (
            "high_theta_support"
        )
    elif prob_theta >= 0.80:
        theta_support_class = (
            "moderate_theta_support"
        )
    else:
        theta_support_class = (
            "low_theta_support"
        )

    row["constraint_class"] = (
        classification
    )

    row["theta_support_class"] = (
        theta_support_class
    )

    row["constraint_score"] = (
        prob_theta
        * max(
            0.0,
            delta_elpd,
        )
        if (
            diagnostics_pass
            and loo_reliable
        )
        else 0.0
    )

    return row


def summarize_pathway(
    pathway: str,
    df: pd.DataFrame,
    idata_bm: az.InferenceData,
    idata_ou: az.InferenceData,
) -> tuple[dict, object, object]:
    loo_bm = az.loo(
        idata_bm,
        pointwise=True,
    )

    loo_ou = az.loo(
        idata_ou,
        pointwise=True,
    )

    loo_bm_value = extract_loo_value(
        loo_bm,
        "elpd_loo",
    )

    loo_ou_value = extract_loo_value(
        loo_ou,
        "elpd_loo",
    )

    loo_bm_se = extract_loo_value(
        loo_bm,
        "se",
    )

    loo_ou_se = extract_loo_value(
        loo_ou,
        "se",
    )

    delta_elpd = float(
        loo_ou_value
        - loo_bm_value
    )

    loo_i_bm = extract_loo_i(
        loo_bm
    )
    
    loo_i_ou = extract_loo_i(
        loo_ou
    )
    
    if (
        loo_i_bm.size == loo_i_ou.size
        and loo_i_bm.size > 1
    ):
        pointwise_difference = (
            loo_i_ou
            - loo_i_bm
        )
    
        delta_se = float(
            np.sqrt(
                pointwise_difference.size
                * np.var(
                    pointwise_difference,
                    ddof=1,
                )
            )
        )
    else:
        delta_se = float(
            np.sqrt(
                loo_ou_se**2
                + loo_bm_se**2
            )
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

    mu_post = (
        idata_ou.posterior["mu_post"]
        .values
        .ravel()
    )

    half_life = (
        np.log(2)
        / theta
    )

    pareto_k_ou = extract_pareto_k_max(
        loo_ou
    )

    pareto_k_bm = extract_pareto_k_max(
        loo_bm
    )

    ou_divergences = int(
        np.asarray(
            idata_ou.sample_stats[
                "diverging"
            ]
        ).sum()
    )

    bm_divergences = int(
        np.asarray(
            idata_bm.sample_stats[
                "diverging"
            ]
        ).sum()
    )

    ou_rhat_max = extract_rhat_max(
        idata_ou,
        var_names=[
            "theta",
            "sigma",
            "mu_post",
        ],
    )

    bm_rhat_max = extract_rhat_max(
        idata_bm,
        var_names=[
            "sigma",
            "drift",
        ],
    )

    loo_reliable = bool(
        np.isfinite(pareto_k_ou)
        and np.isfinite(pareto_k_bm)
        and pareto_k_ou <= 0.7
        and pareto_k_bm <= 0.7
    )

    ou_sampler_reliable = bool(
        ou_divergences == 0
        and np.isfinite(ou_rhat_max)
        and ou_rhat_max <= 1.01
    )

    bm_sampler_reliable = bool(
        bm_divergences == 0
        and np.isfinite(bm_rhat_max)
        and bm_rhat_max <= 1.01
    )

    row = {
        "analysis": args.analysis,
        "pathway": pathway,
        "n_transitions": len(df),
        "n_patients": int(
            df["patient_id"]
            .nunique()
        ),
        "theta_median": float(
            np.median(theta)
        ),
        "theta_hdi_2.5": float(
            np.quantile(
                theta,
                0.025,
            )
        ),
        "theta_hdi_97.5": float(
            np.quantile(
                theta,
                0.975,
            )
        ),
        "return_half_life_months_median": float(
            np.median(half_life)
        ),
        "return_half_life_months_hdi_2.5": float(
            np.quantile(
                half_life,
                0.025,
            )
        ),
        "return_half_life_months_hdi_97.5": float(
            np.quantile(
                half_life,
                0.975,
            )
        ),
        "prob_theta_gt_threshold": float(
            np.mean(
                theta > THETA_MIN
            )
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
        "mu_post_median": float(
            np.median(mu_post)
        ),
        "mu_post_hdi_2.5": float(
            np.quantile(
                mu_post,
                0.025,
            )
        ),
        "mu_post_hdi_97.5": float(
            np.quantile(
                mu_post,
                0.975,
            )
        ),
        "loo_ou": loo_ou_value,
        "loo_brownian": loo_bm_value,
        "delta_elpd_OU_minus_BM": (
            delta_elpd
        ),
        "delta_elpd_approx_se": (
            delta_se
        ),
        "pareto_k_ou_max": (
            pareto_k_ou
        ),
        "pareto_k_bm_max": (
            pareto_k_bm
        ),
        "loo_reliable": (
            loo_reliable
        ),
        "loo_requires_exact_refit": (
            not loo_reliable
        ),
        "ou_divergences": (
            ou_divergences
        ),
        "bm_divergences": (
            bm_divergences
        ),
        "ou_rhat_max": (
            ou_rhat_max
        ),
        "bm_rhat_max": (
            bm_rhat_max
        ),
        "ou_sampler_reliable": (
            ou_sampler_reliable
        ),
        "bm_sampler_reliable": (
            bm_sampler_reliable
        ),
    }

    diagnostics_pass = bool(
        ou_sampler_reliable
        and bm_sampler_reliable
    )
    
    loo_strong_support = bool(
        loo_reliable
        and np.isfinite(delta_se)
        and delta_elpd > 2.0 * delta_se
    )
    
    loo_positive_support = bool(
        np.isfinite(delta_elpd)
        and delta_elpd > 0
    )
    
    if not diagnostics_pass:
        classification = (
            "diagnostically_unreliable"
        )
    
    elif not loo_reliable:
        classification = (
            "indeterminate_or_influential"
        )
    
    elif (
        row[
            "prob_theta_gt_threshold"
        ] >= 0.95
        and loo_strong_support
    ):
        classification = (
            "strongly_constrained"
        )
    
    elif (
        row[
            "prob_theta_gt_threshold"
        ] >= 0.80
        and loo_positive_support
    ):
        classification = (
            "weakly_constrained"
        )
    
    elif (
        not np.isfinite(delta_se)
        or abs(delta_elpd)
        <= 2.0 * delta_se
    ):
        classification = (
            "indeterminate_or_drift_like"
        )
    
    else:
        classification = (
            "OU_disfavored_or_reprogrammed"
        )

    if (
        row[
            "prob_theta_gt_threshold"
        ] >= 0.95
    ):
        theta_support_class = (
            "high_theta_support"
        )
    
    elif (
        row[
            "prob_theta_gt_threshold"
        ] >= 0.80
    ):
        theta_support_class = (
            "moderate_theta_support"
        )
    
    else:
        theta_support_class = (
            "low_theta_support"
        )
    
    row["theta_support_class"] = (
        theta_support_class
    )

    row["constraint_class"] = (
        classification
    )

    row["constraint_score"] = (
        row[
            "prob_theta_gt_threshold"
        ]
        * max(
            0.0,
            delta_elpd,
        )
        if (
            diagnostics_pass
            and loo_reliable
        )
        else 0.0
    )

    return (
        row,
        loo_bm,
        loo_ou,
    )


analysis_out = OUT_ROOT / args.analysis
analysis_out.mkdir(parents=True, exist_ok=True)

summary_rows = []
run_manifest_rows = []

print("=" * 76)
print(
    "GSE235063 PEDIATRIC "
    "OU VS BROWNIAN MODELING"
)
print("=" * 76)
print(f"Analysis:       {args.analysis}")
print(f"Pathways:       {len(pathways)}")
print(f"Draws:          {args.draws}")
print(f"Tune:           {args.tune}")
print(f"Chains:         {args.chains}")
print(f"Target accept:  {args.target_accept}")
print(f"Min transitions:{args.min_transitions}")

for index, pathway in enumerate(
    pathways,
    start=1,
):
    df = eligible.loc[
        eligible["pathway"].eq(
            pathway
        )
    ].copy()

    if len(df) < args.min_transitions:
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

    if (
        args.resume
        and summary_path.exists()
    ):
        try:
            existing = pd.read_csv(
                summary_path
            )
        except Exception as exc:
            warnings.warn(
                f"Existing summary for {pathway} "
                f"could not be read and will be refit: {exc}"
            )
            existing = pd.DataFrame()
    
        if not existing.empty:
            summary_rows.extend(
                existing.to_dict(
                    "records"
                )
            )
    
            run_manifest_rows.append(
                {
                    "pathway": pathway,
                    "status": "complete",
                    "n_transitions": int(
                        len(df)
                    ),
                    "n_patients": int(
                        df["patient_id"].nunique()
                    ),
                    "error": "",
                    "output_directory": str(
                        pathway_dir.resolve()
                    ),
                    "summary_exists": True,
                }
            )
    
            print(
                f"[{index}/{len(pathways)}] "
                f"{pathway}: skipping completed pathway."
            )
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
                        "mu_post",
                    ],
                ).assign(
                    model="OU"
                ),
                safe_az_summary(
                    idata_bm,
                    var_names=[
                        "sigma",
                        "drift",
                    ],
                ).assign(
                    model="Brownian"
                ),
            ],
            axis=0,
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

all_summary_rows = []

for selected_pathway in pathways:
    selected_summary_path = (
        analysis_out
        / safe_name(selected_pathway)
        / "pathway_constraint_summary.csv"
    )

    if not selected_summary_path.exists():
        continue

    existing_summary = pd.read_csv(
        selected_summary_path
    )

    if existing_summary.empty:
        continue

    existing_summary = existing_summary.apply(
        reclassify_summary_row,
        axis=1,
    )

    existing_summary.to_csv(
        selected_summary_path,
        index=False,
    )

    all_summary_rows.extend(
        existing_summary.to_dict(
            "records"
        )
    )

spectrum = pd.DataFrame(
    all_summary_rows
)

if not spectrum.empty:
    spectrum = (
        spectrum
        .drop_duplicates(
            subset=["pathway"],
            keep="last",
        )
        .sort_values(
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
        .reset_index(drop=True)
    )


spectrum_path = (
    analysis_out
    / f"pediatric_AML_{args.analysis}_pathway_constraint_spectrum.csv"
)

spectrum.to_csv(
    spectrum_path,
    index=False,
)

failure_lookup = {
    row["pathway"]: row
    for row in run_manifest_rows
    if row.get("status") == "failed"
}

final_manifest_rows = []

for selected_pathway in pathways:
    selected_pathway_dir = (
        analysis_out
        / safe_name(selected_pathway)
    )

    selected_summary_path = (
        selected_pathway_dir
        / "pathway_constraint_summary.csv"
    )

    selected_df = eligible.loc[
        eligible["pathway"].eq(
            selected_pathway
        )
    ]

    summary_valid = False
    
    if selected_summary_path.exists():
        try:
            summary_check = pd.read_csv(
                selected_summary_path
            )
    
            summary_valid = bool(
                not summary_check.empty
                and "pathway"
                in summary_check.columns
            )
        except Exception:
            summary_valid = False
    
    if summary_valid:
        status = "complete"
        error = ""
    
    elif selected_pathway in failure_lookup:
        status = "failed"
        error = failure_lookup[
            selected_pathway
        ].get(
            "error",
            "",
        )
    
    else:
        status = "missing"
        error = (
            "No valid pathway_constraint_summary.csv "
            "was found."
        )

    final_manifest_rows.append(
        {
            "pathway": selected_pathway,
            "status": status,
            "n_transitions": int(
                len(selected_df)
            ),
            "n_patients": int(
                selected_df[
                    "patient_id"
                ].nunique()
            ),
            "error": error,
            "output_directory": str(
                selected_pathway_dir.resolve()
            ),
            "summary_file_exists": bool(
                selected_summary_path.exists()
            ),
            "summary_valid": bool(
                summary_valid
            ),
        }
    )

run_manifest = (
    pd.DataFrame(
        final_manifest_rows
    )
    .drop_duplicates(
        subset=["pathway"],
        keep="last",
    )
    .sort_values("pathway")
    .reset_index(drop=True)
)

run_manifest_path = (
    analysis_out
    / f"pediatric_AML_{args.analysis}_model_run_manifest.csv"
)

run_manifest.to_csv(
    run_manifest_path,
    index=False,
)

expected_pathways = len(pathways)

if len(spectrum) != expected_pathways:
    warnings.warn(
        "Constraint spectrum contains "
        f"{len(spectrum)} pathways; "
        f"expected {expected_pathways}."
    )

if spectrum.empty:
    warnings.warn(
        "Constraint spectrum is empty."
    )

else:
    if len(spectrum) != expected_pathways:
        warnings.warn(
            "Constraint spectrum contains "
            f"{len(spectrum)} pathways; "
            f"expected {expected_pathways}."
        )

    if (
        spectrum["pathway"].nunique()
        != expected_pathways
    ):
        warnings.warn(
            "Constraint spectrum does not contain "
            "the expected number of unique pathways."
        )

if len(run_manifest) != expected_pathways:
    warnings.warn(
        "Run manifest contains "
        f"{len(run_manifest)} rows; "
        f"expected {expected_pathways}."
    )

if run_manifest["pathway"].nunique() != expected_pathways:
    warnings.warn(
        "Run manifest does not contain "
        "the expected number of unique pathways."
    )

print()
print("=" * 76)
print("OU VS BROWNIAN MODELING COMPLETE")
print("=" * 76)
print(f"Constraint spectrum: {spectrum_path}")
print(f"Run manifest:        {run_manifest_path}")
print(
    "Manifest statuses:"
)

print(
    run_manifest["status"]
    .value_counts(dropna=False)
    .to_string()
)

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
