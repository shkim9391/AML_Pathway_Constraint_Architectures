"""
26_fit_GSE116256_reduced_OU_vs_Brownian.py

Fit pathway-specific reduced pooled Ornstein-Uhlenbeck and Brownian models
to harmonized GSE116256 adult AML diagnosis-to-treatment-follow-up
transitions.

Analysis structure
------------------
For each of the same 59 pathways:

    - five patients contribute one transition each;
    - x_diagnosis is the initial pathway state;
    - x_followup is the treatment-associated follow-up state;
    - dt_months is the elapsed time;
    - transition_measurement_variance is added to the process variance.

Brownian model
--------------
x_followup_i ~ Normal(
    x_diagnosis_i + beta * dt_i,
    sqrt(sigma^2 * dt_i + measurement_variance_i)
)

Reduced pooled OU model
-----------------------
x_followup_i ~ Normal(
    mu + (x_diagnosis_i - mu) * exp(-theta * dt_i),
    sqrt(
        sigma^2 / (2 * theta)
        * (1 - exp(-2 * theta * dt_i))
        + measurement_variance_i
    )
)

The OU parameters mu, theta, and sigma are pooled across patients within
each pathway. No patient-specific parameters, treatment-shift parameter,
or hierarchical equilibrium are included.

Model comparison
----------------
Models are compared using PSIS-LOO:

    delta_elpd = elpd_loo_OU - elpd_loo_Brownian

Positive delta_elpd favors OU.
Negative delta_elpd favors Brownian.

Important interpretation
------------------------
The GSE116256 endpoints are treatment-associated follow-up samples rather
than documented relapse samples. This is a harmonized sensitivity analysis,
not a direct adult diagnosis-to-relapse replication.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import traceback


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(
    "Molecular_Pathways_OU_Levy_Model/GSE116256"
)

INPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "25_harmonized_transitions"
    / "GSE116256_harmonized_transitions_malignant_ge10.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "26_reduced_OU_vs_Brownian"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = (
    OUTPUT_DIR
    / "GSE116256_reduced_OU_vs_Brownian_results_malignant_ge10.csv"
)

PARAMETER_FILE = (
    OUTPUT_DIR
    / "GSE116256_reduced_OU_vs_Brownian_parameters_malignant_ge10.csv"
)

POINTWISE_LOO_FILE = (
    OUTPUT_DIR
    / "GSE116256_reduced_OU_vs_Brownian_pointwise_LOO_malignant_ge10.csv"
)

DIAGNOSTICS_FILE = (
    OUTPUT_DIR
    / "GSE116256_reduced_OU_vs_Brownian_diagnostics_malignant_ge10.csv"
)

FAILURE_FILE = (
    OUTPUT_DIR
    / "GSE116256_reduced_OU_vs_Brownian_failures_malignant_ge10.csv"
)

RUN_CONFIG_FILE = (
    OUTPUT_DIR
    / "GSE116256_reduced_OU_vs_Brownian_run_config.json"
)

IDATA_DIR = OUTPUT_DIR / "idata"

# Saving all 118 fitted models is useful but consumes substantial disk space.
SAVE_IDATA = False

EXPECTED_N_PATHWAYS = 59
EXPECTED_N_TRANSITIONS_PER_PATHWAY = 5

# Sampling settings. Keep these identical to the pediatric reduced-model run
# if that run used different values.
N_CHAINS = 4
N_CORES = 4
N_TUNE = 1_500
N_DRAWS = 1_000
TARGET_ACCEPT = 0.99
RANDOM_SEED = 20260729

# Brownian drift matches the Brownian model described in the harmonized plan.
# Set to False only if the pediatric reduced Brownian model omitted drift.
BROWNIAN_INCLUDE_DRIFT = True

# Priors. These must remain identical across adult and pediatric harmonized
# analyses. Update here only if the pediatric reduced-model script used
# different values.
MU_PRIOR_SD = 2.0
THETA_PRIOR_SD = 1.0
SIGMA_PRIOR_SD = 1.0
DRIFT_PRIOR_SD = 1.0

# Numerical safeguards
MIN_DT_MONTHS = 1e-6
MIN_MEASUREMENT_VARIANCE = 1e-10
MIN_TOTAL_VARIANCE = 1e-10

# Classification used for a convenient preliminary summary.
# Script 27 may reclassify both cohorts using the exact same rule.
CLASSIFICATION_SE_MULTIPLIER = 1.0

# Suppress only repetitive warnings; warnings are still captured in outputs.
warnings.filterwarnings(
    "ignore",
    message="Estimated shape parameter of Pareto distribution",
)


# ---------------------------------------------------------------------
# Expected input columns and aliases
# ---------------------------------------------------------------------

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "patient_id": (
        "patient_id",
        "patient",
        "subject_id",
    ),
    "pathway": (
        "pathway",
        "pathway_name",
        "module",
    ),
    "x_diagnosis": (
        "x_diagnosis",
        "diagnosis_score",
        "pathway_score_diagnosis",
        "score_diagnosis",
        "x0",
    ),
    "x_followup": (
        "x_followup",
        "followup_score",
        "endpoint_score",
        "pathway_score_followup",
        "score_followup",
        "x1",
    ),
    "dt_months": (
        "dt_months",
        "delta_time_months",
        "interval_months",
    ),
    "dt_days": (
        "dt_days",
        "delta_time_days",
        "interval_days",
    ),
    "transition_measurement_variance": (
        "transition_measurement_variance",
        "measurement_variance",
        "total_measurement_variance",
        "combined_measurement_variance",
    ),
    "diagnosis_measurement_variance": (
        "diagnosis_measurement_variance",
        "measurement_variance_diagnosis",
    ),
    "followup_measurement_variance": (
        "followup_measurement_variance",
        "endpoint_measurement_variance",
        "measurement_variance_followup",
    ),
}


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def find_column(
    columns: list[str],
    aliases: tuple[str, ...],
    required: bool = True,
) -> str | None:
    """Resolve a column by exact or case-insensitive matching."""

    exact = set(columns)
    lower_lookup = {
        str(column).lower(): str(column)
        for column in columns
    }

    for alias in aliases:
        if alias in exact:
            return alias

        if alias.lower() in lower_lookup:
            return lower_lookup[alias.lower()]

    if required:
        raise KeyError(
            "Required column could not be identified.\n"
            f"Aliases: {list(aliases)}\n"
            f"Available columns: {columns}"
        )

    return None


def resolve_input_columns(
    table: pd.DataFrame,
) -> dict[str, str | None]:
    """Resolve required and optional transition-table columns."""

    columns = [str(column) for column in table.columns]

    resolved: dict[str, str | None] = {}

    required_names = (
        "patient_id",
        "pathway",
        "x_diagnosis",
        "x_followup",
    )

    for canonical_name in required_names:
        resolved[canonical_name] = find_column(
            columns,
            COLUMN_ALIASES[canonical_name],
            required=True,
        )

    resolved["dt_months"] = find_column(
        columns,
        COLUMN_ALIASES["dt_months"],
        required=False,
    )

    resolved["dt_days"] = find_column(
        columns,
        COLUMN_ALIASES["dt_days"],
        required=False,
    )

    if (
        resolved["dt_months"] is None
        and resolved["dt_days"] is None
    ):
        raise KeyError(
            "The transition table must contain either dt_months "
            "or dt_days."
        )

    for canonical_name in (
        "transition_measurement_variance",
        "diagnosis_measurement_variance",
        "followup_measurement_variance",
    ):
        resolved[canonical_name] = find_column(
            columns,
            COLUMN_ALIASES[canonical_name],
            required=False,
        )

    return resolved


def standardize_transition_table(
    raw_table: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """Construct the standardized model-input table."""

    resolved = resolve_input_columns(raw_table)

    table = pd.DataFrame(
        {
            "patient_id": (
                raw_table[resolved["patient_id"]]
                .astype("string")
                .str.strip()
            ),
            "pathway": (
                raw_table[resolved["pathway"]]
                .astype("string")
                .str.strip()
            ),
            "x_diagnosis": pd.to_numeric(
                raw_table[resolved["x_diagnosis"]],
                errors="coerce",
            ),
            "x_followup": pd.to_numeric(
                raw_table[resolved["x_followup"]],
                errors="coerce",
            ),
        }
    )

    if resolved["dt_months"] is not None:
        table["dt_months"] = pd.to_numeric(
            raw_table[resolved["dt_months"]],
            errors="coerce",
        )
    else:
        dt_days = pd.to_numeric(
            raw_table[resolved["dt_days"]],
            errors="coerce",
        )
        table["dt_months"] = dt_days / 30.4375

    if resolved["dt_days"] is not None:
        table["dt_days"] = pd.to_numeric(
            raw_table[resolved["dt_days"]],
            errors="coerce",
        )
    else:
        table["dt_days"] = table["dt_months"] * 30.4375

    transition_variance_column = resolved[
        "transition_measurement_variance"
    ]

    diagnosis_variance_column = resolved[
        "diagnosis_measurement_variance"
    ]

    followup_variance_column = resolved[
        "followup_measurement_variance"
    ]

    if transition_variance_column is not None:
        table["measurement_variance"] = pd.to_numeric(
            raw_table[transition_variance_column],
            errors="coerce",
        )

    elif (
        diagnosis_variance_column is not None
        and followup_variance_column is not None
    ):
        diagnosis_variance = pd.to_numeric(
            raw_table[diagnosis_variance_column],
            errors="coerce",
        )

        followup_variance = pd.to_numeric(
            raw_table[followup_variance_column],
            errors="coerce",
        )

        table["measurement_variance"] = (
            diagnosis_variance + followup_variance
        )

    else:
        raise KeyError(
            "No usable transition measurement variance was found.\n"
            "Script 25 should provide either:\n"
            "  transition_measurement_variance\n"
            "or both:\n"
            "  diagnosis_measurement_variance\n"
            "  followup_measurement_variance"
        )

    required_columns = [
        "patient_id",
        "pathway",
        "x_diagnosis",
        "x_followup",
        "dt_months",
        "measurement_variance",
    ]

    missing_mask = table[required_columns].isna().any(axis=1)

    if missing_mask.any():
        problematic = table.loc[missing_mask].copy()

        raise ValueError(
            "Missing required model inputs were found:\n"
            f"{problematic.to_string(index=False)}"
        )

    if (table["dt_months"] <= 0).any():
        problematic = table.loc[
            table["dt_months"] <= 0,
            ["patient_id", "pathway", "dt_months"],
        ]

        raise ValueError(
            "All transition intervals must be positive:\n"
            f"{problematic.to_string(index=False)}"
        )

    if (table["measurement_variance"] < 0).any():
        problematic = table.loc[
            table["measurement_variance"] < 0,
            [
                "patient_id",
                "pathway",
                "measurement_variance",
            ],
        ]

        raise ValueError(
            "Measurement variances cannot be negative:\n"
            f"{problematic.to_string(index=False)}"
        )

    table["dt_months"] = table["dt_months"].clip(
        lower=MIN_DT_MONTHS
    )

    table["measurement_variance"] = (
        table["measurement_variance"]
        .clip(lower=MIN_MEASUREMENT_VARIANCE)
    )

    duplicated = table.duplicated(
        subset=["patient_id", "pathway"],
        keep=False,
    )

    if duplicated.any():
        duplicate_rows = table.loc[
            duplicated,
            ["patient_id", "pathway"],
        ].sort_values(["pathway", "patient_id"])

        raise ValueError(
            "Each patient must contribute only one transition per pathway.\n"
            f"{duplicate_rows.to_string(index=False)}"
        )

    table = table.sort_values(
        ["pathway", "patient_id"]
    ).reset_index(drop=True)

    return table, resolved


def safe_slug(text: str) -> str:
    """Create a filesystem-safe pathway identifier."""

    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))
    slug = re.sub(r"_+", "_", slug).strip("_")

    return slug[:180] or "unnamed_pathway"


def scalar_value(value: Any) -> float:
    """Convert scalar-like ArviZ/xarray output to float."""

    return float(np.asarray(value).squeeze())


def get_elpd_value(loo_result: Any) -> float:
    """
    Retrieve total PSIS-LOO ELPD across ArviZ/ArviZ-stats versions.

    Possible field names include:
        elpd_loo
        elpd
        loo
    """

    candidate_names = (
        "elpd_loo",
        "elpd",
        "loo",
    )

    # First try normal attributes.
    for name in candidate_names:
        if hasattr(loo_result, name):
            return scalar_value(
                getattr(loo_result, name)
            )

    # ELPDData generally behaves like a pandas Series.
    if hasattr(loo_result, "index"):
        available_keys = [
            str(key)
            for key in loo_result.index
        ]

        for name in candidate_names:
            if name in available_keys:
                return scalar_value(
                    loo_result[name]
                )

    raise AttributeError(
        "Could not identify the total PSIS-LOO ELPD field.\n"
        f"Object type: {type(loo_result)}\n"
        f"Available index keys: "
        f"{list(getattr(loo_result, 'index', []))}\n"
        f"Available attributes: "
        f"{[name for name in dir(loo_result) if not name.startswith('_')]}"
    )


def get_loo_se(loo_result: Any) -> float:
    """Retrieve the PSIS-LOO standard error."""

    candidate_names = (
        "se",
        "elpd_se",
        "se_elpd",
    )

    for name in candidate_names:
        if hasattr(loo_result, name):
            return scalar_value(
                getattr(loo_result, name)
            )

    if hasattr(loo_result, "index"):
        available_keys = [
            str(key)
            for key in loo_result.index
        ]

        for name in candidate_names:
            if name in available_keys:
                return scalar_value(
                    loo_result[name]
                )

    raise AttributeError(
        "Could not identify the PSIS-LOO standard-error field.\n"
        f"Available keys: "
        f"{list(getattr(loo_result, 'index', []))}"
    )


def get_p_loo(loo_result: Any) -> float:
    """Retrieve the effective number of LOO parameters."""

    candidate_names = (
        "p_loo",
        "p",
    )

    for name in candidate_names:
        if hasattr(loo_result, name):
            return scalar_value(
                getattr(loo_result, name)
            )

    if hasattr(loo_result, "index"):
        available_keys = [
            str(key)
            for key in loo_result.index
        ]

        for name in candidate_names:
            if name in available_keys:
                return scalar_value(
                    loo_result[name]
                )

    return np.nan


def get_pointwise_loo(
    loo_result: Any,
) -> np.ndarray:
    """
    Retrieve pointwise PSIS-LOO contributions across API versions.
    """

    candidate_names = (
        "loo_i",
        "elpd_i",
    )

    for name in candidate_names:
        if hasattr(loo_result, name):
            return np.asarray(
                getattr(loo_result, name),
                dtype=float,
            ).reshape(-1)

    if hasattr(loo_result, "index"):
        available_keys = [
            str(key)
            for key in loo_result.index
        ]

        for name in candidate_names:
            if name in available_keys:
                return np.asarray(
                    loo_result[name],
                    dtype=float,
                ).reshape(-1)

    raise AttributeError(
        "Could not identify pointwise PSIS-LOO values.\n"
        f"Available keys: "
        f"{list(getattr(loo_result, 'index', []))}"
    )


def get_pareto_k(
    loo_result: Any,
) -> np.ndarray:
    """Retrieve pointwise Pareto-k diagnostics."""

    if hasattr(loo_result, "pareto_k"):
        return np.asarray(
            loo_result.pareto_k,
            dtype=float,
        ).reshape(-1)

    if (
        hasattr(loo_result, "index")
        and "pareto_k" in loo_result.index
    ):
        return np.asarray(
            loo_result["pareto_k"],
            dtype=float,
        ).reshape(-1)

    return np.full(
        EXPECTED_N_TRANSITIONS_PER_PATHWAY,
        np.nan,
        dtype=float,
    )


def get_loo_warning(
    loo_result: Any,
) -> bool:
    """Retrieve the ArviZ PSIS warning flag."""

    if hasattr(loo_result, "warning"):
        return bool(loo_result.warning)

    if (
        hasattr(loo_result, "index")
        and "warning" in loo_result.index
    ):
        return bool(loo_result["warning"])

    return False


def paired_delta_se(
    ou_loo_i: np.ndarray,
    brownian_loo_i: np.ndarray,
) -> float:
    """
    Calculate paired standard error of the pointwise ELPD difference.

    SE(delta ELPD) = sqrt(n * Var(pointwise differences))
    """

    difference = np.asarray(
        ou_loo_i - brownian_loo_i,
        dtype=float,
    )

    n_observations = difference.size

    if n_observations <= 1:
        return np.nan

    return float(
        np.sqrt(
            n_observations
            * np.var(difference, ddof=1)
        )
    )


def classify_model(
    delta_elpd: float,
    delta_se: float,
) -> str:
    """Classify pathway support using a configurable uncertainty rule."""

    if not np.isfinite(delta_elpd):
        return "unclassified"

    if not np.isfinite(delta_se) or delta_se <= 0:
        if delta_elpd > 0:
            return "OU_supported"
        if delta_elpd < 0:
            return "Brownian_supported"
        return "uncertain"

    threshold = (
        CLASSIFICATION_SE_MULTIPLIER
        * delta_se
    )

    if delta_elpd > threshold:
        return "OU_supported"

    if delta_elpd < -threshold:
        return "Brownian_supported"

    return "uncertain"


# ---------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------

def fit_brownian_model(
    pathway_data: pd.DataFrame,
    seed: int,
) -> az.InferenceData:
    """Fit the pooled Brownian transition model."""

    x0 = pathway_data["x_diagnosis"].to_numpy(dtype=float)
    x1 = pathway_data["x_followup"].to_numpy(dtype=float)
    dt = pathway_data["dt_months"].to_numpy(dtype=float)
    measurement_variance = pathway_data[
        "measurement_variance"
    ].to_numpy(dtype=float)

    coordinates = {
        "transition": pathway_data["patient_id"].astype(str).tolist()
    }

    with pm.Model(coords=coordinates) as model:
        x0_data = pm.Data(
            "x_diagnosis",
            x0,
            dims="transition",
        )

        dt_data = pm.Data(
            "dt_months",
            dt,
            dims="transition",
        )

        measurement_variance_data = pm.Data(
            "measurement_variance",
            measurement_variance,
            dims="transition",
        )

        sigma = pm.HalfNormal(
            "sigma",
            sigma=SIGMA_PRIOR_SD,
        )

        if BROWNIAN_INCLUDE_DRIFT:
            beta = pm.Normal(
                "beta",
                mu=0.0,
                sigma=DRIFT_PRIOR_SD,
            )

            transition_mean = (
                x0_data + beta * dt_data
            )
        else:
            transition_mean = x0_data

        process_variance = (
            sigma**2 * dt_data
        )

        total_variance = pm.Deterministic(
            "total_variance",
            pt.maximum(
                process_variance
                + measurement_variance_data,
                MIN_TOTAL_VARIANCE,
            ),
            dims="transition",
        )

        transition_sd = pt.sqrt(total_variance)

        pm.Normal(
            "x_followup",
            mu=transition_mean,
            sigma=transition_sd,
            observed=x1,
            dims="transition",
        )

        idata = pm.sample(
            draws=N_DRAWS,
            tune=N_TUNE,
            chains=N_CHAINS,
            cores=N_CORES,
            target_accept=TARGET_ACCEPT,
            random_seed=seed,
            return_inferencedata=True,
            progressbar=True,
        )
        
        idata = pm.compute_log_likelihood(
            idata,
            model=model,
            extend_inferencedata=True,
            progressbar=False,
        )

    return idata


def fit_ou_model(
    pathway_data: pd.DataFrame,
    seed: int,
) -> az.InferenceData:
    """Fit the reduced pooled OU transition model."""

    x0 = pathway_data["x_diagnosis"].to_numpy(dtype=float)
    x1 = pathway_data["x_followup"].to_numpy(dtype=float)
    dt = pathway_data["dt_months"].to_numpy(dtype=float)
    measurement_variance = pathway_data[
        "measurement_variance"
    ].to_numpy(dtype=float)

    coordinates = {
        "transition": pathway_data["patient_id"].astype(str).tolist()
    }

    with pm.Model(coords=coordinates) as model:
        x0_data = pm.Data(
            "x_diagnosis",
            x0,
            dims="transition",
        )

        dt_data = pm.Data(
            "dt_months",
            dt,
            dims="transition",
        )

        measurement_variance_data = pm.Data(
            "measurement_variance",
            measurement_variance,
            dims="transition",
        )

        mu = pm.Normal(
            "mu",
            mu=0.0,
            sigma=MU_PRIOR_SD,
        )

        theta = pm.HalfNormal(
            "theta",
            sigma=THETA_PRIOR_SD,
        )

        sigma = pm.HalfNormal(
            "sigma",
            sigma=SIGMA_PRIOR_SD,
        )

        decay = pt.exp(
            -theta * dt_data
        )

        transition_mean = pm.Deterministic(
            "transition_mean",
            mu + (x0_data - mu) * decay,
            dims="transition",
        )

        # Numerically stable form of:
        # sigma^2 / (2 theta) * (1 - exp(-2 theta dt))
        one_minus_decay_squared = (
            -pt.expm1(-2.0 * theta * dt_data)
        )

        process_variance = (
            sigma**2
            * one_minus_decay_squared
            / (2.0 * theta)
        )

        total_variance = pm.Deterministic(
            "total_variance",
            pt.maximum(
                process_variance
                + measurement_variance_data,
                MIN_TOTAL_VARIANCE,
            ),
            dims="transition",
        )

        transition_sd = pt.sqrt(total_variance)

        pm.Normal(
            "x_followup",
            mu=transition_mean,
            sigma=transition_sd,
            observed=x1,
            dims="transition",
        )

        idata = pm.sample(
            draws=N_DRAWS,
            tune=N_TUNE,
            chains=N_CHAINS,
            cores=N_CORES,
            target_accept=TARGET_ACCEPT,
            random_seed=seed,
            return_inferencedata=True,
            progressbar=True,
        )
        
        idata = pm.compute_log_likelihood(
            idata,
            model=model,
            extend_inferencedata=True,
            progressbar=False,
        )

    return idata


# ---------------------------------------------------------------------
# Model summaries
# ---------------------------------------------------------------------

def summarize_parameters(
    idata: az.InferenceData,
    pathway: str,
    model_name: str,
    variable_names: list[str],
) -> pd.DataFrame:
    """Create a tidy posterior parameter summary across ArviZ versions."""

    try:
        summary = az.summary(
            idata,
            var_names=variable_names,
            hdi_prob=0.94,
            round_to=None,
        )
    except TypeError:
        # Compatibility with versions whose summary interface
        # does not accept hdi_prob.
        summary = az.summary(
            idata,
            var_names=variable_names,
            round_to=None,
        )

    summary = summary.reset_index()

    first_column = summary.columns[0]

    if first_column != "parameter":
        summary = summary.rename(
            columns={first_column: "parameter"}
        )

    summary.insert(0, "model", model_name)
    summary.insert(0, "pathway", pathway)

    return summary


def model_diagnostics(
    idata: az.InferenceData,
    pathway: str,
    model_name: str,
    variable_names: list[str],
    loo_result: Any,
) -> dict[str, Any]:
    """Collect convergence, sampling, and PSIS diagnostics."""

    summary = az.summary(
        idata,
        var_names=variable_names,
        round_to=None,
    )

    divergences = int(
        np.asarray(
            idata.sample_stats["diverging"]
        ).sum()
    )

    max_rhat = (
        float(summary["r_hat"].max())
        if "r_hat" in summary.columns
        else np.nan
    )

    min_ess_bulk = (
        float(summary["ess_bulk"].min())
        if "ess_bulk" in summary.columns
        else np.nan
    )

    min_ess_tail = (
        float(summary["ess_tail"].min())
        if "ess_tail" in summary.columns
        else np.nan
    )

    pareto_k = get_pareto_k(
        loo_result
    )

    return {
        "pathway": pathway,
        "model": model_name,
        "divergences": divergences,
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess_bulk,
        "min_ess_tail": min_ess_tail,
        "max_pareto_k": float(
            np.nanmax(pareto_k)
        ),
        "n_pareto_k_gt_0_7": int(
            np.sum(pareto_k > 0.7)
        ),
        "n_pareto_k_gt_1_0": int(
            np.sum(pareto_k > 1.0)
        ),
        "loo_warning": get_loo_warning(
            loo_result
        ),
    }


def pointwise_loo_table(
    pathway_data: pd.DataFrame,
    pathway: str,
    ou_loo: Any,
    brownian_loo: Any,
) -> pd.DataFrame:
    """Create patient-level pointwise LOO contributions."""

    ou_loo_i = get_pointwise_loo(
        ou_loo
    )

    brownian_loo_i = get_pointwise_loo(
        brownian_loo
    )

    ou_pareto_k = get_pareto_k(
        ou_loo
    )

    brownian_pareto_k = get_pareto_k(
        brownian_loo
    )

    expected_n = len(pathway_data)

    for name, array in (
        ("ou_loo_i", ou_loo_i),
        ("brownian_loo_i", brownian_loo_i),
        ("ou_pareto_k", ou_pareto_k),
        ("brownian_pareto_k", brownian_pareto_k),
    ):
        if len(array) != expected_n:
            raise ValueError(
                f"{pathway}: {name} contains {len(array)} values, "
                f"but {expected_n} transitions were expected."
            )

    output = pathway_data[
        [
            "patient_id",
            "dt_days",
            "dt_months",
            "x_diagnosis",
            "x_followup",
            "measurement_variance",
        ]
    ].copy()

    output.insert(
        0,
        "pathway",
        pathway,
    )

    output["ou_loo_i"] = ou_loo_i
    output["brownian_loo_i"] = brownian_loo_i
    output["delta_loo_i"] = (
        ou_loo_i
        - brownian_loo_i
    )

    output["ou_pareto_k"] = (
        ou_pareto_k
    )

    output["brownian_pareto_k"] = (
        brownian_pareto_k
    )

    return output


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("GSE116256 reduced pooled OU versus Brownian fitting")
    print("=" * 78)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Script 25 transition table not found:\n{INPUT_FILE}\n\n"
            "Update INPUT_FILE if Script 25 used a different filename."
        )

    raw_table = pd.read_csv(INPUT_FILE)

    transition_table, resolved_columns = (
        standardize_transition_table(raw_table)
    )

    n_pathways = transition_table["pathway"].nunique()
    n_patients = transition_table["patient_id"].nunique()

    print(f"Input: {INPUT_FILE}")
    print(f"Rows: {len(transition_table)}")
    print(f"Patients: {n_patients}")
    print(f"Pathways: {n_pathways}")

    print("\nResolved input columns")
    print("-" * 78)

    for canonical_name, source_name in resolved_columns.items():
        print(f"{canonical_name}: {source_name}")

    if n_pathways != EXPECTED_N_PATHWAYS:
        raise ValueError(
            f"Expected {EXPECTED_N_PATHWAYS} pathways, "
            f"but found {n_pathways}."
        )

    pathway_counts = (
        transition_table.groupby("pathway")
        .size()
    )

    invalid_counts = pathway_counts.loc[
        pathway_counts
        != EXPECTED_N_TRANSITIONS_PER_PATHWAY
    ]

    if not invalid_counts.empty:
        raise ValueError(
            "Each pathway should contain exactly "
            f"{EXPECTED_N_TRANSITIONS_PER_PATHWAY} transitions.\n"
            f"{invalid_counts.to_string()}"
        )

    if SAVE_IDATA:
        IDATA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

    run_config = {
        "dataset": "GSE116256",
        "analysis": "harmonized_diagnosis_to_treatment_followup",
        "documented_relapse": False,
        "input_file": str(INPUT_FILE),
        "n_pathways": int(n_pathways),
        "n_patients": int(n_patients),
        "n_transitions_per_pathway":
            EXPECTED_N_TRANSITIONS_PER_PATHWAY,
        "n_chains": N_CHAINS,
        "n_cores": N_CORES,
        "n_tune": N_TUNE,
        "n_draws": N_DRAWS,
        "target_accept": TARGET_ACCEPT,
        "random_seed": RANDOM_SEED,
        "brownian_include_drift":
            BROWNIAN_INCLUDE_DRIFT,
        "priors": {
            "mu_prior_sd": MU_PRIOR_SD,
            "theta_prior_sd": THETA_PRIOR_SD,
            "sigma_prior_sd": SIGMA_PRIOR_SD,
            "drift_prior_sd": DRIFT_PRIOR_SD,
        },
        "classification_se_multiplier":
            CLASSIFICATION_SE_MULTIPLIER,
        "save_idata": SAVE_IDATA,
    }

    with RUN_CONFIG_FILE.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            run_config,
            handle,
            indent=2,
        )

    result_rows: list[dict[str, Any]] = []
    parameter_tables: list[pd.DataFrame] = []
    pointwise_tables: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    pathways = sorted(
        transition_table["pathway"].unique()
    )

    for pathway_index, pathway in enumerate(
        pathways,
        start=1,
    ):
        pathway_data = (
            transition_table.loc[
                transition_table["pathway"].eq(pathway)
            ]
            .sort_values("patient_id")
            .reset_index(drop=True)
        )

        print("\n" + "=" * 78)
        print(
            f"[{pathway_index:02d}/{len(pathways):02d}] "
            f"{pathway}"
        )
        print("=" * 78)

        pathway_seed = (
            RANDOM_SEED
            + pathway_index * 100
        )

        try:
            print("Fitting Brownian model...")

            brownian_idata = fit_brownian_model(
                pathway_data,
                seed=pathway_seed + 1,
            )

            print("Fitting reduced pooled OU model...")

            ou_idata = fit_ou_model(
                pathway_data,
                seed=pathway_seed + 2,
            )

            print("Calculating PSIS-LOO...")

            brownian_loo = az.loo(
                brownian_idata,
                pointwise=True,
            )

            ou_loo = az.loo(
                ou_idata,
                pointwise=True,
            )

            brownian_elpd = get_elpd_value(
                brownian_loo
            )
            
            ou_elpd = get_elpd_value(
                ou_loo
            )
            
            brownian_se = get_loo_se(
                brownian_loo
            )
            
            ou_se = get_loo_se(
                ou_loo
            )

            delta_elpd = (
                ou_elpd - brownian_elpd
            )

            ou_loo_i = get_pointwise_loo(
                ou_loo
            )
            
            brownian_loo_i = get_pointwise_loo(
                brownian_loo
            )
            
            delta_se = paired_delta_se(
                ou_loo_i,
                brownian_loo_i,
            )

            evidence_class = classify_model(
                delta_elpd,
                delta_se,
            )

            preferred_model = (
                "OU"
                if delta_elpd > 0
                else "Brownian"
                if delta_elpd < 0
                else "Tie"
            )

            result_row = {
                "pathway": pathway,
                "n_transitions": len(pathway_data),
                "n_patients": pathway_data["patient_id"].nunique(),
                "brownian_elpd_loo": brownian_elpd,
                "brownian_se": brownian_se,
                "brownian_p_loo": get_p_loo(brownian_loo),
                "ou_elpd_loo": ou_elpd,
                "ou_se": ou_se,
                "ou_p_loo": get_p_loo(ou_loo),
                "delta_elpd_ou_minus_brownian": delta_elpd,
                "delta_elpd_se": delta_se,
                "delta_elpd_over_se": (
                    delta_elpd / delta_se
                    if np.isfinite(delta_se) and delta_se > 0
                    else np.nan
                ),
                "preferred_model_by_sign": preferred_model,
                "evidence_class": evidence_class,
                "classification_se_multiplier":
                    CLASSIFICATION_SE_MULTIPLIER,
                "brownian_max_pareto_k": float(
                    np.nanmax(get_pareto_k(brownian_loo))
                ),
                "ou_max_pareto_k": float(
                    np.nanmax(get_pareto_k(ou_loo))
                ),
                "brownian_loo_warning":
                    get_loo_warning(brownian_loo),
                "ou_loo_warning":
                    get_loo_warning(ou_loo),
                "mean_dt_months":
                    pathway_data["dt_months"].mean(),
                "minimum_dt_months":
                    pathway_data["dt_months"].min(),
                "maximum_dt_months":
                    pathway_data["dt_months"].max(),
            }
            
            brownian_variables = ["sigma"]
            
            if BROWNIAN_INCLUDE_DRIFT:
                brownian_variables.append("beta")
            
            brownian_parameter_table = summarize_parameters(
                brownian_idata,
                pathway=pathway,
                model_name="Brownian",
                variable_names=brownian_variables,
            )
            
            ou_parameter_table = summarize_parameters(
                ou_idata,
                pathway=pathway,
                model_name="OU",
                variable_names=[
                    "mu",
                    "theta",
                    "sigma",
                ],
            )
            
            brownian_diagnostic_row = model_diagnostics(
                brownian_idata,
                pathway=pathway,
                model_name="Brownian",
                variable_names=brownian_variables,
                loo_result=brownian_loo,
            )
            
            ou_diagnostic_row = model_diagnostics(
                ou_idata,
                pathway=pathway,
                model_name="OU",
                variable_names=[
                    "mu",
                    "theta",
                    "sigma",
                ],
                loo_result=ou_loo,
            )
            
            pathway_pointwise_table = pointwise_loo_table(
                pathway_data,
                pathway=pathway,
                ou_loo=ou_loo,
                brownian_loo=brownian_loo,
            )
            
            # Append only after all fitting and postprocessing succeeded.
            result_rows.append(result_row)
            
            parameter_tables.append(
                brownian_parameter_table
            )
            parameter_tables.append(
                ou_parameter_table
            )
            
            diagnostic_rows.append(
                brownian_diagnostic_row
            )
            diagnostic_rows.append(
                ou_diagnostic_row
            )
            
            pointwise_tables.append(
                pathway_pointwise_table
            )

            brownian_variables = ["sigma"]

            if BROWNIAN_INCLUDE_DRIFT:
                brownian_variables.append("beta")

            parameter_tables.append(
                summarize_parameters(
                    brownian_idata,
                    pathway=pathway,
                    model_name="Brownian",
                    variable_names=brownian_variables,
                )
            )

            parameter_tables.append(
                summarize_parameters(
                    ou_idata,
                    pathway=pathway,
                    model_name="OU",
                    variable_names=[
                        "mu",
                        "theta",
                        "sigma",
                    ],
                )
            )

            diagnostic_rows.append(
                model_diagnostics(
                    brownian_idata,
                    pathway=pathway,
                    model_name="Brownian",
                    variable_names=brownian_variables,
                    loo_result=brownian_loo,
                )
            )

            diagnostic_rows.append(
                model_diagnostics(
                    ou_idata,
                    pathway=pathway,
                    model_name="OU",
                    variable_names=[
                        "mu",
                        "theta",
                        "sigma",
                    ],
                    loo_result=ou_loo,
                )
            )

            pointwise_tables.append(
                pointwise_loo_table(
                    pathway_data,
                    pathway=pathway,
                    ou_loo=ou_loo,
                    brownian_loo=brownian_loo,
                )
            )

            if SAVE_IDATA:
                pathway_slug = safe_slug(pathway)

                brownian_idata.to_netcdf(
                    IDATA_DIR
                    / f"{pathway_slug}_Brownian.nc"
                )

                ou_idata.to_netcdf(
                    IDATA_DIR
                    / f"{pathway_slug}_OU.nc"
                )

            print(
                f"Brownian ELPD: {brownian_elpd:.3f}"
            )
            print(f"OU ELPD: {ou_elpd:.3f}")
            print(
                "Delta ELPD (OU - Brownian): "
                f"{delta_elpd:.3f} ± {delta_se:.3f}"
            )
            print(f"Class: {evidence_class}")

        except Exception as error:
            print(
                f"FAILED: {type(error).__name__}: {error}"
            )

            failure_rows.append(
                {
                    "pathway": pathway,
                    "pathway_index": pathway_index,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                }
            )

        # Save incremental outputs after every pathway.
        if result_rows:
            pd.DataFrame(result_rows).to_csv(
                RESULTS_FILE,
                index=False,
            )

        if parameter_tables:
            pd.concat(
                parameter_tables,
                ignore_index=True,
            ).to_csv(
                PARAMETER_FILE,
                index=False,
            )

        if pointwise_tables:
            pd.concat(
                pointwise_tables,
                ignore_index=True,
            ).to_csv(
                POINTWISE_LOO_FILE,
                index=False,
            )

        if diagnostic_rows:
            pd.DataFrame(
                diagnostic_rows
            ).to_csv(
                DIAGNOSTICS_FILE,
                index=False,
            )

        if failure_rows:
            pd.DataFrame(
                failure_rows
            ).to_csv(
                FAILURE_FILE,
                index=False,
            )

    if not result_rows:
        raise RuntimeError(
            "No pathway models completed successfully."
        )

    results = pd.DataFrame(result_rows)

    results["ou_rank"] = (
        results[
            "delta_elpd_ou_minus_brownian"
        ]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    results = results.sort_values(
        [
            "delta_elpd_ou_minus_brownian",
            "pathway",
        ],
        ascending=[False, True],
    ).reset_index(drop=True)

    results.to_csv(
        RESULTS_FILE,
        index=False,
    )

    class_counts = (
        results["evidence_class"]
        .value_counts(dropna=False)
    )

    print("\n" + "=" * 78)
    print("Completed GSE116256 reduced pooled model comparison")
    print("=" * 78)
    print(f"Successful pathways: {len(results)}")
    print(f"Failed pathways: {len(failure_rows)}")

    print("\nEvidence-class frequencies")
    print("-" * 78)
    print(class_counts.to_string())

    print("\nTop OU-ranked pathways")
    print("-" * 78)
    print(
        results[
            [
                "ou_rank",
                "pathway",
                "delta_elpd_ou_minus_brownian",
                "delta_elpd_se",
                "evidence_class",
                "ou_max_pareto_k",
                "brownian_max_pareto_k",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\nTop Brownian-ranked pathways")
    print("-" * 78)
    print(
        results[
            [
                "ou_rank",
                "pathway",
                "delta_elpd_ou_minus_brownian",
                "delta_elpd_se",
                "evidence_class",
                "ou_max_pareto_k",
                "brownian_max_pareto_k",
            ]
        ]
        .tail(10)
        .sort_values(
            "delta_elpd_ou_minus_brownian"
        )
        .to_string(index=False)
    )

    print("\nOutputs")
    print("-" * 78)
    print(RESULTS_FILE)
    print(PARAMETER_FILE)
    print(POINTWISE_LOO_FILE)
    print(DIAGNOSTICS_FILE)
    print(RUN_CONFIG_FILE)

    if failure_rows:
        print(FAILURE_FILE)

    if SAVE_IDATA:
        print(IDATA_DIR)

    print("\nInterpretation warning")
    print("-" * 78)
    print(
        "Each pathway contains only five transitions. PSIS-LOO "
        "and pathway classifications may therefore be sensitive "
        "to individual patients. Inspect Pareto-k values, "
        "convergence diagnostics, and pointwise ELPD differences "
        "before biological interpretation."
    )


if __name__ == "__main__":
    main()
