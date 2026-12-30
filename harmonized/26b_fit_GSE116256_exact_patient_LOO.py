"""Exact adult leave-one-patient-out CV using the corrected Script 26 model.

For each pathway, fit Brownian and OU to four patients and predict the
held-out fifth patient's observed follow-up conditional on its baseline,
elapsed time and supplied measurement variance. Integrate its Normal
density over actual refitted posterior draws (no PSIS).
The diagnosis reference and upstream pathway scores are fixed as in Step 26;
this is conditional transition prediction, not nested preprocessing CV.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.special import logsumexp

DATASET = "GSE116256"
N_PATHWAYS = 59
N_PATIENTS = 5
MODELS = ("Brownian", "OU")
ENGINE_NAME = "26_fit_GSE116256_reduced_OU_vs_Brownian.py"
ANALYSIS = "adult_exact_patient_loo_ge10_v1"
PREFIX = "GSE116256_exact_LOO_"
OUT_NAME = "26b_exact_patient_LOO"
MAX_RHAT = 1.01
MIN_ESS_BULK = 100
MIN_ESS_TAIL = 100
MODEL_CONFIG_KEYS = (
    "n_chains", "n_cores", "n_tune", "n_draws", "target_accept",
    "random_seed", "brownian_include_drift", "priors", "classification_se_multiplier",
    "software", "state_scale", "measurement_variance_method", "malignant_cell_threshold",
)
FOLD_COLUMNS = [
    "pathway", "heldout_patient_id", "model", "n_train", "training_patient_ids",
    "seed", "predictive_log_density", "n_posterior_draws", "chain_log_density_min",
    "chain_log_density_max", "divergences", "max_rhat", "min_ess_bulk",
    "min_ess_tail", "sampling_pass",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_engine(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("step26_common_engine", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import common Step 26 engine: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def atomic_csv(path, table):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temp, index=False)
    temp.replace(path)


def canonical_pathway(name):
    return str(name).strip().upper().removeprefix("PATHWAY__")


def common_signature(engine):
    """Match the model/sampler settings in the successful original Step 26 run."""
    return {
        "n_chains": engine.N_CHAINS, "n_cores": engine.N_CORES,
        "n_tune": engine.N_TUNE, "n_draws": engine.N_DRAWS,
        "target_accept": engine.TARGET_ACCEPT, "random_seed": engine.RANDOM_SEED,
        "brownian_include_drift": engine.BROWNIAN_INCLUDE_DRIFT,
        "priors": {
            "mu_prior_sd": engine.MU_PRIOR_SD,
            "theta_prior_distribution": "LogNormal",
            "theta_log_mean": float(engine.THETA_PRIOR_LOG_MEAN),
            "theta_log_sd": engine.THETA_PRIOR_LOG_SD,
            "sigma_prior_sd": engine.SIGMA_PRIOR_SD,
            "drift_prior_sd": engine.DRIFT_PRIOR_SD,
        },
        "classification_se_multiplier": engine.CLASSIFICATION_SE_MULTIPLIER,
        "state_scale": engine.STATE_SCALE,
        "measurement_variance_method": "analytical_mean_variance",
        "malignant_cell_threshold": 10,
    }


def validate_inputs(root, engine_path):
    engine = load_engine(engine_path)
    base = Path(root) / DATASET / "outputs"
    input_path = base / "25_harmonized_transitions" / "GSE116256_harmonized_transitions_malignant_ge10.csv"
    base_config_path = base / "26_reduced_OU_vs_Brownian" / "GSE116256_reduced_OU_vs_Brownian_run_config.json"
    cfg = read_json(base_config_path)
    if (cfg.get("dataset") != DATASET or cfg.get("complete") is not True or
            cfg.get("analysis") != "common_reduced_model_ge10_v2" or
            cfg.get("n_successful_pathways") != N_PATHWAYS or cfg.get("n_patients") != N_PATIENTS):
        raise ValueError("Expected completed corrected adult Step 26 common-model run.")
    for key, val in common_signature(engine).items():
        if cfg.get(key) != val:
            raise ValueError(f"Step 26 configuration mismatch: {key}")
    if cfg.get("script_sha256") != sha256(engine_path) or cfg.get("input_sha256") != sha256(input_path):
        raise ValueError("Step 26 engine/input changed since original common-model fit. Match the archived run first.")
    raw = pd.read_csv(input_path)
    table, _ = engine.standardize_transition_table(engine.prepare_cohort_input(raw, "adult"))
    # Validate the whole panel before selecting a smoke-test pathway.
    if len(table) != N_PATHWAYS * N_PATIENTS or table.pathway.nunique() != N_PATHWAYS or table.patient_id.nunique() != N_PATIENTS:
        raise ValueError("Required complete 59-pathway x 5-patient adult panel.")
    if table.duplicated(["pathway", "patient_id"]).any() or not table.groupby("pathway").patient_id.nunique().eq(N_PATIENTS).all():
        raise ValueError("Expected exactly one row per patient per pathway.")
    if not table.groupby("patient_id").pathway.nunique().eq(N_PATHWAYS).all():
        raise ValueError("The same five patients must appear for every pathway.")
    if table.pathway.map(canonical_pathway).nunique() != N_PATHWAYS:
        raise ValueError("Pathway name collision after prefix normalization.")
    for col in ("diagnosis_n_malignant_cells", "followup_n_malignant_cells", "malignant_threshold"):
        if col not in raw:
            raise ValueError(f"Missing Step 25 eligibility column: {col}")
        valid = pd.to_numeric(raw[col], errors="coerce").eq(10) if col == "malignant_threshold" else pd.to_numeric(raw[col], errors="coerce").ge(10)
        if not valid.all():
            raise ValueError(f"Invalid malignant cell eligibility in {col}")
    return engine, table, cfg, input_path, base_config_path


def per_draw_log_density(model, x0, x1, dt, mv, params, variance_floor):
    """Evaluate the same conditional Normal transition density as Step 26."""
    if not np.isfinite([x0, x1, dt, mv]).all() or dt <= 0 or mv < 0:
        raise ValueError("Invalid held-out transition inputs.")
    sigma = np.asarray(params["sigma"], dtype=float)
    if not (np.isfinite(sigma) & (sigma > 0)).all():
        raise ValueError("Nonfinite/nonpositive posterior sigma.")
    if model == "Brownian":
        mean = x0 + np.asarray(params["beta"], dtype=float) * dt
        process_var = sigma**2 * dt
    elif model == "OU":
        mu, theta = (np.asarray(params[k], dtype=float) for k in ("mu", "theta"))
        if not (np.isfinite(theta) & (theta > 0)).all():
            raise ValueError("Nonfinite/nonpositive posterior theta.")
        mean = mu + (x0 - mu) * np.exp(-theta * dt)
        process_var = sigma**2 * (-np.expm1(-2.0 * theta * dt)) / (2.0 * theta)
    else:
        raise ValueError(f"Unknown model: {model}")
    variance = np.maximum(process_var + mv, variance_floor)
    log_density = -0.5 * (np.log(2.0 * np.pi) + np.log(variance) + (x1 - mean)**2 / variance)
    if not np.isfinite(log_density).all():
        raise ValueError("Nonfinite held-out log density.")
    return log_density


def posterior_predictive_log_density(log_density):
    """Stable log(mean(exp(log_likelihood))), not mean(log_likelihood)."""
    log_density = np.asarray(log_density, dtype=float)
    if log_density.size == 0 or not np.isfinite(log_density).all():
        raise ValueError("Missing/nonfinite posterior log densities.")
    return float(logsumexp(log_density) - np.log(log_density.size))


def sampling_diagnostics(idata, az, variable_names):
    # Use high-precision summaries; reject unavailable diagnostics.
    summary = az.summary(idata, var_names=variable_names, round_to=10)
    required = ("r_hat", "ess_bulk", "ess_tail")
    if not all(k in summary.columns for k in required):
        raise ValueError("ArviZ did not provide R-hat and bulk/tail ESS.")
    stats = summary.loc[:, list(required)].to_numpy(dtype=float)
    finite = bool(len(stats) == len(variable_names) and np.isfinite(stats).all())
    div = int(np.asarray(idata.sample_stats["diverging"]).sum())
    worst_rhat = float(summary["r_hat"].max()) if finite else np.nan
    min_bulk = float(summary["ess_bulk"].min()) if finite else np.nan
    min_tail = float(summary["ess_tail"].min()) if finite else np.nan
    passed = bool(finite and div == 0 and worst_rhat <= MAX_RHAT and min_bulk >= MIN_ESS_BULK and min_tail >= MIN_ESS_TAIL)
    return dict(divergences=div, max_rhat=worst_rhat, min_ess_bulk=min_bulk, min_ess_tail=min_tail, sampling_pass=passed)


def fit_fold(engine, train, held, model, seed, az):
    patient = str(held["patient_id"])
    patients = sorted(train.patient_id.astype(str).tolist())
    if len(train) != 4 or len(set(patients)) != 4 or patient in patients:
        raise ValueError("Patient leakage or incorrect training fold.")
    if model == "Brownian":
        idata = engine.fit_brownian_model(train, seed=seed)
        var_names = ["sigma", "beta"]  # common engine validated above includes drift
    else:
        idata = engine.fit_ou_model(train, seed=seed)
        var_names = ["sigma", "mu", "theta"]
    posterior = {var: np.asarray(idata.posterior[var].values, dtype=float) for var in var_names}
    # These are scalar parameters with exactly chain x draw dimensions.
    if any(v.shape != (engine.N_CHAINS, engine.N_DRAWS) for v in posterior.values()):
        raise ValueError("Unexpected posterior scalar draw shape.")
    logd = per_draw_log_density(model, float(held.x_diagnosis), float(held.x_followup),
                                float(held.dt_months), float(held.measurement_variance),
                                posterior, engine.MIN_TOTAL_VARIANCE)
    chain_lpd = np.array([posterior_predictive_log_density(chain) for chain in logd])
    return dict(pathway=str(held.pathway), heldout_patient_id=patient, model=model, n_train=len(train),
                training_patient_ids=json.dumps(patients), seed=seed,
                predictive_log_density=posterior_predictive_log_density(logd),
                n_posterior_draws=logd.size, chain_log_density_min=float(chain_lpd.min()),
                chain_log_density_max=float(chain_lpd.max()),
                **sampling_diagnostics(idata, az, var_names))


def bool_series(s):
    if pd.api.types.is_bool_dtype(s): return s.fillna(False)
    values = s.astype(str).str.lower()
    if not values.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Ambiguous fold diagnostic flags.")
    return values.isin(["true", "1"])


def validate_fold_rows(folds, pathways, patients, expected_draws, require_complete=True):
    missing = set(FOLD_COLUMNS) - set(folds.columns)
    if missing:
        raise ValueError(f"Missing fold columns: {sorted(missing)}")
    if folds.duplicated(["pathway", "heldout_patient_id", "model"]).any():
        raise ValueError("Duplicated fold results. Refusing to aggregate.")
    expected = {(p, i, m) for p in pathways for i in patients for m in MODELS}
    observed = set(folds[["pathway", "heldout_patient_id", "model"]].itertuples(index=False, name=None))
    if not observed <= expected or (require_complete and observed != expected):
        raise ValueError(f"Fold grid mismatch: observed {len(observed)}, expected {len(expected)}.")
    if not np.isfinite(pd.to_numeric(folds.predictive_log_density, errors="coerce")).all():
        raise ValueError("Nonfinite hold-out predictive score in checkpoint.")
    if not folds.n_posterior_draws.eq(expected_draws).all() or not folds.n_train.eq(4).all():
        raise ValueError("Posterior draw count or training fold size mismatch.")
    for row in folds.itertuples(index=False):
        train_ids = json.loads(row.training_patient_ids)
        if len(train_ids) != 4 or set(train_ids) != set(patients) - {row.heldout_patient_id}:
            raise ValueError("Invalid training IDs in fold audit.")
    flags = bool_series(folds.sampling_pass)
    expected_flags = (folds.divergences.eq(0) & folds.max_rhat.le(MAX_RHAT) &
                      folds.min_ess_bulk.ge(MIN_ESS_BULK) & folds.min_ess_tail.ge(MIN_ESS_TAIL) &
                      np.isfinite(folds[["max_rhat", "min_ess_bulk", "min_ess_tail"]]).all(axis=1))
    if not flags.eq(expected_flags).all():
        raise ValueError("Fold sampling flags do not match stated diagnostic criteria.")


def summarize_folds(folds, engine):
    """Exactly one paired OU/Brownian log predictive density per held-out patient."""
    points = folds.pivot(index=["pathway", "heldout_patient_id"], columns="model",
                         values="predictive_log_density").reset_index()
    points.columns.name = None
    points = points.rename(columns={"Brownian": "brownian_exact_loo_i", "OU": "ou_exact_loo_i"})
    if points[["brownian_exact_loo_i", "ou_exact_loo_i"]].isna().any().any():
        raise ValueError("Incomplete paired prediction.")
    points["delta_loo_i"] = points.ou_exact_loo_i - points.brownian_exact_loo_i
    fold = folds.assign(sampling_pass=bool_series(folds.sampling_pass))
    point_diag = fold.pivot(index=["pathway", "heldout_patient_id"], columns="model", values="sampling_pass").reset_index()
    point_diag.columns.name = None
    point_diag = point_diag.rename(columns={"Brownian":"brownian_sampling_pass", "OU":"ou_sampling_pass"})
    points = points.merge(point_diag, on=["pathway","heldout_patient_id"], validate="one_to_one")
    results=[]
    for pathway, g in points.groupby("pathway", sort=True):
        f = fold.loc[fold.pathway.eq(pathway)]
        n = len(g)
        if n != N_PATIENTS or len(f) != 2*N_PATIENTS:
            raise ValueError(f"Incomplete folds for {pathway}.")
        d = g.delta_loo_i.to_numpy(float)
        delta = float(d.sum())
        se = float(engine.paired_delta_se(g.ou_exact_loo_i.to_numpy(float), g.brownian_exact_loo_i.to_numpy(float)))
        results.append(dict(pathway=pathway, n_transitions=n, n_patients=n,
                        brownian_elpd_loo=float(g.brownian_exact_loo_i.sum()),
                        ou_elpd_loo=float(g.ou_exact_loo_i.sum()),
                        delta_elpd_ou_minus_brownian=delta, delta_elpd_se=se,
                        evidence_class=engine.classify_model(delta,se),
                        exact_all_folds_sampling_pass=bool(f.sampling_pass.all()),
                        n_fits_sampling_pass=int(f.sampling_pass.sum()), n_model_fits=len(f),
                        n_heldout_ou_positive=int((d > 0).sum()),
                        min_heldout_delta=float(d.min()), max_heldout_delta=float(d.max()),
                        total_divergences=int(f.divergences.sum()),
                        worst_rhat=float(f.max_rhat.max()) if f.max_rhat.notna().all() else np.nan,
                        minimum_ess_bulk=float(f.min_ess_bulk.min()) if f.min_ess_bulk.notna().all() else np.nan,
                        minimum_ess_tail=float(f.min_ess_tail.min()) if f.min_ess_tail.notna().all() else np.nan,
                        loo_method="exact_patient_refit"))
    result = pd.DataFrame(results).sort_values(["delta_elpd_ou_minus_brownian","pathway"],ascending=[False,True])
    result["ou_rank"] = result.delta_elpd_ou_minus_brownian.rank(ascending=False,method="average")
    return result.reset_index(drop=True), points.sort_values(["pathway","heldout_patient_id"]).reset_index(drop=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(os.environ.get("AML_PROJECT_ROOT",Path.home()/"Desktop/Molecular_Pathways_OU_Levy_Model")))
    parser.add_argument("--engine",type=Path,default=Path(__file__).resolve().parent/ENGINE_NAME)
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--smoke-pathway",help="Optional one-pathway, 10-fit run, stored separately. Same settings.")
    parser.add_argument("--resume",action="store_true",help="Resume a matching interrupted run; hash-checked checkpoint.")
    args=parser.parse_args()
    engine, table, cfg, input_path, base_config_path = validate_inputs(args.project_root,args.engine)
    full_pathways=sorted(table.pathway.astype(str).unique())
    patients=sorted(table.patient_id.astype(str).unique())
    selected=full_pathways
    stem=OUT_NAME
    if args.smoke_pathway:
        selected=[p for p in full_pathways if canonical_pathway(p)==canonical_pathway(args.smoke_pathway)]
        if len(selected)!=1: raise ValueError("Smoke pathway must match exactly one input pathway.")
        stem += "_smoke_" + canonical_pathway(selected[0])
    n_expected=len(selected)*N_PATIENTS*len(MODELS)
    out=args.project_root/DATASET/"outputs"/stem
    print(f"VALIDATED: {N_PATHWAYS} pathways × {N_PATIENTS} patients; planned {n_expected} refits.",flush=True)
    if args.validate_only:return
    import pymc as pm
    import arviz as az
    import pytensor
    import pytensor.tensor as pt
    software=dict(python=sys.version.split()[0],pymc=pm.__version__,arviz=az.__version__,
                  pytensor=pytensor.__version__,numpy=np.__version__,pandas=pd.__version__)
    if software!=cfg["software"]:
        raise ValueError(f"Software differs from corrected Step 26 run: {software} vs {cfg['software']}. Activate the original environment.")
    # Reuse the actual Step 26 likelihood and priors, not a duplicate training implementation.
    engine.pm, engine.az, engine.pt = pm, az, pt
    fixed=dict(dataset=DATASET,analysis=ANALYSIS,loo_method="exact_patient_refit",
               input_file=str(input_path.resolve()),input_sha256=sha256(input_path),
               step26_engine_sha256=sha256(args.engine),step26_run_config_sha256=sha256(base_config_path),
               script_sha256=sha256(__file__), model_config={k:cfg[k] for k in MODEL_CONFIG_KEYS},
               expected_fits=n_expected, pathways=selected, patients=patients,
               heldout_conditioning="baseline, elapsed months, fixed measurement variance; full-cohort diagnosis reference fixed",
               seed_rule="Step26 base seed + 1000000 + 100*original_pathway_index + 2*heldout_index + model_index",
               diagnostic_thresholds=dict(max_rhat=MAX_RHAT,min_ess_bulk=MIN_ESS_BULK,min_ess_tail=MIN_ESS_TAIL,max_divergences=0),
               smoke_test=bool(args.smoke_pathway))
    config_path=out/(PREFIX+"run_config.json"); folds_path=out/(PREFIX+"fold_fits.csv")
    result_path=out/(PREFIX+"pathway_results.csv"); points_path=out/(PREFIX+"pointwise.csv")
    if out.exists() and any(out.iterdir()):
        if not args.resume: raise FileExistsError(f"Output exists: {out}. Use --resume for the same run; do not overwrite.")
        old=read_json(config_path)
        if old.get("fixed")!=fixed: raise ValueError("Checkpoint input/code/settings changed; archive separately.")
        folds=pd.read_csv(folds_path,dtype={"pathway":str,"heldout_patient_id":str}) if folds_path.exists() else pd.DataFrame(columns=FOLD_COLUMNS)
        if len(folds):validate_fold_rows(folds,selected,patients,engine.N_CHAINS*engine.N_DRAWS,False)
    else:
        out.mkdir(parents=True,exist_ok=True)
        folds=pd.DataFrame(columns=FOLD_COLUMNS)
    run={"fixed":fixed,"complete":False,"n_successful_fits":len(folds)}
    atomic_json(config_path,run)
    done=set(folds[["pathway","heldout_patient_id","model"]].itertuples(index=False,name=None))
    rows=folds.to_dict("records")
    for pathway in selected:
        data=table.loc[table.pathway.eq(pathway)].sort_values("patient_id").reset_index(drop=True)
        for i, held in data.iterrows():
            train=data.loc[data.patient_id.ne(held.patient_id)].copy()
            for j, model in enumerate(MODELS):
                key=(pathway,str(held.patient_id),model)
                if key in done:continue
                seed=int(engine.RANDOM_SEED+1_000_000+100*(full_pathways.index(pathway)+1)+2*(i+1)+j)
                print(f"[{len(rows)+1}/{n_expected}] {pathway} | hold out {held.patient_id} | {model}",flush=True)
                try:
                    row=fit_fold(engine,train,held,model,seed,az)
                    rows.append(row); done.add(key)
                    atomic_csv(folds_path,pd.DataFrame(rows,columns=FOLD_COLUMNS))
                    run["n_successful_fits"]=len(rows);atomic_json(config_path,run)
                    print(f"  held-out log density={row['predictive_log_density']:.6f}; sampling pass={row['sampling_pass']}",flush=True)
                except Exception as ex:
                    # Do not silently reuse an approximate result; run remains incomplete.
                    with (out/"failures.jsonl").open("a",encoding="utf-8") as f:
                        f.write(json.dumps(dict(pathway=pathway,patient=str(held.patient_id),model=model,error=str(ex),traceback=traceback.format_exc()))+"\n")
                    print(f"FAILED: {ex}",file=sys.stderr,flush=True)
                    # Once a fit fails, stop safely; resume skips all successfully checkpointed fits.
                    raise
    folds=pd.DataFrame(rows,columns=FOLD_COLUMNS)
    validate_fold_rows(folds,selected,patients,engine.N_CHAINS*engine.N_DRAWS)
    results,points=summarize_folds(folds,engine)
    atomic_csv(result_path,results);atomic_csv(points_path,points)
    run.update(complete=True,n_successful_fits=len(folds),n_pathways=len(results),
               n_pathways_all_folds_sampling_pass=int(results.exact_all_folds_sampling_pass.sum()),
               fold_sha256=sha256(folds_path),result_sha256=sha256(result_path),pointwise_sha256=sha256(points_path))
    atomic_json(config_path,run)
    print(f"COMPLETE: {len(folds)} fits; {len(results)} pathways; {run['n_pathways_all_folds_sampling_pass']} all-fold diagnostic passes.")
    print(results.head(15).to_string(index=False))
    print(f"Outputs: {out}")


if __name__=="__main__":main()
