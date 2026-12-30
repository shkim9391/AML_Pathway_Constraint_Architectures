"""Updated Step 27 (non-destructive): pediatric PSIS-LOO vs adult exact LOO.

The estimand (held-out conditional transition prediction) and model priors
are shared, while predictive computation differs. Adult has no Pareto-k in
exact LOO. Its diagnostic gate is all 10 refit sampling passes; pediatric
retains the original sampling + strict PSIS gate. Preserve Step 27 baseline.
"""
from __future__ import annotations
import argparse
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXACT_SCRIPT = Path(__file__).resolve().parent / "26b_fit_GSE116256_exact_patient_LOO.py"
OUT_NAME = "27b_pediatric_PSIS_adult_exact_LOO_comparison"
CLASSES = ("OU_supported", "Brownian_supported", "uncertain")
SUMMARY_FILE = "pediatric_adult_exact_LOO_summary_metrics.csv"
COMPARISON_FILE = "pediatric_adult_exact_LOO_pathway_comparison.csv"
CANDIDATE_FILE = "pediatric_adult_exact_LOO_shared_candidates.csv"


def load_exact_script():
    spec=importlib.util.spec_from_file_location("step26b_exact", EXACT_SCRIPT)
    if spec is None or spec.loader is None: raise ImportError(str(EXACT_SCRIPT))
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod


def normalize_pathway(series, exact):
    return series.map(exact.canonical_pathway)


def read_results(raw, exact, engine, label):
    required={"pathway","delta_elpd_ou_minus_brownian","delta_elpd_se","evidence_class","n_patients",
              "ou_elpd_loo","brownian_elpd_loo"}
    if not required.issubset(raw):raise ValueError(f"{label}: missing {sorted(required-set(raw))}")
    out=pd.DataFrame({"pathway":normalize_pathway(raw.pathway,exact),
                      "delta_elpd":raw.delta_elpd_ou_minus_brownian,
                      "delta_elpd_se":raw.delta_elpd_se,
                      "nominal_evidence_class":raw.evidence_class,
                      "n_patients":raw.n_patients,
                      "ou_elpd":raw.ou_elpd_loo,"brownian_elpd":raw.brownian_elpd_loo})
    if len(out)!=59 or out.pathway.nunique()!=59:raise ValueError(f"{label}: need 59 distinct pathways.")
    if not np.isfinite(out[["delta_elpd","delta_elpd_se","n_patients","ou_elpd","brownian_elpd"]]).all().all() or (out.delta_elpd_se<0).any():
        raise ValueError(f"{label}: invalid estimates.")
    if not np.allclose(out.delta_elpd,out.ou_elpd-out.brownian_elpd,rtol=1e-8,atol=1e-8):
        raise ValueError(f"{label}: ELPD difference identity failed.")
    classification=[engine.classify_model(d,s) for d,s in zip(out.delta_elpd,out.delta_elpd_se)]
    if list(out.nominal_evidence_class)!=classification:raise ValueError(f"{label}: stored classes differ from one-SE rule.")
    # Adult cohort was fixed at five; pediatric patient count is derived from the
    # original validated Step 26 config in main rather than hard-coded here.
    if label!="pediatric" and not out.n_patients.eq(5).all():raise ValueError("Expected five adult patients.")
    if out.n_patients.nunique()!=1:raise ValueError(f"{label}: unequal patient sets across pathways.")
    out["ou_rank"]=out.delta_elpd.rank(ascending=False,method="average")
    out["delta_elpd_per_patient"]=out.delta_elpd/out.n_patients
    return out


def psis_diagnostics(raw, exact, prefix):
    x=raw.copy();x["pathway"]=normalize_pathway(x.pathway,exact)
    if len(x)!=118 or x.duplicated(["pathway","model"]).any() or x.pathway.nunique()!=59:
        raise ValueError(f"{prefix}: expected 118 unique PSIS model diagnostics.")
    if not x.groupby("pathway").model.agg(lambda z: set(z)=={"OU","Brownian"}).all():
        raise ValueError(f"{prefix}: incomplete model diagnostic pairs.")
    x["sampling_pass"]=(x.divergences.eq(0)&x.max_rhat.le(exact.MAX_RHAT)&
                         x.min_ess_bulk.ge(exact.MIN_ESS_BULK)&x.min_ess_tail.ge(exact.MIN_ESS_TAIL)&
                         np.isfinite(x[["max_rhat","min_ess_bulk","min_ess_tail"]]).all(axis=1))
    x["strict_pass"]=x.sampling_pass&np.isfinite(x.max_pareto_k)&x.max_pareto_k.le(.7)&~exact.bool_series(x.loo_warning)
    x["caution_or_better"]=x.sampling_pass&np.isfinite(x.max_pareto_k)&x.max_pareto_k.le(1.)
    g=x.groupby("pathway",sort=True).agg(sampling_pass=("sampling_pass","all"),
                psis_strict_pass=("strict_pass","all"),psis_caution_or_better=("caution_or_better","all"),
                worst_pareto_k=("max_pareto_k","max"),total_divergences=("divergences","sum"),
                worst_rhat=("max_rhat","max"),minimum_ess_bulk=("min_ess_bulk","min"),
                minimum_ess_tail=("min_ess_tail","min")).reset_index()
    g["diagnostic_status"]=np.select([g.psis_strict_pass,g.psis_caution_or_better],["strict_pass","caution"],default="unreliable")
    return g


def prefix_table(table,prefix):
    return table.rename(columns={c:prefix+"_"+c for c in table if c!="pathway"})


def shared_signal(p,a):
    if p==a=="OU_supported": return "shared_OU_supported"
    if p==a=="Brownian_supported": return "shared_Brownian_supported"
    if p==a=="uncertain": return "shared_uncertain"
    if p=="OU_supported" and a=="Brownian_supported":return "opposite_OU_vs_Brownian"
    if p=="Brownian_supported" and a=="OU_supported":return "opposite_Brownian_vs_OU"
    short={"OU_supported":"OU","Brownian_supported":"Brownian","uncertain":"uncertain"}
    return f"pediatric_{short[p]}_adult_{short[a]}"


def checked_merge(left,right):
    t=left.merge(right,on="pathway",how="outer",validate="one_to_one",indicator=True)
    if len(t)!=59 or not t["_merge"].eq("both").all():raise ValueError("Unmatched pathway panels.")
    return t.drop(columns="_merge")


def compare(ped, adult, oldadult, peddiag, olddiag, exact_results, exact):
    t=checked_merge(prefix_table(ped,"pediatric"),prefix_table(adult,"adult"))
    t=checked_merge(t,prefix_table(oldadult,"adult_psis"))
    t=checked_merge(t,prefix_table(peddiag,"pediatric"))
    t=checked_merge(t,prefix_table(olddiag,"adult_psis"))
    cols=["pathway","exact_all_folds_sampling_pass","n_fits_sampling_pass","n_model_fits","n_heldout_ou_positive",
          "min_heldout_delta","max_heldout_delta","total_divergences","worst_rhat","minimum_ess_bulk","minimum_ess_tail"]
    ed=exact_results[cols].copy();ed.pathway=normalize_pathway(ed.pathway,exact)
    ed.exact_all_folds_sampling_pass=exact.bool_series(ed.exact_all_folds_sampling_pass)
    t=checked_merge(t,prefix_table(ed,"adult"))
    t["adult_diagnostic_status"]=np.where(t.adult_exact_all_folds_sampling_pass,"exact_all_folds_pass","exact_fold_sampling_failure")
    # No adult Pareto-k or phantom "both PSIS" flag in this table.
    t["pediatric_loo_method"]="PSIS_LOO"
    t["adult_loo_method"]="exact_patient_refit"
    t["both_sampling_pass"]=t.pediatric_sampling_pass&t.adult_exact_all_folds_sampling_pass
    t["both_method_diagnostic_pass"]=t.pediatric_psis_strict_pass&t.adult_exact_all_folds_sampling_pass
    t["shared_signal"]=[shared_signal(p,a) for p,a in zip(t.pediatric_nominal_evidence_class,t.adult_nominal_evidence_class)]
    t["shared_ou_supported"]=t.shared_signal.eq("shared_OU_supported")
    t["positive_both"]=t.pediatric_delta_elpd.gt(0)&t.adult_delta_elpd.gt(0)
    t["shared_ou_diagnostic_pass"]=t.shared_ou_supported&t.both_method_diagnostic_pass
    t["mean_shared_delta_elpd"]=(t.pediatric_delta_elpd+t.adult_delta_elpd)/2
    t["minimum_shared_delta_elpd"]=t[["pediatric_delta_elpd","adult_delta_elpd"]].min(axis=1)
    t["mean_delta_elpd_per_patient"]=(t.pediatric_delta_elpd_per_patient+t.adult_delta_elpd_per_patient)/2
    t["rank_difference_adult_minus_pediatric"]=t.adult_ou_rank-t.pediatric_ou_rank
    t["absolute_rank_difference"]=t.rank_difference_adult_minus_pediatric.abs()
    t["shared_top_ou_rank"]=t.pediatric_ou_rank.le(15)&t.adult_ou_rank.le(15)
    t["same_nominal_class"]=t.pediatric_nominal_evidence_class.eq(t.adult_nominal_evidence_class)
    t["adult_exact_minus_psis_delta_elpd"]=t.adult_delta_elpd-t.adult_psis_delta_elpd
    t["adult_exact_minus_psis_rank"]=t.adult_ou_rank-t.adult_psis_ou_rank
    t["adult_class_changed"]=t.adult_nominal_evidence_class.ne(t.adult_psis_nominal_evidence_class)
    candidates=t.loc[t.shared_ou_supported].sort_values(["mean_shared_delta_elpd","minimum_shared_delta_elpd","pathway"],ascending=[False,False,True]).copy()
    candidates.insert(0,"shared_candidate_rank",range(1,len(candidates)+1))
    return t.sort_values("pathway").reset_index(drop=True),candidates.reset_index(drop=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(os.environ.get("AML_PROJECT_ROOT",Path.home()/"Desktop/Molecular_Pathways_OU_Levy_Model")))
    parser.add_argument("--engine",type=Path,default=Path(__file__).resolve().parent/"26_fit_GSE116256_reduced_OU_vs_Brownian.py")
    args=parser.parse_args()
    exact=load_exact_script()
    engine,input_table,adult_cfg,input_file,adult_cfg_file=exact.validate_inputs(args.project_root,args.engine)
    root=args.project_root; adult_base=root/"GSE116256"/"outputs";ped_base=root/"GSE235063"/"outputs"
    adult_dir=adult_base/"26_reduced_OU_vs_Brownian";ped_dir=ped_base/"26_reduced_OU_vs_Brownian"
    ed=adult_base/exact.OUT_NAME;prefix=exact.PREFIX
    cfg=exact.read_json(ed/(prefix+"run_config.json"));fixed=cfg["fixed"]
    if (cfg.get("complete") is not True or cfg.get("n_successful_fits")!=590 or fixed.get("smoke_test") or
        fixed.get("analysis")!=exact.ANALYSIS or fixed.get("expected_fits")!=590 or
        fixed.get("input_sha256")!=exact.sha256(input_file) or fixed.get("step26_run_config_sha256")!=exact.sha256(adult_cfg_file) or
        fixed.get("step26_engine_sha256")!=exact.sha256(args.engine) or fixed.get("script_sha256")!=exact.sha256(EXACT_SCRIPT) or
        fixed.get("model_config")!={k:adult_cfg[k] for k in exact.MODEL_CONFIG_KEYS}):
        raise ValueError("Exact LOO must be a complete matched 590-fit production run.")
    for file,key in [(prefix+"fold_fits.csv","fold_sha256"),(prefix+"pathway_results.csv","result_sha256"),(prefix+"pointwise.csv","pointwise_sha256")]:
        if exact.sha256(ed/file)!=cfg[key]:raise ValueError(f"Exact output changed: {file}")
    folds=pd.read_csv(ed/(prefix+"fold_fits.csv"),dtype={"pathway":str,"heldout_patient_id":str})
    exact.validate_fold_rows(folds,sorted(input_table.pathway.astype(str).unique()),sorted(input_table.patient_id.astype(str).unique()),engine.N_CHAINS*engine.N_DRAWS)
    erw,points=exact.summarize_folds(folds,engine)
    check=pd.read_csv(ed/(prefix+"pathway_results.csv")).sort_values("pathway").reset_index(drop=True)
    recomputed=erw.sort_values("pathway").reset_index(drop=True)
    if not check.pathway.equals(recomputed.pathway) or not np.allclose(check.delta_elpd_ou_minus_brownian,recomputed.delta_elpd_ou_minus_brownian) or not np.allclose(check.delta_elpd_se,recomputed.delta_elpd_se):
        raise ValueError("Exact pathway estimates do not reproduce paired folds.")
    pcfg=exact.read_json(ped_dir/"GSE235063_reduced_OU_vs_Brownian_run_config.json")
    ped_input=ped_base/"19_GSE235063_pathway_transitions"/"pediatric_AML_malignant_ge10_pathway_transitions.csv"
    if (pcfg.get("dataset")!="GSE235063" or pcfg.get("analysis")!="common_reduced_model_ge10_v2" or
        pcfg.get("complete") is not True or pcfg.get("n_successful_pathways")!=59 or
        pcfg.get("script_sha256")!=exact.sha256(args.engine) or pcfg.get("input_sha256")!=exact.sha256(ped_input)):
        raise ValueError("Missing/incompatible corrected pediatric Step 26 run.")
    for key in exact.MODEL_CONFIG_KEYS:
        if pcfg[key]!=adult_cfg[key]:raise ValueError(f"Pediatric/adult model setting differs: {key}")
    p_raw=pd.read_csv(ped_dir/"GSE235063_reduced_OU_vs_Brownian_results_malignant_ge10.csv")
    a_raw=pd.read_csv(adult_dir/"GSE116256_reduced_OU_vs_Brownian_results_malignant_ge10.csv")
    ped=read_results(p_raw,exact,engine,"pediatric");adult=read_results(erw,exact,engine,"adult exact")
    oldadult=read_results(a_raw,exact,engine,"adult PSIS")
    if not ped.n_patients.eq(pcfg["n_patients"]).all():raise ValueError("Pediatric result size does not match run manifest.")
    peddiag=psis_diagnostics(pd.read_csv(ped_dir/"GSE235063_reduced_OU_vs_Brownian_diagnostics_malignant_ge10.csv"),exact,"pediatric")
    olddiag=psis_diagnostics(pd.read_csv(adult_dir/"GSE116256_reduced_OU_vs_Brownian_diagnostics_malignant_ge10.csv"),exact,"adult PSIS")
    t,candidates=compare(ped,adult,oldadult,peddiag,olddiag,erw,exact)
    rho=spearmanr(t.pediatric_ou_rank,t.adult_ou_rank)
    old_rho=spearmanr(t.pediatric_ou_rank,t.adult_psis_ou_rank)
    check_rho=spearmanr(t.adult_psis_ou_rank,t.adult_ou_rank)
    values=dict(n_shared_pathways=len(t),n_positive_both=int(t.positive_both.sum()),
                n_shared_OU_supported=int(t.shared_ou_supported.sum()),
                n_shared_OU_supported_method_diagnostic_pass=int(t.shared_ou_diagnostic_pass.sum()),
                n_both_method_diagnostic_pass=int(t.both_method_diagnostic_pass.sum()),
                n_pediatric_strict_PSIS_pass=int(t.pediatric_psis_strict_pass.sum()),
                n_adult_all_exact_folds_pass=int(t.adult_exact_all_folds_sampling_pass.sum()),
                n_shared_top_quartile_OU_rank=int(t.shared_top_ou_rank.sum()),
                n_same_nominal_class=int(t.same_nominal_class.sum()),
                spearman_rank_pediatric_PSIS_adult_exact=float(rho.statistic),
                spearman_rank_pvalue=float(rho.pvalue),
                spearman_rank_pediatric_PSIS_adult_PSIS=float(old_rho.statistic),
                spearman_rank_adult_exact_vs_PSIS=float(check_rho.statistic),
                n_adult_classes_changed=int(t.adult_class_changed.sum()),
                n_adult_model_fits=590,
                pediatric_n_patients=int(pcfg["n_patients"]),adult_n_patients=5)
    metrics=pd.DataFrame({"metric":list(values),"value":list(values.values())})
    out=root/"cross_cohort"/OUT_NAME;out.mkdir(parents=True,exist_ok=True)
    exact.atomic_csv(out/COMPARISON_FILE,t)
    exact.atomic_csv(out/CANDIDATE_FILE,candidates)
    exact.atomic_csv(out/SUMMARY_FILE,metrics)
    exact.atomic_csv(out/"adult_exact_vs_PSIS_sensitivity.csv",t[["pathway","adult_psis_delta_elpd","adult_delta_elpd","adult_exact_minus_psis_delta_elpd","adult_psis_ou_rank","adult_ou_rank","adult_psis_nominal_evidence_class","adult_nominal_evidence_class","adult_class_changed","adult_psis_worst_pareto_k","adult_exact_all_folds_sampling_pass"]])
    class_rows=[]
    for cohort in ("pediatric","adult","adult_psis"):
        for cls in CLASSES:class_rows.append(dict(cohort=cohort,evidence_class=cls,n_pathways=int(t[cohort+"_nominal_evidence_class"].eq(cls).sum())))
    exact.atomic_csv(out/"exact_LOO_class_frequencies.csv",pd.DataFrame(class_rows))
    manifest=dict(analysis="pediatric_PSIS_adult_exact_LOO_sensitivity",complete=True,
                  adult_exact_run_config_sha256=exact.sha256(ed/(prefix+"run_config.json")),
                  adult_psis_run_config_sha256=exact.sha256(adult_cfg_file),
                  pediatric_run_config_sha256=exact.sha256(ped_dir/"GSE235063_reduced_OU_vs_Brownian_run_config.json"),
                  comparison_sha256=exact.sha256(out/COMPARISON_FILE),
                  candidate_sha256=exact.sha256(out/CANDIDATE_FILE),
                  diagnostic_gate="pediatric strict PSIS + adult all 10 exact-refit sampling diagnostics",
                  ranking="Descriptive arithmetic mean of summed cohort ELPD differences; different n, per-patient values also reported.",
                  interpretation_boundary="Fixed diagnosis scaling; conditional held-out transition prediction. Different sample sizes and clinical endpoints. Not direct relapse replication.")
    exact.atomic_json(out/"exact_LOO_comparison_config.json",manifest)
    print(metrics.to_string(index=False))
    print("\nNominal shared candidates (method-specific diagnostics):")
    print(candidates[["shared_candidate_rank","pathway","pediatric_delta_elpd","adult_delta_elpd","mean_shared_delta_elpd","pediatric_diagnostic_status","adult_diagnostic_status","both_method_diagnostic_pass"]].to_string(index=False))
    print(f"Output: {out}")


if __name__=="__main__":main()
