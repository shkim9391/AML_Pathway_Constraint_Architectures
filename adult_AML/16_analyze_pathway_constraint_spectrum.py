from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "outputs" / "15_OU_vs_Brownian"
OUT = ROOT / "outputs" / "16_constraint_spectrum_analysis"
OUT.mkdir(parents=True, exist_ok=True)

GE10 = MODEL_ROOT / "malignant_ge10" / "adult_AML_malignant_ge10_pathway_constraint_spectrum.csv"
GE20 = MODEL_ROOT / "malignant_ge20" / "adult_AML_malignant_ge20_pathway_constraint_spectrum.csv"

PATHWAY_CATEGORY = {
    "ANTIGEN_PRESENTATION":"Immune_inflammatory","IMMUNE_CHECKPOINT":"Immune_inflammatory",
    "INFLAMMATORY_RESPONSE":"Immune_inflammatory","INTERFERON_ALPHA":"Immune_inflammatory",
    "INTERFERON_GAMMA":"Immune_inflammatory","NFKB_SIGNALING":"Immune_inflammatory",
    "TNFA_NFKB":"Immune_inflammatory",
    "FATTY_ACID_OXIDATION":"Metabolism","FATTY_ACID_SYNTHESIS":"Metabolism",
    "GLUTAMINE_METABOLISM":"Metabolism","GLYCOLYSIS":"Metabolism",
    "HEME_METABOLISM":"Metabolism","ONE_CARBON_METABOLISM":"Metabolism",
    "OXIDATIVE_PHOSPHORYLATION":"Metabolism",
    "HEAT_SHOCK_RESPONSE":"Stress_damage_response","HYPOXIA":"Stress_damage_response",
    "OXIDATIVE_STRESS":"Stress_damage_response","P53_RESPONSE":"Stress_damage_response",
    "UNFOLDED_PROTEIN_RESPONSE":"Stress_damage_response",
    "CHROMATIN_REMODELING":"Epigenetic_chromatin","DNA_METHYLATION":"Epigenetic_chromatin",
    "HISTONE_ACETYLATION":"Epigenetic_chromatin","PRC2_EZH2":"Epigenetic_chromatin",
    "DNA_REPAIR":"DNA_replication_repair","HOMOLOGOUS_RECOMBINATION":"DNA_replication_repair",
    "MISMATCH_REPAIR":"DNA_replication_repair","REPLICATION_STRESS":"DNA_replication_repair",
    "E2F_TARGETS":"Cell_cycle_proliferation","G1S_TRANSITION":"Cell_cycle_proliferation",
    "G2M_CHECKPOINT":"Cell_cycle_proliferation","MITOTIC_SPINDLE":"Cell_cycle_proliferation",
    "MYC_TARGETS":"Cell_cycle_proliferation",
    "HOXA_MEIS1":"Stemness_lineage","HSC_STEMNESS":"Stemness_lineage",
    "LEUKEMIA_STEM_CELL":"Stemness_lineage","MONOCYTIC_DIFFERENTIATION":"Stemness_lineage",
    "MYELOID_DIFFERENTIATION":"Stemness_lineage","PRIMITIVE_AML":"Stemness_lineage",
    "QUIESCENCE":"Stemness_lineage",
    "AP1_SIGNALING":"Signal_transduction","BCL2_SURVIVAL":"Signal_transduction",
    "FLT3_SIGNALING":"Signal_transduction","JAK_STAT":"Signal_transduction",
    "NOTCH_SIGNALING":"Signal_transduction","PI3K_AKT_MTOR":"Signal_transduction",
    "RAS_MAPK":"Signal_transduction","TGFB_SIGNALING":"Signal_transduction",
    "WNT_BETA_CATENIN":"Signal_transduction",
    "ANGIOGENESIS":"Microenvironment_niche","CELL_ADHESION":"Microenvironment_niche",
    "CXCL12_NICHE":"Microenvironment_niche","ECM_REMODELING":"Microenvironment_niche",
    "EMT":"Microenvironment_niche","ENDOTHELIAL_PROGRAM":"Microenvironment_niche",
    "MIGRATION_CHEMOTAXIS":"Microenvironment_niche","STROMAL_MSC":"Microenvironment_niche",
    "AUTOPHAGY":"Proteostasis_homeostasis",
}
CONSTRAINED = {"weakly_constrained","strongly_constrained"}

def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked)+1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q,0,1)
    return out

def load(path, label):
    if not path.exists():
        raise FileNotFoundError(f"Missing spectrum: {path}")
    df = pd.read_csv(path)
    df["analysis"] = label
    df["pathway_category"] = df["pathway"].map(PATHWAY_CATEGORY).fillna("Unassigned")
    df["is_constrained"] = df["constraint_class"].isin(CONSTRAINED)
    df["diagnostic_flag"] = np.select(
        [(df["ou_divergences"]>0)&(df["pareto_k_ou_max"]>0.7),
         df["ou_divergences"]>0, df["pareto_k_ou_max"]>1.0, df["pareto_k_ou_max"]>0.7],
        ["divergence_and_high_pareto_k","divergence","very_high_pareto_k","high_pareto_k"],
        default="none")
    return df

def enrichment(df):
    rows=[]
    tc=int(df["is_constrained"].sum()); to=int((~df["is_constrained"]).sum())
    for cat,g in df.groupby("pathway_category"):
        a=int(g["is_constrained"].sum()); b=int((~g["is_constrained"]).sum())
        odds,p=fisher_exact([[a,b],[tc-a,to-b]], alternative="greater")
        rows.append([df["analysis"].iloc[0],cat,len(g),a,a/len(g),odds,p])
    out=pd.DataFrame(rows,columns=["analysis","pathway_category","n_pathways","n_constrained",
                                   "fraction_constrained","odds_ratio","fisher_p"])
    out["fdr_bh"]=bh(out["fisher_p"])
    return out.sort_values(["analysis","fdr_bh","odds_ratio"],ascending=[True,True,False])

def half_summary(df):
    rows=[]
    for name,g in [("All_pathways",df),("Constrained",df[df["is_constrained"]]),
                   ("Other",df[~df["is_constrained"]])]:
        x=g["return_half_life_months_median"].dropna()
        rows.append([df["analysis"].iloc[0],name,len(x),x.min(),x.quantile(.25),
                     x.median(),x.quantile(.75),x.max(),x.mean()])
    return pd.DataFrame(rows,columns=["analysis","group","n_pathways","minimum_months",
                                      "q25_months","median_months","q75_months",
                                      "maximum_months","mean_months"])

def corr_summary(df):
    x=df[["theta_median","delta_elpd_OU_minus_BM"]].dropna()
    rho,p=spearmanr(x["theta_median"],x["delta_elpd_OU_minus_BM"])
    return pd.DataFrame([{"analysis":df["analysis"].iloc[0],"n_pathways":len(x),
                          "spearman_rho":rho,"spearman_p":p}])

def main():
    ge10=load(GE10,"malignant_ge10")
    ge20=load(GE20,"malignant_ge20")
    ge10.to_csv(OUT/"malignant_ge10_annotated_constraint_spectrum.csv",index=False)
    ge20.to_csv(OUT/"malignant_ge20_annotated_constraint_spectrum.csv",index=False)
    pd.concat([enrichment(ge10),enrichment(ge20)]).to_csv(OUT/"pathway_category_enrichment.csv",index=False)
    pd.concat([half_summary(ge10),half_summary(ge20)]).to_csv(OUT/"return_half_life_summary.csv",index=False)
    pd.concat([corr_summary(ge10),corr_summary(ge20)]).to_csv(OUT/"theta_delta_elpd_correlation.csv",index=False)

    cols=["pathway","pathway_category","constraint_class","is_constrained","theta_median",
          "return_half_life_months_median","prob_theta_gt_threshold","delta_elpd_OU_minus_BM",
          "delta_elpd_approx_se","pareto_k_ou_max","ou_divergences","diagnostic_flag"]
    comp=ge10[cols].merge(ge20[cols],on=["pathway","pathway_category"],suffixes=("_ge10","_ge20"))
    comp["same_exact_class"]=comp["constraint_class_ge10"].eq(comp["constraint_class_ge20"])
    comp["same_binary_constraint"]=comp["is_constrained_ge10"].eq(comp["is_constrained_ge20"])
    comp["constrained_both"]=comp["is_constrained_ge10"] & comp["is_constrained_ge20"]
    theta_rho,theta_p=spearmanr(comp["theta_median_ge10"],comp["theta_median_ge20"])
    elpd_rho,elpd_p=spearmanr(comp["delta_elpd_OU_minus_BM_ge10"],comp["delta_elpd_OU_minus_BM_ge20"])
    summary=pd.DataFrame([{"n_shared_pathways":len(comp),
        "exact_class_agreement":comp["same_exact_class"].mean(),
        "binary_constraint_agreement":comp["same_binary_constraint"].mean(),
        "theta_spearman_rho":theta_rho,"theta_spearman_p":theta_p,
        "delta_elpd_spearman_rho":elpd_rho,"delta_elpd_spearman_p":elpd_p}])
    comp.to_csv(OUT/"malignant_ge10_vs_ge20_pathway_concordance.csv",index=False)
    summary.to_csv(OUT/"malignant_ge10_vs_ge20_concordance_summary.csv",index=False)

    for s in ["ge10","ge20"]:
        comp[f"theta_pct_{s}"]=comp[f"theta_median_{s}"].rank(pct=True)
        comp[f"elpd_pct_{s}"]=comp[f"delta_elpd_OU_minus_BM_{s}"].rank(pct=True)
        comp[f"prob_pct_{s}"]=comp[f"prob_theta_gt_threshold_{s}"].rank(pct=True)
    comp["robust_constraint_score"]=comp[["theta_pct_ge10","theta_pct_ge20","elpd_pct_ge10","elpd_pct_ge20","prob_pct_ge10","prob_pct_ge20"]].mean(axis=1)
    comp.sort_values("robust_constraint_score",ascending=False).to_csv(OUT/"robust_pathway_constraint_ranking.csv",index=False)

    for df,label in [(ge10,"malignant_ge10"),(ge20,"malignant_ge20")]:
        fig,ax=plt.subplots(figsize=(8,5))
        ax.hist(df["return_half_life_months_median"].dropna(),bins=12,edgecolor="black")
        ax.set_xlabel("Estimated return half-life (months)"); ax.set_ylabel("Number of pathways")
        ax.set_title(f"{label}: return half-life distribution")
        fig.tight_layout(); fig.savefig(OUT/f"{label}_return_half_life_distribution.png",dpi=300); plt.close(fig)

        fig,ax=plt.subplots(figsize=(8,6))
        ax.scatter(df["theta_median"],df["delta_elpd_OU_minus_BM"],s=45,alpha=.8)
        ax.axhline(0,linewidth=1); ax.set_xlabel("Posterior median theta")
        ax.set_ylabel("Delta ELPD (OU minus Brownian)"); ax.set_title(f"{label}: theta versus Delta ELPD")
        fig.tight_layout(); fig.savefig(OUT/f"{label}_theta_vs_delta_elpd.png",dpi=300); plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,7))
    ax.scatter(comp["theta_median_ge10"],comp["theta_median_ge20"],s=45,alpha=.8)
    lo=min(comp["theta_median_ge10"].min(),comp["theta_median_ge20"].min())
    hi=max(comp["theta_median_ge10"].max(),comp["theta_median_ge20"].max())
    ax.plot([lo,hi],[lo,hi],linestyle="--",linewidth=1)
    ax.set_xlabel("Theta median: malignant >=10 cells"); ax.set_ylabel("Theta median: malignant >=20 cells")
    ax.set_title("Pathway restoring-strength concordance")
    fig.tight_layout(); fig.savefig(OUT/"malignant_ge10_vs_ge20_theta_concordance.png",dpi=300); plt.close(fig)

    print("="*72)
    print("PATHWAY CONSTRAINT SPECTRUM ANALYSIS COMPLETE")
    print("="*72)
    print(summary.to_string(index=False))
    print(f"Outputs: {OUT}")

if __name__ == "__main__":
    main()
