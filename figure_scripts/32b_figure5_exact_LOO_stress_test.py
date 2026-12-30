"""Replacement Figure 5: exact adult refit stress test and cross-cohort comparison."""
from exact_loo_plot_common import *
from scipy.stats import spearmanr


def main():
    t,s,out=data()
    f,axes=plt.subplots(2,3,figsize=(17,11),layout="constrained")
    a,b,c,d,e,g=axes.flat
    # ============================================================
    # Panel A
    # Harmonized analytical design
    # ============================================================
    
    label(a, "A", "Harmonized models and predictive validation")
    a.axis("off")
    
    nped = int(t.pediatric_n_patients.iloc[0])
    
    # Pediatric AML
    a.text(
        .04, .89,
        f"Pediatric AML · {nped} patients",
        color=PED,
        fontweight="bold",
        transform=a.transAxes,
    )
    
    a.text(
        .04, .79,
        "PSIS-LOO cross-validation\n"
        "Diagnosis → relapse",
        transform=a.transAxes,
        va="top",
        linespacing=1.5,
    )
    
    # Adult AML
    a.text(
        .04, .60,
        "Adult AML · 5 patients",
        color=ADULT,
        fontweight="bold",
        transform=a.transAxes,
    )
    
    a.text(
        .04, .50,
        "Exact leave-one-patient-out cross-validation\n"
        "Diagnosis → treatment follow-up\n"
        "4 training + 1 held-out patient per fold",
        transform=a.transAxes,
        va="top",
        linespacing=1.5,
    )
    
    a.text(
        .04, .29,
        "59 pathways × 5 folds × 2 models = 590 refits",
        color=ADULT,
        fontweight="bold",
        transform=a.transAxes,
    )
    
    # Common analytical framework
    a.text(
        .04, .16,
        "Common modeling framework",
        fontweight="bold",
        transform=a.transAxes,
    )
    
    a.text(
        .04, .10,
        "Shared standardization procedure, priors,\n"
        "and stochastic transition likelihoods",
        transform=a.transAxes,
        va="top",
        fontsize=9,
        color=".35",
        linespacing=1.4,
    )

    label(b,"B","Nominal predictive model classes")
    cl=["OU_supported","Brownian_supported","uncertain"]
    xx=np.arange(3);w=.27
    for i,(cohort,name,color) in enumerate([("pediatric","Pediatric PSIS",PED),("adult_psis","Adult PSIS (baseline)","#A7A7A7"),("adult","Adult exact",ADULT)]):
        counts=[int(t[cohort+"_nominal_evidence_class"].eq(k).sum()) for k in cl]
        bars=b.bar(xx+(i-1)*w,counts,w,label=name,color=color)
        b.bar_label(bars,fontsize=8,padding=2)
    b.set_xticks(xx,["OU","Brownian","Uncertain"]);b.set_ylabel("Pathways (n=59)");b.legend(frameon=False,fontsize=8)
    b.set_ylim(0,max(59,b.get_ylim()[1]))

    label(c,"C","Adult PSIS versus exact ΔELPD")
    for changed,col in [(False,".60"),(True,ADULT)]:
        q=t.loc[t.adult_class_changed.eq(changed)]
        c.scatter(q.adult_psis_delta_elpd,q.adult_delta_elpd,s=24,c=col,alpha=.8,label="Class changed" if changed else "Class unchanged")
    lo=float(t[["adult_psis_delta_elpd","adult_delta_elpd"]].min().min())
    hi=float(t[["adult_psis_delta_elpd","adult_delta_elpd"]].max().max())
    c.plot([lo,hi],[lo,hi],ls="--",c=".3",lw=1);c.axhline(0,c=".75",lw=.7);c.axvline(0,c=".75",lw=.7)
    c.set_xlabel("Adult PSIS ΔELPD");c.set_ylabel("Adult exact ΔELPD");c.legend(frameon=False,fontsize=8)
    rr=spearmanr(t.adult_psis_ou_rank,t.adult_ou_rank).statistic
    c.text(.04,.96,f"Rank ρ = {rr:.2f}",va="top",transform=c.transAxes)

    label(d,"D","Cross-cohort pathway ranks")
    d.scatter(t.pediatric_ou_rank,t.adult_ou_rank,c=".7",s=20,label="Other pathways")
    d.scatter(s.pediatric_ou_rank,s.adult_ou_rank,c=ADULT,s=35,label="Shared nominal OU")
    good=s.loc[s.both_method_diagnostic_pass]
    d.scatter(good.pediatric_ou_rank,good.adult_ou_rank,c=PASS,s=45,label="Method-diagnostic pass")
    nf=t.loc[t.pathway.eq("NFKB_SIGNALING")]
    if len(nf):
        r=nf.iloc[0];d.scatter([r.pediatric_ou_rank],[r.adult_ou_rank],s=80,marker="D",facecolors="none",edgecolors=NF)
        d.annotate("NF-κB",(r.pediatric_ou_rank,r.adult_ou_rank),xytext=(5,5),textcoords="offset points",fontsize=8,color=NF)
    d.plot([1,59],[1,59],c=".6",ls="--",lw=.8);d.set_xlim(0,60);d.set_ylim(0,60)
    d.set_xlabel("Pediatric PSIS OU rank");d.set_ylabel("Adult exact OU rank")
    rr=spearmanr(t.pediatric_ou_rank,t.adult_ou_rank)
    d.text(.05,.99,f"ρ = {rr.statistic:.2f}; P = {rr.pvalue:.3g}",transform=d.transAxes,va="top")
    d.legend(
    loc="lower right",
    bbox_to_anchor=(0.98, 0.47),
    fontsize=8,
    frameon=False,
    )

    # ============================================================
    # Panel E
    # Largest adult rank shifts after exact refitting
    # ============================================================
    
    label(e, "E", "Largest adult rank shifts after exact refitting")
    
    pathway_labels = {
        "RAS_MAPK": "RAS–MAPK",
        "MYC_TARGETS": "MYC Targets",
        "EMT": "EMT",
        "AP1_SIGNALING": "AP-1 Signaling",
        "PI3K_AKT_MTOR": "PI3K–AKT–mTOR",
    }
    
    q = (
        t.assign(
            abs_shift=t.adult_exact_minus_psis_rank.abs()
        )
        .sort_values(
            ["abs_shift", "pathway"],
            ascending=[False, True],
        )
        .head(10)
        .sort_values("adult_exact_minus_psis_rank")
    )
    
    y = np.arange(len(q))
    
    e.barh(
        y,
        q.adult_exact_minus_psis_rank,
        color=np.where(
            q.adult_exact_minus_psis_rank < 0,
            PED,
            ADULT,
        ),
    )
    
    e.set_yticks(
        y,
        [
            pathway_labels.get(x, nice(x))
            for x in q.pathway
        ],
        fontsize=8,
    )
    
    e.axvline(0, c=".4", lw=.8)
    
    e.set_xlabel("Exact rank − adult PSIS rank")

    label(g,"F","Method-specific diagnostic gates")
    n_pe=int(t.pediatric_psis_strict_pass.sum());n_ad=int(t.adult_exact_all_folds_sampling_pass.sum());n_old=int(t.adult_psis_psis_strict_pass.sum())
    vals=[n_pe,n_old,n_ad,int(t.shared_ou_supported.sum()),int(t.shared_ou_diagnostic_pass.sum())]
    names=["Ped. strict PSIS","Adult strict PSIS","Adult all-fold sampling","Shared nominal OU","Shared + method pass"]
    yy=np.arange(len(vals)); bars=g.barh(yy,vals,color=[PED,".65",ADULT,".65",PASS])
    g.set_yticks(yy,names,fontsize=9);g.invert_yaxis();g.set_xlim(0,64);g.bar_label(bars,padding=2)
    g.set_xlabel("Pathways (n=59)")
    f.suptitle("Harmonized molecular pathway dynamics: adult exact patient-LOO stress test",fontweight="bold",fontsize=15)
    save(f,out,"Figure5_Exact_LOO_Stress_Test")


if __name__=="__main__":main()
