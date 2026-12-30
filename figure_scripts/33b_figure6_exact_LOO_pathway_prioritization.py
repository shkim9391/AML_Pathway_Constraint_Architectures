"""Replacement Figure 6: systematic shared-candidate screen after adult exact LOO."""
from exact_loo_plot_common import *

# ============================================================
# Standardized biological pathway nomenclature
# ============================================================

PATHWAY_LABELS = {
    "NFKB_SIGNALING": "NF-κB Signaling",
    "TNFA_NFKB": "TNF-α/NF-κB",
    "PRC2_EZH2": "PRC2–EZH2",
    "CXCL12_NICHE": "CXCL12 Niche",
    "RAS_MAPK": "RAS–MAPK",
    "MYC_TARGETS": "MYC Targets",
    "EMT": "EMT",
    "AP1_SIGNALING": "AP-1 Signaling",
    "PI3K_AKT_MTOR": "PI3K–AKT–mTOR",
    "WNT_BETA_CATENIN": "WNT/β-Catenin",
    "ONE_CARBON_METABOLISM": "One-Carbon Metabolism",
    "ECM_REMODELING": "ECM Remodeling",
    "DNA_METHYLATION": "DNA Methylation",
    "TGFB_SIGNALING": "TGF-β Signaling",
}


def pathway_label(x):
    return PATHWAY_LABELS.get(x, nice(x))

def main():
    t,s,out=data()
    f,axes=plt.subplots(2,2,figsize=(14,max(11,7+0.32*len(s))),layout="constrained",gridspec_kw={"width_ratios":[1,1.35]})
    a,b,c,d=axes.flat
    label(a,"A","Pathway-wide screening without preselection")
    names=["Evaluated pathways","Positive ΔELPD in both","Nominal shared OU support","Shared + method diagnostics"]
    counts=[len(t),int(t.positive_both.sum()),len(s),int(s.both_method_diagnostic_pass.sum())]
    pos=np.arange(4);bars=a.barh(pos,counts,color=[".55",PED,ADULT,PASS])
    a.set_yticks(pos,names);a.invert_yaxis();a.set_xlim(0,65);a.bar_label(bars,padding=3);a.set_xlabel("Pathways")
    a.text(.0,-.23,"Common one-SE class rule. Diagnostic gate: pediatric strict PSIS\n+ adult convergence of all 10 held-out model fits.",transform=a.transAxes,fontsize=9)

    # ============================================================
    # Panel B
    # Shared candidate prioritization
    # ============================================================

    label(b, "B", "Shared candidate prioritization")

    q = s.sort_values(
        "shared_candidate_rank",
        ascending=False,
    )

    if q.empty:

        b.axis("off")

        b.text(
            .5, .5,
            "No pathways met shared nominal OU criteria.",
            ha="center",
            va="center",
            transform=b.transAxes,
        )

    else:

        y = np.arange(len(q))

        cor = np.where(
            q.both_method_diagnostic_pass,
            PASS,
            ADULT,
        )

        b.hlines(
            y,
            0,
            q.mean_shared_delta_elpd,
            color=".8",
            lw=1,
        )

        b.scatter(
            q.mean_shared_delta_elpd,
            y,
            c=cor,
            s=55,
            zorder=3,
        )

        # Highlight NF-κB
        nf = q.pathway.eq("NFKB_SIGNALING")

        if nf.any():

            b.scatter(
                q.loc[nf, "mean_shared_delta_elpd"],
                y[nf.to_numpy()],
                marker="D",
                s=105,
                facecolors="none",
                edgecolors=NF,
                linewidths=1.3,
                zorder=4,
            )

        # Standardized pathway names
        b.set_yticks(
            y,
            [pathway_label(p) for p in q.pathway],
            fontsize=9,
        )

        b.set_xlabel(
            "Mean summed ΔELPD (descriptive)"
        )

        # Reserve room for the legend
        b.set_ylim(-0.6, len(q) + 1.0)

        # Legend handles
        b.scatter(
            [], [],
            c=PASS,
            s=35,
            label="Method-diagnostic pass",
        )

        b.scatter(
            [], [],
            c=ADULT,
            s=35,
            label="Diagnostic caution/failure",
        )

        b.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=2,
            frameon=False,
            fontsize=8,
            columnspacing=1.2,
            handletextpad=0.5,
        )

    # ============================================================
    # Panel C
    # Predictive support across cohorts
    # ============================================================

    label(c, "C", "Predictive support across cohorts")

    # Other evaluated pathways
    other = t.loc[
        ~t.pathway.isin(s.pathway)
    ]

    # Shared candidates requiring diagnostic caution
    caution = s.loc[
        ~s.both_method_diagnostic_pass
    ]

    # Diagnostic-qualified shared candidates
    good = s.loc[
        s.both_method_diagnostic_pass
    ]

    c.scatter(
        other.pediatric_delta_elpd,
        other.adult_delta_elpd,
        c=".76",
        s=20,
        label="Other pathways",
    )

    c.scatter(
        caution.pediatric_delta_elpd,
        caution.adult_delta_elpd,
        c=ADULT,
        s=36,
        label="Shared nominal OU",
    )

    c.scatter(
        good.pediatric_delta_elpd,
        good.adult_delta_elpd,
        c=PASS,
        s=48,
        label="Method-diagnostic pass",
    )

    # Highlight NF-κB
    nf = t.loc[
        t.pathway.eq("NFKB_SIGNALING")
    ]

    if len(nf):

        r = nf.iloc[0]

        c.scatter(
            [r.pediatric_delta_elpd],
            [r.adult_delta_elpd],
            marker="D",
            facecolors="none",
            edgecolors=NF,
            s=100,
            linewidths=1.3,
            zorder=5,
        )

        c.annotate(
            "NF-κB",
            (
                r.pediatric_delta_elpd,
                r.adult_delta_elpd,
            ),
            xytext=(-8, 9),
            textcoords="offset points",
            ha="right",
            color=NF,
            fontsize=9,
        )

    c.axhline(0, c=".6", lw=.8)
    c.axvline(0, c=".6", lw=.8)

    c.set_xlabel("Pediatric PSIS ΔELPD")
    c.set_ylabel("Adult exact ΔELPD")

    c.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.16),
        frameon=False,
        fontsize=8,
        handletextpad=0.5,
    )

    label(d,"D","NF-κB: observed evidence in the full screen")
    d.axis("off")
    if nf.empty:
        d.text(.05,.8,"NF-κB was not available in the input pathway panel.",transform=d.transAxes)
    else:
        r=nf.iloc[0]; cand=s.loc[s.pathway.eq("NFKB_SIGNALING")]
        rank=f"{int(cand.iloc[0].shared_candidate_rank)} of {len(s)}" if len(cand) else "Not a shared candidate"
        lines=[("Shared candidate rank",rank),
               ("Pediatric ΔELPD ± paired SE",f"{r.pediatric_delta_elpd:.2f} ± {r.pediatric_delta_elpd_se:.2f}"),
               ("Adult exact ΔELPD ± paired SE",f"{r.adult_delta_elpd:.2f} ± {r.adult_delta_elpd_se:.2f}"),
               ("Adult previous PSIS ΔELPD",f"{r.adult_psis_delta_elpd:.2f}"),
               ("Pediatric predictive diagnostic",str(r.pediatric_diagnostic_status).replace("_"," ")),
               ("Adult exact fold sampling",f"{int(r.adult_n_fits_sampling_pass)}/10 model fits passed"),
               ("Patients favoring OU (adult)",f"{int(r.adult_n_heldout_ou_positive)}/5"),
               ("Shared + method-specific gate","Pass" if r.shared_ou_diagnostic_pass else "Not passed")]
        for i,(k,v) in enumerate(lines):
            y=.92-i*.105;d.text(.01,y,k,transform=d.transAxes,ha="left",va="center",fontsize=9)
            d.text(.99,y,v,transform=d.transAxes,ha="right",va="center",fontsize=10,fontweight="bold")
            d.plot([.01,.99],[y-.045,y-.045],transform=d.transAxes,c=".87",lw=.6)
        d.text(.01,.02,"Prioritization is hypothesis-generating, not evidence of causal control.",transform=d.transAxes,fontsize=8,color=".35")
    f.suptitle("Systematic pathway prioritization after exact adult patient-held-out validation",fontweight="bold",fontsize=15)
    save(f,out,"Figure6_Exact_LOO_Pathway_Prioritization")


if __name__=="__main__":main()
