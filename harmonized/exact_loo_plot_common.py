"""Common input validation and plotting defaults for revised Figures 5 and 6."""
from pathlib import Path
import argparse
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PED="#346B9B"; ADULT="#C8783F"; PASS="#24765B"; CAUTION="#9A9A9A"; NF="#662B75"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelsize":10,"axes.titlesize":11,
                     "pdf.fonttype":42,"ps.fonttype":42})

def data():
    p=argparse.ArgumentParser()
    p.add_argument("--project-root",type=Path,default=Path(os.environ.get("AML_PROJECT_ROOT",Path.home()/"Desktop/Molecular_Pathways_OU_Levy_Model")))
    args=p.parse_args();root=args.project_root
    folder=root/"cross_cohort"/"27b_pediatric_PSIS_adult_exact_LOO_comparison"
    cf=folder/"pediatric_adult_exact_LOO_pathway_comparison.csv"
    sf=folder/"pediatric_adult_exact_LOO_shared_candidates.csv"
    cfg=json.loads((folder/"exact_LOO_comparison_config.json").read_text())
    if cfg.get("complete") is not True or cfg.get("comparison_sha256")!=hashlib.sha256(cf.read_bytes()).hexdigest() or cfg.get("candidate_sha256")!=hashlib.sha256(sf.read_bytes()).hexdigest():
        raise ValueError("Run the completed 27b comparison before plotting.")
    t=pd.read_csv(cf);s=pd.read_csv(sf)
    if len(t)!=59 or t.pathway.nunique()!=59:
        raise ValueError("Expected complete 59-pathway comparison.")
    if set(s.pathway)!=set(t.loc[t.shared_ou_supported,"pathway"]):
        raise ValueError("Candidate screen and comparison differ.")
    out=root/"figures"/"exact_loo_validation";out.mkdir(parents=True,exist_ok=True)
    return t,s,out

def label(ax,letter,title):
    ax.text(-.12,1.08,letter,transform=ax.transAxes,fontweight="bold",fontsize=15,va="top")
    ax.set_title(title,loc="left",fontweight="bold",pad=12)

def nice(name):
    return str(name).replace("NFKB","NF-κB").replace("_"," ").title().replace("Nf-Κb","NF-κB").replace("Nf-κb","NF-κB")

def save(fig,out,stem):
    for extension in ["pdf","png","svg"]:
        fig.savefig(out/f"{stem}.{extension}",dpi=400,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    print(f"Saved figure PDF, PNG, SVG: {out/stem}")
