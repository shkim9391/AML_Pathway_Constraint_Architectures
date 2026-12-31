[README.md](https://github.com/user-attachments/files/36901570/README.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25820724.svg)](https://doi.org/10.5281/zenodo.25820724)
# Pathway Constraint Architectures in AML

**Pathway-resolved stochastic dynamics reveal distinct constraint architectures in pediatric and adult acute myeloid leukemia**

Seung-Hwan Kim  
Department of Biology, Fisher College, Boston, Massachusetts, USA  
Correspondence: seung-hwan.kim@fisher.edu

This repository contains the computational workflow, pathway definitions, analysis results, and figure-generation scripts for a study of longitudinal molecular pathway dynamics in acute myeloid leukemia (AML).

## Overview

The analysis represents malignant-cell single-cell transcriptomic profiles as patient/sample-level states in a common space of 59 molecular pathways. Pathway-specific longitudinal transitions are evaluated using Brownian and Ornstein–Uhlenbeck (OU) stochastic models. Model-derived restoring rates, return half-lives, and differences in expected log predictive density (ΔELPD) characterize pathway-level dynamical constraint.

The study has three main objectives:

1. Characterize the spectrum of pathway-specific restoring dynamics within pediatric and adult AML.
2. Compare the relative organization of pathway constraints between cohorts and assess methodological sensitivity through a harmonized analysis.
3. Identify shared dynamical candidates through pathway-wide screening and diagnostic evaluation.

In the manuscript analysis, the native cohort-specific constraint rankings showed weak cross-cohort concordance. In the harmonized comparison, 43 of 59 pathways favored OU over Brownian dynamics in both cohorts, 13 met the shared-candidate screening criteria, and two met the strict diagnostic criteria. NF-κB signaling emerged as the leading shared candidate. These are observational, model-based findings; they do not establish causal pathway control or therapeutic efficacy.

## Data

| Dataset | Role |
| --- | --- |
| [GSE235063](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE235063) | Pediatric AML longitudinal pathway analysis |
| [GSE116256](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116256) | Adult AML longitudinal pathway analysis |
| [GSE235923](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE235923) | Exploratory pediatric therapy-associated molecular-module analysis |

Raw sequencing matrices and access-controlled files are not intended to be redistributed here. Instructions for obtaining the source data and organizing local inputs are provided in [data/README.md](data/README.md). Use the access and redistribution conditions of the original datasets.

## Repository structure

```text
AML_Pathway_Constraint_Architectures/
├── README.md                 # Project overview and quick start
├── environment.yml          # Conda environment specification
├── .gitignore               # Local and large-data exclusions
├── CITATION.cff             # Software citation metadata
├── config/                 # Pathway definitions and annotations
├── exploratory/            # Steps 01–08: foundational analyses
├── adult_AML/              # Steps 09–16: adult pathway modeling
├── pediatric_AML/          # Steps 17–20: pediatric pathway modeling
├── cross_cohort/           # Steps 21–22: native comparison
├── harmonized/             # Steps 23–27: harmonized comparison
├── figure_scripts/         # Steps 28–33: manuscript figures
├── results/                # Selected analysis tables and summaries
├── figures/                # Manuscript figures
├── data/
│   └── README.md
└── docs/
    ├── workflow.md
    ├── model_specification.md
    └── reproducibility.md
```

## Installation and use

Clone the repository (GitHub access is required while it is private):

```bash
git clone https://github.com/shkim9391/AML_Pathway_Constraint_Architectures.git
cd AML_Pathway_Constraint_Architectures
conda env create -f environment.yml
conda activate molecular_bayes
```

The environment file is a draft based on the development environment, not an exact lockfile. Before running analyses, verify platform-specific package compatibility and the script paths to the downloaded data and intermediate outputs. Some scripts originated in the author's local project directory and may require adaptation to this repository layout. See the [reproducibility guide](docs/reproducibility.md).

### Reproduction routes

- **Figure/table reproduction:** use the supplied result summaries, configure the figure scripts' input/output paths, and execute the relevant scripts in `figure_scripts/`.
- **Full manuscript analysis:** obtain the source data; run adult and pediatric branches, followed by Steps 21–22 and 23–27, then Steps 28–33.
- **Exploratory analyses:** Steps 01–08 preserve the initial molecular-module analyses. They are documented separately and should not automatically be treated as prerequisites for the final 59-pathway fits.

See [the workflow guide](docs/workflow.md) for stage-by-stage inputs, outputs, and figure provenance. See [model specifications](docs/model_specification.md) for the statistical formulation and interpretation of model comparisons.

## Manuscript figures

| Figure | Topic |
| --- | --- |
| 1 | Molecular Pathway Dynamics framework |
| 2 | Longitudinal AML pathway-state space |
| 3 | Pathway-specific constraint spectra |
| 4 | Native pediatric–adult comparison |
| 5 | Harmonized methodological stress test |
| 6 | Systematic pathway prioritization and a testable state-control hypothesis |

## Citation

Please cite the associated manuscript and this repository when using the workflow. The manuscript is in preparation; publication details and an archival DOI will be added when available. See [CITATION.cff](CITATION.cff).

## Status

Research code accompanying a manuscript in preparation. Exact software versions, run configurations, pathway-selection rules, and reproducibility checks should be finalized against the manuscript-generating analysis before the public release. No software license is asserted here; a license will be specified when the release policy is finalized.
