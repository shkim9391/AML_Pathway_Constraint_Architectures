# Reproducibility guide

## Status

This is a research repository accompanying a manuscript in preparation. The documentation follows the provided project workflow, but the private repository's uploaded code and run outputs have not yet been audited against every implementation detail. The checks below establish the requirements for a reproducible public release.

## 1. Environment setup

From the repository root:

```bash
conda env create -f environment.yml
conda activate molecular_bayes
python --version
```

The draft environment is based on the author's development setup (Python 3.12, PyMC 6.x, ArviZ 1.x) and adds candidate dependencies for data processing, figures and tabular formats. Confirm the actual imports and resolve the environment on the target platform before analysis. The development environment was created on macOS; platform-specific resolution and numerical behavior should be tested.

Record the successful environment after validation:

```bash
conda env export --no-builds > environment.resolved.yml
conda list --explicit > conda-explicit.txt
```

The explicit export is platform-specific. Review exports for local paths or private channel URLs before committing. Retain `environment.yml` as the portable specification and record the tested platform, exact package versions and any additional dependencies.

## 2. Local data and paths

- Follow the acquisition instructions in [data/README.md](../data/README.md).
- Keep raw data and restricted patient-level records outside the tracked public files.
- Check each script for hard-coded paths from the original local project. Replace these with appropriate repository-relative paths, arguments, or configurable data/output roots while preserving the computation and existing naming.
- Preserve the original case of directory names and the distinction between source datasets.
- Check that each analysis script reads the correct preceding output and writes to an intended local location.

A useful local review command, run from the repository root:

```bash
git grep -nE '/Users/|/Desktop/|GSE235923_RAW|malignant_ge(10|20|50)' -- '*.py'
```

Review matches rather than automatically replacing them. The recorded Step 17 input directory is labeled GSE235923_RAW beneath GSE235063 in the older inventory; confirm the actual source directory in the script and correct the documentation/path if needed. Verify Step 21 versus Step 22 adult threshold usage and the adult/pediatric thresholds in Step 27.

## 3. Figure-only reproduction

The fastest route, once paths are reconciled, is to regenerate the main figures from the saved aggregate result tables.

1. Verify that every figure input is present in `results/` (or the location required by the figure script).
2. Record exact file names, threshold/branch tags, and the corresponding generating script/run.
3. Run each figure script from the appropriate working directory.
4. Check the exported figures against the manuscript, including panel lettering, units, sample/transition counts, rankings, and statistical annotations.

Example commands **after** input and output paths have been made portable and script filenames confirmed:

```bash
python figure_scripts/28_make_fig1.py
python figure_scripts/29_make_fig2.py
python figure_scripts/30_make_fig3.py
python figure_scripts/31_make_fig4.py
python figure_scripts/32_make_fig5.py
python figure_scripts/33_make_fig6.py
```

If a script needs additional arguments, use the arguments defined in that script; do not assume this example is a complete execution interface.

## 4. Full analysis reproduction

See [workflow.md](workflow.md). Run adult and pediatric preprocessing and pathway analysis, then native comparison, harmonized stress test, and figure generation. The exploratory Steps 01–08 are separate from the manuscript's final 59-pathway analysis.

Retain enough information to identify the exact branch used for each result. For Bayesian models, archive the run manifests/configurations, convergence summaries, comparative ELPD and diagnostic tables. Full posterior draws can be stored outside Git where size or data-use constraints require it.

## 5. Manuscript reference checks

The values below are the current manuscript-reported reference values. They are targets for checking outputs, not constants to insert into code. Reconcile any discrepancy against the actual run configuration, source tables and manuscript version.

| Figure | Reference check |
| --- | --- |
| 2 | 59 shared pathways; 22 pediatric and 5 adult transitions reported in the displayed state-space comparison; confirm selected branches and cohort counts |
| 3 | Native constraint spectra, θ, half-life units, and diagnostic flags agree with source model summaries |
| 4 | 59 matched pathways; native ΔELPD Spearman ρ = −0.29; integrated rank ρ = −0.22; strong in pediatric only: 2; adult only: 2; both: 0; neither: 55 |
| 5 | 43 pathways favor OU in both harmonized cohorts; 13 shared candidates; ΔELPD and rank ρ = −0.21; median absolute ΔELPD difference = 3.62 |
| 6 | 59 → 43 → 13 → 2 strict diagnostic passes; NF-κB rank 1 of 13, pediatric ΔELPD 13.41, adult ΔELPD 2.77, pediatric/adult ranks 1/7, strict diagnostic pass |

Confirm the native strong-constraint category counts and pathway identities, all 13 shared candidate identities, both strict diagnostic passes, and the exact criteria for every screening step. Maintain a consistent distinction between positive OU support, native strong-constraint classification, shared-candidate eligibility and strict diagnostic robustness.

## 6. Pre-release checks

- [ ] All required source scripts and configuration files are versioned.
- [ ] Paths are portable; raw inputs are described in the data guide.
- [ ] Environment resolves and required imports work.
- [ ] All 59 pathway definitions and cohort-specific gene coverage are recorded.
- [ ] Patient/sample/transition counts and disease-stage composition agree with the manuscript; the unit for elapsed time is explicit.
- [ ] Native and harmonized malignant-cell support thresholds are recorded for each figure.
- [ ] Exact Brownian/OU likelihoods, priors, sampling settings, and PSIS-LOO unit are documented.
- [ ] Model-fit limitations, convergence criteria, predictive uncertainty and diagnostic thresholds are documented.
- [ ] Ranking formula, constraint classes, shared-candidate screen and strict pass criteria are reproducible from code.
- [ ] All six final figures regenerate from the specified data/results.
- [ ] Primary tables and figure sources reproduce the manuscript-reported values.
- [ ] Raw data, access-controlled files, individual-level sensitive outputs, secrets, and large intermediates are absent from the public release and Git history.
- [ ] License, software citation metadata, release version, archive DOI if available, and manuscript reference are finalized.

## 7. Repository release

Keep the repository private during manuscript preparation and validation. Before publication, review both tracked files and Git history; adding a .gitignore does not delete already tracked files. Publish only permitted code, configuration, aggregate results and figures. Tag the exact manuscript-supporting commit (for example, `v1.0.0` once validated), create a GitHub release, and consider archiving that release for a persistent DOI. Update the README and CITATION.cff with verified release and article metadata at that time.
