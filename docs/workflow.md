# Computational workflow

The project is organized into six analytical branches, retaining the original script numbering. The input/output mapping below is based on the project workflow inventory and manuscript figures. The original filenames and local directory structure are retained where informative; actual relative paths should be reconciled against the uploaded scripts before release.

## A. Exploratory molecular-module analyses (Steps 01–08)

These scripts document the foundational molecular-module analyses using GSE235063 and GSE235923. They complement, but do not replace, the final 59-pathway manuscript analysis.

| Step | Script | Main input | Main output |
| --- | --- | --- | --- |
| 01 | `01_download_and_inventory_data.py` | Raw GSE235063 and GSE235923 files | Data inventories and inventory report |
| 02 | `02_build_patient_stage_metadata.py` | Dataset inventories and sample metadata | Patient/sample/stage and longitudinal transition manifests |
| 03 | `03_qc_and_harmonize_single_cell_data.py` | Preferred processed manifest | Harmonized AnnData objects and QC summaries |
| 04 | `04_annotate_GSE235923_cells.py` | Harmonized GSE235063/GSE235923 objects | Candidate malignant/nonmalignant labels and annotation audits |
| 05 | `05_score_molecular_modules.py` | Harmonized and annotated objects | Molecular-module scores and scoring/QC outputs |
| 06 | `06_build_pathway_state_space.py` | Module-scored objects | State vectors, reliability, heterogeneity, displacement and PCA outputs |
| 07 | `07_compare_reliability_weighted_ou_vs_brownian.py` | State vectors, displacements and reliability | Reliability-weighted model comparisons and predictions |
| 08 | `08_bayesian_pathway_specific_dynamics.py` | OU observation table | Exploratory Bayesian pathway-dynamics outputs |

## B. Native adult AML analysis (Steps 09–16)

| Step | Script | Main input | Main output |
| --- | --- | --- | --- |
| 09 | `09_inventory_GSE116256_raw.py` | GSE116256 expression and annotation files | Sample manifest, inventory and pairing audit |
| 10 | `10_build_GSE116256_anndata.py` | Sample manifest and raw files | QC-filtered AnnData object and loading audits |
| 11 | `11_define_GSE116256_malignant_cells.py` | QC-filtered AnnData | Malignant-cell annotations and label summaries |
| 11.5 | `11.5_build_pathway_gene_sets.py` | Pathway definitions | Shared GMT, pathway metadata, colors and gene-reuse audit |
| 12 | `12_score_GSE116256_pathway_activities.py` | Annotated cells and shared GMT | Cell/sample pathway scores, gene coverage and sample support |
| 13 | `13_build_GSE116256_pathway_state_space.py` | Sample pathway scores | State matrices, coverage, PCA and patient/transition support |
| 14 | `14_build_GSE116256_pathway_transitions.py` | State matrices and pathway scores | Longitudinal pathway-transition tables |
| 15 | `15_fit_GSE116256_OU_vs_Brownian.py` | Eligible pathway transitions | Native adult OU/Brownian fits, run manifests and constraint spectra |
| 16 | `16_analyze_pathway_constraint_spectrum.py` | Adult native spectra | Annotated spectra, half-lives, category summaries and support-threshold sensitivity |

Recorded branches include all cells, malignant cells and primitive cells, with malignant-cell support thresholds of at least 10 or 20 cells. The main manuscript inputs must be traced to the exact selected branch.

## C. Native pediatric AML analysis (Steps 17–20)

| Step | Script | Main input | Main output |
| --- | --- | --- | --- |
| 17 | `17_build_GSE235063_DX_REL_malignant_pseudobulk.py` | Processed longitudinal pediatric manifest and expression/metadata files | Malignant pseudobulk counts, log2 CPM, sample metadata and processing/QC audit |
| 18 | `18_score_GSE235063_malignant_pathway_activities.py` | GSE235063 processed cells, shared GMT and metadata | Malignant-cell/sample pathway scores, coverage and scoring audits |
| 19 | `19_build_GSE235063_pathway_state_space_and_transitions.py` | Pediatric pathway scores and sample support | State matrices, transition tables and support manifests for ≥10, ≥20 and ≥50 malignant cells |
| 20 | `20_fit_GSE235063_reduced_OU_vs_Brownian.py` | Pediatric longitudinal transition tables | Reduced OU/Brownian model outputs and pathway constraint spectra |

The reduced pediatric model is the manuscript's selected pediatric formulation. An earlier fuller pediatric model (`20_fit_GSE235063_OU_vs_Brownian.py`) may be retained for historical comparison if present but is not the default manuscript model.

Step 17 is a documented pseudobulk branch; Step 18 scores pathways from the processed expression inputs according to the workflow inventory. Do not assume Step 18 necessarily consumes the Step 17 pseudobulk outputs.

## D. Native cross-cohort comparison (Steps 21–22)

| Step | Script | Main input | Main output |
| --- | --- | --- | --- |
| 21 | `21_compare_pediatric_vs_adult_AML_pathway_spectra.py` | Native adult and reduced pediatric spectra, pathway metadata | Matched pathway-level, global, category and developmental/adaptive comparisons |
| 22 | `22_plot_adult_vs_pediatric_constraint_spectra.py` | Native adult and reduced pediatric spectra | Comparative spectra, cohort-specific order/rank tables and class summaries |

The recorded Step 21 inputs are adult `malignant_ge20` and pediatric reduced `malignant_ge20`; Step 22 is listed with adult `malignant_ge10` and pediatric reduced `malignant_ge20`. These different adult support thresholds may reflect alternative analytical branches. Verify the exact source files for each final figure rather than treating the two branches as interchangeable.

## E. Harmonized methodological stress test (Steps 23–27)

| Step | Script | Main input | Main output |
| --- | --- | --- | --- |
| 23 | `23_select_GSE116256_diagnosis_followup_pairs.py` | Annotated adult cells | Selected diagnosis–follow-up pairs, malignant-cell counts and exclusion/pairing audit |
| 24 | `24_score_GSE116256_59_pathways.py` | Selected pairs and pathway-scored adult object | Matched 59-pathway score tables, cell-level scores and audits |
| 25 | `25_build_GSE116256_harmonized_transitions.py` | Matched pathway scores | Harmonized transition table and patient/pathway audit summaries |
| 26 | `26_fit_GSE116256_reduced_OU_vs_Brownian.py` | Harmonized adult transitions | Reduced-model results, parameter tables, pointwise LOO, diagnostics and run config |
| 27 | `27_compare_pediatric_adult_harmonized_results.py` | Adult reduced-model results/diagnostics and pediatric reduced spectrum | Matched pathway comparisons, shared signals, rank shifts, diagnostics, summary metrics and comparison config |

The recorded workflow uses adult `malignant_ge10` harmonized results and pediatric reduced `malignant_ge20` results for Step 27. Harmonization therefore concerns the selected common pathway representation, longitudinal construction and reduced-model formulation; it should not be described as identical cell-count thresholds or identical clinical stage composition unless verified by the scripts. The native analyses and the harmonized analysis answer complementary questions.

## F. Manuscript figure generation (Steps 28–33)

| Step | Expected script | Manuscript figure | Principal analysis sources |
| --- | --- | --- | --- |
| 28 | `28_make_fig1.py` | Framework: cohorts, pathway states, transitions, Brownian/OU models, constraint | Conceptual framework and final workflow |
| 29 | `29_make_fig2.py` | Joint pathway-state space, trajectories, displacement, dispersion, transition structure | Steps 12–14, 18–19 |
| 30 | `30_make_fig3.py` | Native adult/pediatric spectra, θ versus ΔELPD, return half-lives, native constraint classes | Steps 15–16, 20, 22 |
| 31 | `31_make_fig4.py` | Native ΔELPD/rank concordance, shared versus cohort-specific classes, pathway differences | Steps 21–22 |
| 32 | `32_make_fig5.py` | Harmonization design, matched OU evidence, shared signals, rank shifts, summary metrics | Steps 23–27 |
| 33 | `33_make_fig6.py` | 59→43→13→2 screening, candidate prioritization, NF-κB evidence, state-control hypothesis | Steps 16, 21, 27 |

The script names above reflect the planned figure numbering. Reconcile exact filenames and output locations if the uploaded scripts differ. Each figure should be traceable to its source tables and manuscript version.

## Execution order

1. Obtain eligible raw/processed input files and build the shared pathway configuration.
2. Run adult Steps 09–16 and pediatric Steps 17–20 (document independent or optional branches).
3. Run native comparison Steps 21–22.
4. Run adult harmonization Steps 23–26 and matched comparison Step 27.
5. Generate Figures 1–6 with Steps 28–33.

Steps 01–08 are exploratory and may be run separately. Do not blindly execute all numbered scripts: confirm each script's inputs, model branch, and outputs, particularly the ≥10/≥20 cell support variants.

See [the model specification](model_specification.md) and [reproduction checks](reproducibility.md).
