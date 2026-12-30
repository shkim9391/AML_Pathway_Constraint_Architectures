# AML pathway dynamics — corrected variance and common reduced-model workflow

**Purpose.** Correct the units of endpoint measurement uncertainty, and compare pediatric and adult AML under one common reduced Brownian/OU specification. These are replacement scripts derived from the uploaded originals. This package contains code, not new empirical findings.

## 1. Changes and analytical decisions

| Script | Role | Change |
|---|---|---|
| 14 | Adult native transition construction | Divide endpoint SEs by their diagnosis SD before squaring and adding. Preserve raw SE/variance and imputation flags. Invalid/degenerate reference excludes a transition. |
| 19 | Pediatric native transition construction | Same scale correction; retain bootstrap-first uncertainty with analytical fallback; do not substitute zero for missing uncertainty. Output separate analytical-only standardized variance for the common model. |
| 25 | Adult harmonized transition construction | Apply full-cohort malignant diagnosis reference from Step 12 to Step 24 raw scores; divide endpoint variances by diagnosis SD squared. Preserve raw states and variances. |
| 15 | Adult native inference | Retain original treatment-shifted model and priors. Require corrected transition inputs; reject invalid variance instead of imputing in the fitting script. |
| 20 (reduced) | Pediatric native inference | Retain original reduced model, priors and native constraint ranking/classification. Require corrected inputs. |
| 26 | **Common reduced inference for both cohorts** | One executable, one likelihood/prior set, one sampler configuration, paired PSIS-LOO SE, common schema, separate cohort outputs. Fix duplicate diagnostics/parameter/pointwise appends. |
| 27 | Harmonized comparison | Both cohort inputs now come from Step 26; require matching completed run manifests and exactly two unique diagnostic rows per pathway. Keep existing common one-SE evidence classes and screening/diagnostic thresholds. |
| 16 | Adult native postprocessing | Resolve adult data paths via AML_PROJECT_ROOT; no statistical change. |
| 33 | Figure 6 | Remove preemptive wording that NF-κB is a leading shared candidate. Evidence card reports actual post-rerun result. |

The **native** analyses remain cohort-specific, including their respective uncertainty selection rules and model structures. The revised **harmonized** comparison uses malignant_ge10 in both cohorts, with all eligible complete pediatric diagnosis–relapse pairs and the five selected adult diagnosis–treatment-associated-follow-up pairs. No arbitrary matching of pediatric sample size to adult sample size. This is not a direct relapse replication; stages, sample sizes, sampling intervals, and original cell-level scoring contexts still differ.

For pathway p with diagnosis mean m and diagnosis sample SD s, state x=(a-m)/s. If raw endpoint SE is e, its z-scale SE is e/s. The additive transition measurement variance is (e0/s)^2+(e1/s)^2. The reference is cohort- and compartment-specific and comes from the full upstream diagnosis sample distribution (not only five adult pairs). Nonfinite or near-zero diagnosis SD (<=1e-12) is invalid. Reference estimation is treated as fixed. This preserves the existing approximate additive measurement-error likelihood; it is not a latent-state observation-error model and does not propagate uncertainty of the diagnosis reference itself.

For the **common** models, both endpoint uncertainties are analytical sample mean variances: v_t = cell-level sample variance / number of scored cells / s^2. Step 19 uses the analytical activity_se from Step 18, which used within-sample SD/sqrt(n_cells). Confirm all original scores are finite (or that n_cells equals the number of valid scores); Step 24 uses nonmissing cell counts. If cell scores contain missing values, revisit Step 18 aggregation using valid per-pathway counts before fitting, rather than treating the two formulas as equivalent.

The native adult workflow retains the original max(bootstrap SE, analytical SE) and raw-score median fallback (0.05 if unavailable); divide by the diagnosis SD only after choosing/filling SE. Native pediatric workflow uses finite nonnegative bootstrap SE preferentially, then finite nonnegative analytical SE; an unavailable estimate results in an ineligible transition, not zero variance.

### Common reduced models and priors

- Brownian: x1 ~ Normal(x0 + beta*dt, sqrt(sigma^2*dt + v)).
- OU: x1 ~ Normal(mu + (x0-mu)*exp(-theta*dt), sqrt(sigma^2*(1-exp(-2*theta*dt))/(2*theta) + v)).
- beta ~ Normal(0, 0.5); sigma ~ HalfNormal(0.5) in both models.
- mu ~ Normal(0, 1); theta ~ LogNormal(log(0.30), 0.50) in OU (theta in inverse months).
- The prior set is the original pediatric reduced model's induced priors. The original adult reduced HalfNormal(theta) prior is intentionally replaced. Parameterization is explicit LogNormal, rather than the original pediatric transformed latent Normal.
- PyMC, 4 chains/cores, 2,000 tuning and 2,000 retained draws per chain, target_accept=0.99, base seed 20260728; both models include the same numerical total variance floor 1e-10.
- PSIS-LOO computed at the patient-transition level; each patient supplies one transition per pathway in the common models. Delta ELPD = OU minus Brownian. Paired SE = sqrt(n*sample_variance(pointwise differences)). Nominal OU support requires Delta ELPD > SE; Brownian support requires Delta ELPD < -SE; otherwise uncertain. Nominal evidence does not by itself imply reliable diagnostics.
- Strict pass in Step 27 for both models: no divergences, R-hat <=1.01, bulk and tail ESS >=100, Pareto k <=0.70, and no LOO warning. Nominal shared OU support is OU-supported in both cohorts. High Pareto k merits caution or exact held-out refits rather than a stronger biological claim.

The prior correction addresses unequal prior scales as well as raw versus z-state differences. Keep this common specification fixed across cohorts; if conducting prior sensitivity, apply each alternative identically to both and report separately.

## 2. Setup and preserve old results

Unzip this package into the existing Mac project. The scripts can run from the extracted folder; there is no need to overwrite original Python files. Do **not** run this workflow over the old outputs without archiving them. The scripts retain historical output names so downstream plotting code can consume new outputs.

```bash
conda activate molecular_bayes
export AML_PROJECT_ROOT="$HOME/Desktop/Molecular_Pathways_OU_Levy_Model"
export SCRIPTS="$AML_PROJECT_ROOT/corrected_AML_pathway_workflow"
cd "$AML_PROJECT_ROOT"
python -V
python -c 'import pymc,pytensor,arviz; print(pymc.__version__,pytensor.__version__,arviz.__version__)'
# The environment previously reported: Python 3.12.13; PyMC 6.2.0; PyTensor 3.2.3; ArviZ 1.2.0.
# Capture actual environment used for the new run.
conda env export > "$AML_PROJECT_ROOT/environment_variance_corrected.yml"

# Review exactly what moves, then archive old result trees + figures.
bash "$SCRIPTS/archive_previous_outputs.sh" --dry-run
bash "$SCRIPTS/archive_previous_outputs.sh" --apply
```

If extracted elsewhere, set SCRIPTS to that directory. The archive command does not move or modify Step 12, 13, 18, 23 or 24 inputs, raw data, or existing source code. Archive additional analyses/outputs not covered by this script separately. Retain the archive until new results have been checked.

## 3. Rebuild transition tables

Provided that the upstream Step 12, 13, 18, 23 and 24 outputs already exist, there is no need to rescore all pathway activities or reselect adult sample pairs. Step 25 now additionally needs the Step 12 malignant sample score CSV containing diagnosis_mean and diagnosis_sd. Step 19 uses the stored pediatric diagnosis_sd.

```bash
python "$SCRIPTS/14_build_GSE116256_pathway_transitions.py"
python "$SCRIPTS/19_build_GSE235063_pathway_state_space_and_transitions.py"
python "$SCRIPTS/25_build_GSE116256_harmonized_transitions.py"

# Lightweight data validation; no sampling and no fit output files.
python "$SCRIPTS/26_fit_GSE116256_reduced_OU_vs_Brownian.py" --cohort adult --validate-only
python "$SCRIPTS/26_fit_GSE116256_reduced_OU_vs_Brownian.py" --cohort pediatric --validate-only
```

Review both native transition-summary files. Verify that the 59-pathway panel is present, positive elapsed months, valid scaled variance and reference fields, and that no important transitions were lost owing to missing reference/uncertainty. The adult common input must have 295 rows (5 patients × 59 pathways). The pediatric common input must have a complete grid of 59 pathways and the same eligible patient set across pathways; its count is derived, not assumed. The preflight deliberately stops if essential fields are missing or the patient-pathway panel is incomplete. Investigate errors instead of bypassing the checks.

## 4. Refit the native spectra

The adult native primary threshold in Script 15 is >=10 cells; the current Figure 3 and Figure 4 scripts explicitly use the >=20 adult results. Rerun both. Pediatric native primary remains >=20.

```bash
python "$SCRIPTS/15_fit_GSE116256_OU_vs_Brownian.py" --analysis malignant_ge10 --all-pathways
python "$SCRIPTS/15_fit_GSE116256_OU_vs_Brownian.py" --analysis malignant_ge20 --all-pathways
python "$SCRIPTS/20_fit_GSE235063_reduced_OU_vs_Brownian.py" --analysis malignant_ge20 --all-pathways
python "$SCRIPTS/16_analyze_pathway_constraint_spectrum.py"
```

If the manuscript uses additional primitive-cell/all-cell or pediatric ge10/ge50 native sensitivity results, rerun the corresponding available analyses using the same scripts and new inputs. Do not run the separate unused pediatric treatment-shifted Script 20 for the primary analysis. Do not use --resume from the previous run (native fit scripts guard against old or populated output paths). If a run fails, archive its partial output before restarting. Review the manifests and verify all manuscript pathways completed.

## 5. Refit the harmonized analyses

Use the **same Script 26 file** twice. It intentionally retains the historic filename but now supports both cohorts. The pediatric result here is separate from Step 20's native spectrum.

```bash
python "$SCRIPTS/26_fit_GSE116256_reduced_OU_vs_Brownian.py" --cohort adult
python "$SCRIPTS/26_fit_GSE116256_reduced_OU_vs_Brownian.py" --cohort pediatric
python "$SCRIPTS/27_compare_pediatric_adult_harmonized_results.py"
```

For optional posterior serialization, add --save-idata to both fit commands; this requires additional disk space. Two full common runs fit 236 models (59 × 2 models × 2 cohorts); native runs add further sampling. Run sequentially unless RAM and CPU resources permit more. Expect potentially lengthy sampling, and inspect warnings rather than assuming successful convergence.

New common fit outputs:

```text
GSE116256/outputs/26_reduced_OU_vs_Brownian/
    GSE116256_reduced_OU_vs_Brownian_results_malignant_ge10.csv
    ..._diagnostics_malignant_ge10.csv
    ..._parameters_malignant_ge10.csv
    ..._pointwise_LOO_malignant_ge10.csv
    ..._run_config.json
GSE235063/outputs/26_reduced_OU_vs_Brownian/
    GSE235063_reduced_OU_vs_Brownian_results_malignant_ge10.csv
    ..._diagnostics_malignant_ge10.csv
    ..._parameters_malignant_ge10.csv
    ..._pointwise_LOO_malignant_ge10.csv
    ..._run_config.json
cross_cohort/27_pediatric_adult_harmonized_comparison/
    pediatric_adult_harmonized_pathway_comparison.csv
    (summary, diagnostics, figures, workbook and run config)
```

Confirm each Step 26 results table has 59 rows, diagnostics 118 unique pathway/model rows, parameters 295 rows when both models have 2 and 3 parameters, and pointwise rows equal 59 × patient count (one row per transition containing both models). Run configs must have complete=true and identical engine fingerprint, settings, priors, and software. Step 27 validates these settings.

## 6. Regenerate downstream outputs and revise the manuscript

Run original 22 and figure scripts 28–32 from the existing project locations after verifying their file paths. The uploaded original scripts 30/31 use adult >=20 native data whereas Script 22 uses adult >=10 native data: document that difference or align the manuscript/figure conventions deliberately. Script 32 (Figure 5) was not supplied here; inspect it for the old pediatric >=20 label or Step 20 input and update to the new common >=10 model inputs and Step 27 outputs before regenerating. Fig. 1 and Fig. 2 should also be checked for old sample counts and transition definitions.

For Figure 6, the included updated script neutralizes its NF-κB headline.

```bash
python "$SCRIPTS/33_figure6_systematic_pathway_prioritization.py"
```

If no shared pathways qualify, the original figure design intentionally stops; do not force a positive candidate story. Rework the figure to report the null or uncertain screen. If NF-κB qualifies but its rank or diagnostic status changes, use the new values. Previously reported numbers (43 both-positive, 13 shared candidates, two strict diagnostic passes) are **not** presumed to survive.

Compare old and corrected results:
- Native: number of eligible patients/transitions, theta, return half-life, Delta ELPD, constraint rank/class, diagnostic status, category summaries.
- Common: cohort-specific Delta ELPD and paired SE, model class frequencies, rank correlation, concordance, and strict shared support. Recheck the influence of each adult patient (five transitions per pathway). For influential pathways, consider exact leave-one-patient-out refits as a separate robustness analysis.
- Final candidate screen: all 59 pathways considered; report new counts and actual rank/diagnostics of NF-κB and glycolysis, even if they no longer qualify. Ranking by mean Delta ELPD is descriptive, not an additional significance test. Different patient counts affect summed ELPD and its SE; comparison remains exploratory.

Update the manuscript Methods, Results, figures, legends, and repository only after reviewing the corrected results. The original results archive should allow a transparent sensitivity comparison.

## 7. Validation

The included integration test creates synthetic cohort fixtures in a temporary directory, executes all corrected transition builders, checks the scale/variance identities, validates both common inputs, and exercises Step 27 using mock model results. It verifies rejection of the old state-scale flag and duplicate diagnostic rows. It never touches production data or fits MCMC.

```bash
python "$SCRIPTS/tests/test_transition_workflow.py"
```

All supplied Python files were syntax compiled, and this synthetic integration test passed in the authoring environment. The production datasets and the user's PyMC environment were not available here; full MCMC and figure rendering have not been tested. Inspect actual input score tables, diagnostic output and figure data before publication.
