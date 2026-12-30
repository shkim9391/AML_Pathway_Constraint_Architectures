# Exact leave-one-patient-out validation of adult AML pathway dynamics

## Goal

Validate all 59 adult harmonized pathways by exact refitting, not only NF-κB or previously selected candidates. Preserve the completed native and common PSIS-LOO analyses. Use the updated adult estimator in an explicitly labeled pediatric PSIS / adult exact sensitivity comparison. The existing Script 26 and Script 27 files and outputs are unchanged.

## Included files

| File | Role |
|---|---|
| 26b_fit_GSE116256_exact_patient_LOO.py | Adult exact held-out predictions, complete fold audit and pathway summaries |
| 27b_compare_pediatric_PSIS_adult_exact_LOO.py | New non-destructive version of Step 27; mixed-estimator comparison and adult PSIS-versus-exact sensitivity |
| 32b_figure5_exact_LOO_stress_test.py | Replacement Figure 5 source, including direct adult PSIS versus exact stress test |
| 33b_figure6_exact_LOO_pathway_prioritization.py | Replacement Figure 6 source with data-driven shared-candidate screening and neutral NF-κB card |
| exact_loo_plot_common.py | Shared plotting and integrity checks |
| tests/test_exact_loo.py | Numerical and synthetic end-to-end tests without MCMC |
| validation_report.txt | Test-run summary |

The package requires the **already used corrected Script 26** from the previous workflow, which supplies the original model fitting functions and their priors. It hashes that script and the actual transition data against the completed Step 26 manifests. Do not edit or overwrite Script 26 after the previous successful fit. No need to rerun Step 25, native fits, or Step 26.

## 1. Set up

Unzip the package directly inside the existing project directory, so the extracted directory is AML_Exact_LOO_Extension. Alternatively, point EXT below to its actual location.

```bash
conda activate molecular_bayes
export AML_PROJECT_ROOT="$HOME/Desktop/Molecular_Pathways_OU_Levy_Model"
export SCRIPTS="$AML_PROJECT_ROOT/corrected_AML_pathway_workflow"
export EXT="$AML_PROJECT_ROOT/AML_Exact_LOO_Extension"
export ENGINE="$SCRIPTS/26_fit_GSE116256_reduced_OU_vs_Brownian.py"
cd "$AML_PROJECT_ROOT"
```

Use the same environment and version of the existing corrected engine as the completed common Step 26 run. If a hash or software verification fails, investigate the mismatch; do not simply delete the validation check.

## 2. Preflight (no MCMC)

```bash
python "$EXT/26b_fit_GSE116256_exact_patient_LOO.py" --engine "$ENGINE" --validate-only
```

Expected: validated 59 pathways x 5 patients, planned 590 model refits. This checks the original standardized adult transition file, both patient/pathway completeness and input/engine fingerprints, and the prior/sampling configuration.

## 3. Recommended one-pathway smoke test

```bash
python "$EXT/26b_fit_GSE116256_exact_patient_LOO.py" --engine "$ENGINE" --smoke-pathway NFKB_SIGNALING
```

This performs 5 folds × 2 models = 10 model fits at the full settings and writes a separate directory, **26b_exact_patient_LOO_smoke_NFKB_SIGNALING**. A smoke test checks plumbing only, not pathway inclusion. Inspect the fold table, especially sampling diagnostics and the finite held-out log predictive densities. It need not yield a positive NF-κB result.

No smoke test is required for the production run, but it is recommended because the actual PyMC environment is on your Mac and this package was tested with synthetic non-MCMC data.

## 4. Production exact adult LOO — all 59 pathways

```bash
python "$EXT/26b_fit_GSE116256_exact_patient_LOO.py" --engine "$ENGINE"
```

Each pathway uses all five patients as successive held-out cases, training on the other four. For each fold, the same reduced pooled Brownian and OU models from corrected Step 26 are fit independently. Total: 59 pathways × 5 folds × 2 models = **590 refits**. Four chains, 2,000 tuning steps, 2,000 posterior draws per chain, 0.99 target acceptance, and the original priors. The deterministic fold seeds differ from the original full-data fit seeds.

The script checkpoints after every successful fit. If interrupted or a fit raises an exception, inspect failures.jsonl and then resume the **unchanged** run:

```bash
python "$EXT/26b_fit_GSE116256_exact_patient_LOO.py" --engine "$ENGINE" --resume
```

Resume verifies the inputs, code, and model settings. A completed fit with a flagged sampling diagnostic is retained and not silently rerun; the flag will affect downstream candidate qualification. An attempted fit that throws an exception is not counted as completed. Resolve the actual error before resuming. If settings or code genuinely need to change, archive the partial output and run separately rather than mixing results.

Outputs remain independent from Step 26:

```text
GSE116256/outputs/26b_exact_patient_LOO/
  GSE116256_exact_LOO_fold_fits.csv       # 590 distinct model-fold rows
  GSE116256_exact_LOO_pointwise.csv       # 295 paired held-out predictions
  GSE116256_exact_LOO_pathway_results.csv # 59 pathways
  GSE116256_exact_LOO_run_config.json     # complete=true on successful aggregation
  failures.jsonl                         # only if exceptions occurred
```

Do not proceed if there are missing predictions, duplicate folds, or an incomplete run config. All 590 successful predictions may be computable even if some folds fail sampling diagnostics; these cases must still be qualified rather than declared reliable. The fold table includes held-out and training IDs (audit for leakage), seed, number of draws, chain-specific score range, R-hat, ESS and divergences.

## 5. Updated Script 27 — keep original Step 27 as baseline

```bash
python "$EXT/27b_compare_pediatric_PSIS_adult_exact_LOO.py" --engine "$ENGINE"
```

27b verifies the complete exact run against the existing corrected Step 26 manifests, validates all 590 fold rows, recomputes the 59 exact ELPD differences, and compares them with the unchanged pediatric PSIS-LOO predictions. Both estimate the same conditional held-out prediction quantity, but use different computational methods. The original adult PSIS comparison is included in sensitivity columns, not overwritten.

```text
cross_cohort/27b_pediatric_PSIS_adult_exact_LOO_comparison/
  pediatric_adult_exact_LOO_pathway_comparison.csv
  pediatric_adult_exact_LOO_shared_candidates.csv
  pediatric_adult_exact_LOO_summary_metrics.csv
  adult_exact_vs_PSIS_sensitivity.csv
  exact_LOO_class_frequencies.csv
  exact_LOO_comparison_config.json
```

A method-qualified shared candidate requires:
1. Pediatric and adult ΔELPD each greater than their paired SE (same nominal one-SE rule as Step 27).
2. Pediatric strict PSIS diagnostic pass for **both** full-data models (0 divergences, R-hat ≤1.01, bulk/tail ESS ≥100, maximum Pareto-k ≤0.70 and no LOO warning).
3. Adult exact sampling diagnostic pass in **all five folds of both models** (10 fits): 0 divergences, finite max R-hat ≤1.01, finite bulk and tail ESS ≥100. Exact LOO has no Pareto-k threshold: no importance-sampling approximation is used.

The comparison stores both nominal shared support and the method-specific gate separately. All candidates (including diagnostics-qualified or unqualified) remain visible. The historical adult PSIS Pareto-k is retained only as a baseline sensitivity diagnostic, not as an exact-refit score. High chain-specific predictive log-density variation should be investigated even with satisfactory parameter diagnostics; a gate pass is not proof of perfectly estimated predictive density.

The shared-candidate ordering retains the original descriptive arithmetic mean of the two summed ΔELPD values, then minimum ΔELPD, then pathway ID. Since 22 versus 5 patients can affect summed ELPD, the table also reports each cohort's per-patient ΔELPD and a mean of those per-patient values. Neither ranking is an additional statistical test.

## 6. Generate updated Figures 5 and 6

```bash
python "$EXT/32b_figure5_exact_LOO_stress_test.py"
python "$EXT/33b_figure6_exact_LOO_pathway_prioritization.py"
```

The original Figure 5 source was not available in the conversation, so these are replacement plot generators, not pixel-identical edits of the old layouts. Both save PDF, SVG and PNG files to the separate directory `figures/exact_loo_validation/`. They validate the 27b output hashes before plotting. All counts, labels, ranks and diagnostic categories derive from the new data.

**Revised Figure 5** — common model design; nominal classes; adult PSIS vs exact ΔELPD; cross-cohort rank scatter; adult rank shifts; method-specific diagnostic gates.

**Revised Figure 6** — all-pathway screening; ranked shared candidates; cross-cohort ΔELPD; observed NF-κB evidence card. If there are zero shared candidates, the plot reports that outcome. If NF-κB is not in the shared set, its card states that fact, rather than asserting prioritization.

Compare these with the existing Figures 5 and 6 before choosing what belongs in the main manuscript versus supplementary robustness results. Figures 1–4 and the corrected native results do not need numerical reruns for this adult exact prediction check.

## 7. Exact predictive calculation

For patient i, pathway p, model M, conditional on baseline x0, its elapsed months and its previously estimated transition measurement variance v_i, sample model parameters from the posterior trained on the other four patients. For posterior draw s:

- Brownian mean = x0 + beta_s dt; variance = sigma_s² dt + v_i.
- OU mean = mu_s + (x0 - mu_s) exp(-theta_s dt); variance = sigma_s² (1 - exp(-2 theta_s dt))/(2 theta_s) + v_i.
- The variance floor is identical to the existing model engine (1e-10).

The held-out log predictive density is log[(1/S) sum_s NormalPDF(x1 | mean_s, variance_s)]. Calculate by logsumexp - log(S), never averaging log densities. The held-out follow-up response x1 is evaluated only after training the posterior. ELPD_M is the sum of the five held-out log predictive densities. For paired differences d_i = LPD_OU,i - LPD_Brownian,i, ΔELPD = sum_i d_i; paired SE = sqrt(5 × sample variance(d_i), ddof=1).

These are exact leave-one-patient-out **refits**, with Monte Carlo integration over posterior draws. The diagnosis reference, original pathway scores, pairing, and measurement-variance estimates are fixed across folds, including the held-out patient's baseline and observed measurement variance. Thus this is conditional predictive assessment in an existing state representation, not prospective patient prediction or a fully nested recalibration of upstream preprocessing. The adult endpoints are treatment-associated follow-ups, not documented relapses. Five held-out patients imply sparse and potentially unstable uncertainty estimates; the nominal one-SE rule is descriptive, not a formal significance test.

## 8. Next validation and manuscript updates

After the run, review the following before changing the claims:
- Complete exact run config; 590 fold records, 295 paired patient predictions, 59 pathway results.
- Adult PSIS-versus-exact differences/rank shifts and diagnostic failures.
- For NF-κB, report adult exact ΔELPD and paired SE, number of held-out patients showing positive OU support, and number of all ten refits passing convergence. Compare pediatric PSIS support separately.
- Revised shared count and method-qualified shared count, and global cross-cohort rank comparison.
- If any pediatric PSIS estimate is still unreliable, consider exact held-out refits of problematic pediatric observations as an additional method-matched sensitivity step, with no posthoc selection to achieve a desired biological result.

The original 42 both-positive, 11 shared nominal, and 2 strictly supported PSIS candidates are historical results, not assumptions for the exact validation.

## 9. Testing status

The included tests compare both conditional likelihood formulas with independent SciPy Normal densities, verify the log-mean-exp integration, validate the 590-fit and 295-pair structure, reject duplicates, missing folds and held-out training leakage, and test the comparison/figure generation with **synthetic mock posterior summaries**. They do not fit actual PyMC models or access clinical data.

Optional rerun of tests:

```bash
python "$EXT/tests/test_exact_loo.py" --engine "$ENGINE"
```
