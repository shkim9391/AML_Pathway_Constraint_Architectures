# Model specification

## Scope and interpretation

This study uses pathway-specific stochastic models to characterize longitudinal AML pathway states. The core comparison is between Brownian dynamics and mean-reverting Ornstein–Uhlenbeck (OU) dynamics. Constraint is defined here in a **dynamical** sense, not as classical population-genetic purifying selection.

This document specifies the mathematical baseline and the reported analytical structure. Exact likelihood variants, priors, inference settings, ranking formulas, and diagnostic thresholds must be confirmed in the versioned manuscript-generating scripts and run configurations. Do not infer an implementation detail from the baseline equations alone.

## Pathway-state representation

For patient $i$ at observation time $t$,

$$
\mathbf{x}_i(t)=[x_{i1}(t),\ldots,x_{iP}(t)],\qquad P=59.
$$

Each coordinate summarizes a pathway score in the selected malignant-cell sample. Consecutive eligible observations construct a transition with initial pathway score $x_p(t)$, final pathway score $x_p(t+\Delta t)$, and elapsed interval $\Delta t>0$.

Joint PCA is used for visualization. If displacement is calculated in standardized full pathway space, the Euclidean definition is

$$
D_{i,j}=\left\|\mathbf{x}_i(t_{j+1})-\mathbf{x}_i(t_j)\right\|_2.
$$

Record the exact gene-set scoring method, cell aggregation statistic, gene-coverage threshold, missing-data treatment and standardization reference separately for the native and harmonized pipelines.

## Brownian reference model

The drift-free Brownian baseline is

$$
dX_t=\sigma\,dW_t,\qquad \sigma>0,
$$

where $W_t$ is a standard Wiener process. Its exact transition law (the second normal-distribution argument is variance) is

$$
X_{t+\Delta t}\mid X_t \sim \mathcal{N}(X_t,\sigma^2\Delta t).
$$

If a fitted model includes constant drift $b$, its transition mean instead becomes $X_t+b\Delta t$. Measurement-variance terms may also be present. These extensions must be documented when used; the drift-free expression is the conceptual baseline, not necessarily the precise likelihood in every native or reduced script.

## Ornstein–Uhlenbeck reference model

The constant-equilibrium OU baseline is

$$
dX_t=\theta(\mu-X_t)\,dt+\sigma\,dW_t,
\qquad \theta>0,\quad \sigma>0.
$$

Here $\mu$ is the equilibrium state, $\theta$ the restoring rate and $\sigma$ the diffusion scale. Conditional on the initial state, the exact transition law is

$$
X_{t+\Delta t}\mid X_t
\sim \mathcal{N}\left(
\mu+(X_t-\mu)e^{-\theta\Delta t},
\frac{\sigma^2}{2\theta}(1-e^{-2\theta\Delta t})
\right).
$$

The formula is for a constant equilibrium and diffusion scale over each transition. Native formulations may include covariate-dependent or patient-specific equilibrium states, partial pooling, or observation variance. For the implementation, distinguish latent process variance from any observation or measurement-variance term; verify whether the same variance and covariate assumptions are included in the competing models.

For fixed finite $\mu$, the conditional OU transition approaches the drift-free Brownian baseline as $\theta\to 0^+$.

## Return half-life

$$
t_{1/2}=\frac{\ln 2}{\theta}.
$$

The half-life is the model-derived time required for the expected deviation from a fixed equilibrium to halve. Its unit is determined by the time unit used for $\Delta t$; it is not a directly measured biological recovery time. Report uncertainty or sensitivity where available.

## Native versus harmonized models

| Analysis | Model branch | Principal script |
| --- | --- | --- |
| Native adult AML | Native adult longitudinal OU/Brownian formulation | `adult_AML/15_fit_GSE116256_OU_vs_Brownian.py` |
| Native pediatric AML | Selected reduced OU/Brownian formulation | `pediatric_AML/20_fit_GSE235063_reduced_OU_vs_Brownian.py` |
| Harmonized adult AML | Reduced OU/Brownian formulation on selected diagnosis–follow-up pairs | `harmonized/26_fit_GSE116256_reduced_OU_vs_Brownian.py` |
| Harmonized pediatric AML | Selected pediatric reduced-model outputs used as the comparison reference | Step 20 output, compared in Step 27 |

The native adult model and reduced pediatric model need not have identical structures. Formal harmonization reduces analytical asymmetry but does not eliminate differences in sample size, disease stage, treatment exposure or other cohort properties. The recorded adult harmonized support threshold is ≥10 malignant cells and the pediatric reference threshold is ≥20; document this explicitly unless a different final run configuration is verified.

## Predictive model comparison

The study compares models with expected log predictive density (ELPD), using leave-one-out predictive evaluation (PSIS-LOO in the recorded Bayesian workflow).

$$
\Delta\mathrm{ELPD}_p=\mathrm{ELPD}_{\mathrm{OU},p}
-\mathrm{ELPD}_{\mathrm{Brownian},p}.
$$

A positive value favors OU under the specified comparison. Magnitude must be interpreted alongside the corresponding uncertainty, data support and diagnostics. It is not a p-value and does not establish that an inferred restoring process is causal.

Confirm the actual leave-one-out unit (e.g., transition versus whole patient) and treatment of repeated transitions within patients. Pointwise PSIS diagnostic reliability, including the implemented Pareto-$k$ criteria where applicable, must accompany the model comparison. LOO based on transitions should not be described as held-out-patient prediction unless patients were actually held out.

## Constraint spectra and architecture

A **constraint spectrum** is the pathway ordering based on the implemented restoring-strength and predictive-support measures. A **constraint architecture** is the relative organization of pathway-specific dynamical constraints across a cohort.

The restoring rate and ΔELPD have different meanings: $\theta$ is a conditional OU parameter, whereas ΔELPD is comparative predictive evidence. Verify the exact ranking formula and native class definitions in Steps 15, 16, 20, 21 and 22 before assigning numerical cutoffs in the manuscript.

For the 59 matched pathways, Spearman rank correlation summarizes cross-cohort concordance. Differences in ΔELPD are descriptive because total ELPD depends on the number of evaluated observations and their predictive difficulty; a larger total difference is not automatically a larger biological effect. The manuscript should distinguish rank-based comparison, absolute predictive differences, diagnostic reliability, and cohort/sample-size limitations.

## Systematic candidate screening

The manuscript-reported harmonized screen proceeds as follows:

1. Evaluate all 59 shared pathways.
2. Retain pathways with positive ΔELPD in both cohort analyses (43 reported).
3. Apply the implemented shared-support rules (13 reported).
4. Evaluate strict diagnostic criteria (2 reported passes).

Among shared candidates, the manuscript uses cross-cohort mean ΔELPD for descriptive ranking:

$$
\overline{\Delta\mathrm{ELPD}}_p=
\frac{\Delta\mathrm{ELPD}_{p,\mathrm{pediatric}}+
\Delta\mathrm{ELPD}_{p,\mathrm{adult}}}{2}.
$$

This is not a new independent statistical test. The candidate ordering may depend on the unequal numbers of observations in the cohorts. The exact inclusion thresholds and strict diagnostic definition must be recovered from Step 27, the relevant output tables and the Figure 6 script, rather than inferred from the reported counts.

The manuscript reports NF-κB signaling as rank 1 among the 13 shared candidates, with ΔELPD of 13.41 (pediatric) and 2.77 (adult), cohort-specific ranks of 1 and 7, and a strict diagnostic pass. These values are reference checks for the manuscript-generating output, not hard-coded criteria for screening.

## Implementation record required for release

For each model branch, archive the actual run configuration and document:

- cohort/compartment, minimum malignant-cell count, eligible patients/samples/transitions and elapsed-time unit;
- pathway scores, scaling and measurement-variance construction;
- exact Brownian and OU means/variances, drift, equilibrium structure and pooling;
- prior distributions, parameter transformations, model-fitting engine and software versions;
- sampling chains, draws, tuning, random seeds and convergence diagnostics;
- prediction/LOO unit, uncertainty estimates, Pareto diagnostics and treatment of problematic fits;
- integrated ranks, native class thresholds, shared-support rules and strict diagnostic criteria.

These are release-verification requirements, not additional claims about settings not yet checked.
