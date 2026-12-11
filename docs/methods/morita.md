# Morita information matching

Implementation: [method entry and fixed-design logistic curvature](../../priorlens/methods/curvature.py);
[conjugate, NIG and Eight Schools presets](../../priorlens/methods/morita_presets.py).

Morita weakens the informative prior to an epsilon prior and matches its
candidate posterior information to the original prior information.

| Preset | Information | Model / target |
|---|---|---|
| morita_2008_conjugate_1d_v2 | Analytic expected curvature | Normal-known, Gamma/Poisson, Beta/Binomial; affine scalar target |
| morita_nig_joint_trace_project_v2 | Joint trace curvature | NIG joint natural/log-variance coordinates |
| morita_curvature_v2 | Numerical log-density curvature | Density-supported target and explicit epsilon_prior |
| morita_2012_case2_schools_mc_v2 | Expected determinant of posterior precision | Schools population targets, lognormal tau, optimized backend |

The table uses **manifest preset names**. In the compact interface the public key is `curvature`. For a general Stan model the caller supplies the weak prior explicitly; the compact Eight Schools model does not implicitly select the Case 2 manifest preset.

## Conjugate entries

For variance inflation c=epsilon_c>1, scalar results are:

- Normal: sigma²/s0²*(1-1/c).
- Gamma/Poisson: rate b*(1-1/c).
- Beta/Binomial with L trials per row: (a+b)*(1-1/c)/L.

In the public Python/YAML interface, built-in curvature presets default to
`epsilon_c=10000` (CLI: `--epsilon-c`). Figure 1 uses `5e6`: this is the
ratio of weak to target Gaussian variances, not the weak variance itself.
Figure 3(b) uses `1e6`: divide both Gamma shape and rate by this factor.
For Lupus the weak Student-t scales are the target scales times sqrt(c),
with the same degrees of freedom. The resolved factor is saved in
`settings.json` under `curvature.epsilon_c`. Custom adapters instead supply
`epsilon_prior` explicitly.

These entries are analytic. The NIG project entry uses the implemented trace
formula and canonical variance-inflated epsilon construction, requiring kappa>2.
Its definition uses the trace directly, with the project convention for degrees
of freedom.

## Schools Case2

Match det(Cov_pi(Z)^-1) to E_Y[det(Cov_epsilon(Z|Y_m)^-1)].
Generate new school summaries, draw s from the empirical design, and fix the
generating hyperparameters at prior means in the declared coordinates.
Nested prefixes couple candidate m values.

morita_design: new_schools_empirical_s counts new schools.
prior_predictive_reps sets the Monte Carlo budget for this fixed-hypermean law.
The lognormal tau prior supplies the required prior covariance; the target is
a scalar or joint population hyperparameter.

## Selection

Versioned entries interpolate the information curve at a crossing and report
the discrete epss_grid as well. With no crossing, they return the grid argmin
and match_bracketed=false. epsilon_c and numerical budgets are explicit controls.

The hierarchical example is configs/morita_schools_smoke.yaml.

## Custom models in the public epss interface

Run `priorlens epss --config examples/easy/regression/curvature.yaml`.
The [example configuration](../../examples/easy/regression/curvature.yaml)
uses the [two-coefficient regression adapter](../../examples/custom_2d/adapter.py).
Use `target: beta1` for slope-block curvature, or `target: [beta0, beta1]`
for whole-vector curvature. The former is **not** the curvature of a marginal
posterior density. These are the whole-vector and block constructions of
[Morita et al. (2008), Section 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3081791/),
respectively Algorithm 1 for the whole vector and one block of Algorithm 2
for a subvector. Run once per block of a partition. The public interface
accepts any nonempty block of distinct natural coordinates (optionally scaled);
nuisance coordinates remain in the model.

Specify a proper `interest` and a proper, weak `epsilon_prior` with the
same finite full mean. For a location sweep, `epsilon_field: loc.1`, for
example, moves that field of the weak prior along with the target. The
package checks the means, but cannot certify that the weak prior preserves
correlations or is suitably diffuse: those are modeling decisions. No
automatic degrees-of-freedom adjustment is made. The built-ins retain their
registered conventions, including the fixed-df scale inflation for Lupus.

A trusted Python adapter provides `name, variables, dimension, unit`,
`validate_data, validate_prior` and the following operations in the **natural**
parameter coordinates (in `variables` order):

| Adapter operation | What to return |
|---|---|
| `prior_mean(prior)`, `draw_prior(prior,rng)` | Full mean and one joint prior draw; no derivatives needed. |
| `logprior(theta,prior)`, `loglik(theta,data)` | One scalar per row of a 2D parameter array. Log densities may omit parameter-independent constants; log likelihood is for the whole hypothetical dataset. |
| `curvature_design_fields` | Names of pre-outcome fields passed to the generator, e.g. `("x",)` or `()`. Observed responses are never passed. |
| `simulate(theta,count,rng,design)`, `subset(data,indices)` | Generate a hypothetical sequence and extract prefixes. Its first m units must follow the intended size-m design. |

Each replication draws a parameter vector **from the target prior**, then
generates a maximum-length sequence. At the fixed **target prior mean**,
PriorLens computes negative diagonal second derivatives of the target and
weak log priors, and of the log likelihood on each candidate prefix.
It sums the selected diagonal entries and compares target information to
weak-prior information plus **mean likelihood information**. It does not
average EPSS estimates from individual replications. No posterior
normalizing constant, MCMC or IS is needed. The Stan file documents the model;
this route executes the adapter's densities, not the Stan file.

The derivative engine uses central differences at two spacings and Richardson
extrapolation (numerical differentiation, not Stan autodiff). It supports
affine coordinate scales; smooth log densities and an interior evaluation
point are required. `curvature_step` overrides the outer spacing in natural
units (scalar or one per full parameter). For difficult models rerun at
another step size and increase `reps`. Each cell in
`frame.attrs["settings"]["curvature"]["cells"]` (or saved `settings.json`)
includes the observed candidate grid, information, MC standard error of the
mean information, loss, and discrete selection. A false `match_bracketed`
indicates that interpolation found no crossing; the grid is not extrapolated.

### Stan without a Python adapter

Supply `epsilon_prior` explicitly as a hyperparameter mapping or a JSON/YAML
file (relative to the run YAML). It is not the posterior-matching baseline.
Declare `stan_prior_mean_field`: the field in both prior inputs containing
their exact full mean in the order of the natural Stan parameters (e.g.
`prior_loc` for independent Normals). A location parameter is not
automatically a mean. For a sweep, move the matching `epsilon_field` too.
The check compares the declared means; it does not derive them from the Stan
program or certify propriety. Include `y_rep` for prior-predictive simulation.

For a block J the information is the trace of the J,J block of the negative
log-density Hessian, evaluated at the **full target-prior mean**, with
nuisance coordinates fixed there. This is not curvature of a marginalized
posterior, nor a Schur complement. Fixing nuisance coordinates applies to
**derivatives only**: predictive draws include all nuisance parameters.
The Stan route samples the proper target prior at N=0 using the chosen
backend (checked IS by default, or CmdStan NUTS),
and obtains log likelihood as the difference of the nonempty and empty
Stan kernels at the same natural parameter and prior. It requires a
fixed-dimensional model, a genuine prior-only empty-data kernel, smooth
interior coordinates, and a likelihood independent of the prior settings.
No experimental patient outcomes enter the information calculation.
The generic advanced-manifest subvector entry likewise requires the
block-curvature model hooks; if unavailable it errors rather than using
a marginal density in place of the joint block. Named paper presets keep
their original definitions.
