# Bring your own model

For posterior computation, start with the [Stan-only Lupus example](stan_posterior.md):
write the model once in Stan and supply JSON observations plus YAML prior/target
settings. Both NUTS and IS use that Stan definition. No Python adapter is needed.

For an independent-row Stan regression, start with the [adapter-free compact
EPSS interface](#compact-stan-experiments-without-a-python-adapter). The advanced
manifest and custom resampling designs below use an explicit adapter.

A model adapter connects the likelihood, priors, data operations and response
generator to PriorLens. The Stan source supplies the corresponding NUTS model.
Adapters are executable Python modules.

## 1. Prepare data

Supply aligned y, design columns and unique row IDs. Standardize/encode the
design before calculation and retain its transformation metadata. Define the
EPSS unit through row operations; expand frequency counts when the unit is an
individual. Grouped data use a corresponding grouped resampling protocol.

## 2. Custom 1D example

```bash
priorlens validate --spec examples/custom_1d/importance.yaml
priorlens run --spec examples/custom_1d/importance.yaml --output results/custom1
```

The model is Normal(mu,known_sigma) with a Normal prior. The example uses generic
IS, and its analytic posterior serves as a test reference. adapter.py and
model.stan implement the same likelihood/prior parameterization.

## 3. Custom 2D example

```bash
priorlens run --spec examples/custom_2d/importance.yaml --output results/custom2
priorlens risk-summary --spec examples/custom_2d/importance.yaml --output results/custom2_risk
```

This is Gaussian regression with independent Normal coefficient priors.
The adapter implements row subsets/appends, empirical-x response generation
and vectorized density evaluation. Targets are the joint coefficients and
both marginals. Tests compare IS moments with the matrix-form Gaussian posterior.

## 4. NUTS

After installing CmdStan:

```bash
priorlens run --spec examples/custom_1d/nuts.yaml --output results/custom1_nuts
priorlens run --spec examples/custom_2d/nuts.yaml --output results/custom2_nuts
```

These examples use CP at m=0 with one bootstrap path and four chains.
For paired backend comparisons, keep data, priors, target coordinates, paths
and seeds fixed while changing inference settings.

## 5. Adapter interface

| Members | Responsibility |
|---|---|
| name, variables, dimension, unit | Model identity, parameter order and EPSS unit |
| validate_data; validate_prior/validate_target | Shapes, support, metadata and target checks |
| subset(data,indices,auxiliary), append(data,new) | Row operations with aligned IDs/design |
| simulate(theta,count,rng,design) | Fresh responses at a fixed natural-parameter vector |
| loglik(theta,data), logprior(theta,prior) | Vectorized natural-coordinate densities |
| logkernel(z,data,prior) | Unconstrained-coordinate kernel with Jacobian |
| to_unconstrained, from_unconstrained | Parameter-coordinate transforms |
| stan_data, stan_draws, stan_parameters | Stan payload, parameter extraction and diagnostics |
| check_target_moments | Required moment-existence checks |
| check_posterior_admissibility | Candidate-posterior propriety checks |
| sampling_signature or options | Settings affecting pseudo-data generation |
| optimized (optional) | Registered model-specific posterior provider |

The loader uses the Stan declarations for both IS and NUTS adapters; compilation
occurs when the general backend is selected. Put extra source dependencies in
model.extra_files and provide complete Stan include dependencies.

simulate receives one natural-parameter vector in variables order. The selected
method supplies that parameter from a plug-in value or a posterior/prior draw;
the generator draws responses conditional on it.

## 6. Configure and run

### Custom whole-path rejection

For the compact `epss` interface, put a deterministic check on your adapter
class, **not** a resampling loop. For example, these checks apply to a Gaussian
model with unknown mean and variance and the reference density
`1/sigma²` (not to a Gaussian model with known variance):

```python
from priorlens import InadmissiblePosterior

# Methods on your adapter:
def check_candidate_size(self, count, prior):       # optional static preflight
    if prior["family"] == "jeffreys" and count < 2:
        raise InadmissiblePosterior("This reference posterior needs at least two rows")

def check_posterior_admissibility(self, data, prior):
    y = data["y"]
    if prior["family"] == "jeffreys" and len(set(y)) < 2:
        raise InadmissiblePosterior("Need two distinct observed values")
    # Return None on success. Implement the criteria for all priors you support.
```

Select `invalid_path_policy: redraw_whole_path` and optionally
`max_path_redraws: 100` in the job YAML. Only an `InadmissiblePosterior`
from the subset check triggers replacement. An exception from size preflight,
a failure fitting a posterior, or an undefined/uncertified moment stops the
job. For R/W you still supply the separate `check_target_moments` hook.
To allow empty subsets explicitly set `supports_empty_data = True` **only
if** subsetting, posterior evaluation and the checks work at zero observations.
Use aligned rows and avoid mutable state or RNG inside the check. Both arms
and all prior locations share the accepted bank. Without an adapter a bare
Stan file cannot opt into redraw. These compact-entry settings do not change
the schema of the advanced manifest runner.

Choose targets and transformations, method presets, prior locations, candidate
meanings and explicit budgets. Validate the specification, run it into a new
output directory, then inspect selected.csv and the per-task diagnostics.

R/W uses certified target moments; Jones uses quantiles or weighted samples;
PDF-HDR uses a density in the target coordinates. Clarke additionally uses the
informative prior; Morita specifies an epsilon-information construction.
Lin's registered generators cover the built-ins listed in [models](models.md).

For hierarchical models, collapsed local effects provide a common parameter
space across candidate sizes. Other designs can implement a model-specific
posterior interface.
## Compact Stan experiments without a Python adapter

From the package checkout:

```python
from priorlens import epss
cfg = "examples/easy/regression/stan.yaml"
epss(config=cfg, method="lin", lin_estimator="knn")
epss(config=cfg, method="wasserstein", stan_finite_moments=2)
epss(config=cfg, method="clarke", clarke_estimator="knn", candidates=[1, 2])
epss(config=cfg, method="curvature", candidates=[0, 1, 2],
     epsilon_prior={"prior_loc": [0,1], "prior_sd": [200,100]},
     stan_prior_mean_field="prior_loc")
```

By default the compact interface compiles via BridgeStan and fits by IS.
With `stan_backend="nuts"` it compiles once for CmdStan NUTS and reuses the
executable for all candidate fits. A coverage-only call does not need
BridgeStan in that mode. Other calls also compile the BridgeStan library once
for parameter metadata, predictive draws or curvature, **not** for IS fits.
See the [example with NUTS budgets](../examples/easy/regression/joint3_nuts.yaml).
The defaults
are `row_fields: [y,x]` if x is present, otherwise `[y]`. Name **every**
other aligned field explicitly (e.g. `[y, age, dose]`); other inputs such
as fixed hyperparameters are not subsetted. For predictions one row index
is drawn with replacement per new unit and applied to all predictors.
It is **not** a bootstrap of observed responses. The example Stan file contains:

```stan
generated quantities {
  vector[N] y_rep;
  for (i in 1:N)
    y_rep[i] = normal_rng(beta[1] + beta[2] * x[i], sigma);
}
```

Use `stan_response` for a different generated vector/array name. The
generator must draw fresh scalar responses conditional on the supplied
parameter and design, **not read y**. The data block receives a dummy y
(default zero; `stan_response_placeholder` can specify a legal value).
Keep preprocessing fixed. Lin draws the full parameter from the baseline
posterior; Jones uses the target posterior; Morita draws it from the target
prior. An observed-row bootstrap or deletion, and Clarke enumeration, do
not require a generator. This contract does not infer an RNG from an
arbitrary log likelihood, a cluster resampling unit, time-series order, or a
changing-dimensional latent vector. Use an explicit adapter for other designs.

For Jones or moment matching, `stan_finite_moments: 2` is the user's
mathematical assertion for the compared targets on **all** candidate data;
use 1 only for a rule requiring first moments alone. Neither IS weight diagnostics nor NUTS chain diagnostics certify these assumptions or posterior propriety. General Morita and Clarke
require a model permitting N=0 whose empty-data kernel really is the
proper target prior. Morita additionally needs an explicit proper weak
prior and its common mean; see [block curvature](methods/morita.md).
