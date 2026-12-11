# Reimherr and Wiesenfarth

Implementation: [risk matching and compact reduction](../../priorlens/methods/moment.py), [sampling and reference rules](../../priorlens/matching/risk_components.py), and [signed tie selection](../../priorlens/matching/risk_selection.py). A saved replication is one contribution to a risk estimate, not one signed EPSS estimate.

For target Z=T(theta), reference z*=E_b[Z|X], posterior mean a(D) and
covariance V(D), the available losses are:

| risk | Loss |
|---|---|
| posterior_mse | trace(V(D))+||a(D)-z*||² |
| squared_mean | ||a(D)-z*||² |
| posterior_variance | trace(V(D)) |

Reimherr defaults to bootstrap and posterior_mse, comparing informative risk
at N with baseline risk at N+m. Wiesenfarth defaults to plug-in likelihood and
squared_mean, comparing baseline risk at N with informative risk at N-m.
Both minimize the absolute risk gap after aggregation. On an exact tie,
both select the smallest |m| among exact minimizers. If both signs remain,
report 0 (a split tie, not necessarily a zero-offset optimum).

## One public method, three Poisson configurations

The three cases of the Poisson moment comparison use the same `epss` entry.
Here `counts` is one observed dataset; `alpha0` is a chosen Gamma shape.
The rate is held at 5. The package's default Poisson baseline is flat;
specify Jeffreys explicitly for this figure.

```python
from priorlens import epss

common = dict(data={"y": counts}, model="poisson_gamma", method="moment",
              interest={"family": "gamma", "shape": 15, "rate": 5},
              baseline={"family": "jeffreys"}, baseline_truncation=False,
              field="shape", location=alpha0)
case_I   = epss(**common, reference=3, sampling="likelihood")
case_II  = epss(**common)
case_III = epss(**common, moment_style="wiesenfarth")
```

| Case | Reference | Sampling | Loss | Varying side |
|---|---|---|---|---|
| I | true rate 3 | likelihood at 3 | posterior_mse | baseline, N+m |
| II | baseline posterior mean | bootstrap | posterior_mse | baseline, N+m |
| III | baseline posterior mean | likelihood at that mean | squared_mean | target, N−m |

Each column can be overridden independently of `moment_style`. The other side
stays at N. A positive m means more observations under the baseline in either
convention. All cases use nested prefixes and aggregate risks before selecting
m. For a grid, re-use the same data and seed across prior settings. These are
Monte Carlo computations; the public entry does not analytically integrate
over the pseudo-data law. Inspect `frame.attrs["settings"]["moment"]` or the
saved `settings.json` for the resolved reference, generator, side and loss.

Use `reference="baseline_mean"` (default) or give the numeric reference in
the coordinates being compared. With likelihood sampling, an explicit
reference is also the generating parameter if the target is the complete,
unscaled natural parameter in model order. Otherwise supply `theta_star`
separately: e.g. for a logistic slope reference of 3, `theta_star=[-1, 3]`
generates responses with both an intercept and a slope. If no reference or
generator is supplied, the likelihood generator uses the baseline means of
the natural parameters. Bootstrap sampling resamples observed units with
replacement and takes no `theta_star`.

## Research kernel components

Both presets accept sampling: bootstrap or likelihood. The default
reference_rule: baseline_posterior_mean uses E_b[T(theta)|X].
target_reference explicitly sets z*. theta_star sets the natural parameter
for likelihood generation; its default is E_b[theta|X].

For nonlinear targets, E_b[T(theta)|X] and T(E_b[theta|X]) are distinct
quantities. legacy_plugin supplies the transform-of-plug-in reference.

risk_moments: marginal uses analytic/weighted coordinate moments.
legacy_joint uses the joint Measure calculation.
The default risk_coupling: nested draws one maximum-length sequence per replication
and uses its prefixes for the fixed and candidate risks. Across prior settings
the same bank is used for the same design and generating law. When a NIG
conditional bootstrap is requested, reject the entire sequence if its shortest
required prefix is inadmissible. shared_by_size and independent retain historical
(non-nested) designs. risk_data_seed controls the bank.

## Mean and median

`priorlens run` aggregates mean risk. For both reductions:

```bash
priorlens risk-summary --spec configs/risk_components_smoke.yaml --output results/risk_both
```

The workflow saves each raw loss bank and separately reduces it by mean and
median before matching the fixed/candidate risk curves. Median refers to the
internal risk sample. The command selects the R/W entries from the supplied
specification.

First-moment losses check first moments; variance losses check second moments.
NIG bootstrap can use risk_invalid_policy: redraw_baseline_proper to condition
on a proper baseline posterior.

Focal-school risk uses the marginal theta_j posterior, integrating global
hyperparameters and retaining the original focal observation once.
