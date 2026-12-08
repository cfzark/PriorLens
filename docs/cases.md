# Observed-data examples

From the package checkout, run one small comparison in a fresh output directory:

| Dataset | Parameter matched in the example | Command |
|---|---|---|
| Midge | Mean wing length, μ | `priorlens epss --config examples/easy/realdata/midge.yaml --output results/midge` |
| Eight Schools | Log between-school SD | `priorlens epss --config examples/easy/realdata/schools.yaml --output results/schools` |
| Lupus | Logistic slope | `priorlens epss --config examples/easy/realdata/lupus.yaml --output results/lupus` |

Each YAML selects one prior setting and small candidate grids. Four replications make the examples quick to check; they are not manuscript estimates. The three posterior comparisons are paired subsample coverage, nested bootstrap moment matching and target-predictive Wasserstein augmentation. The Lupus example also reports pre-data curvature.

- **Midge:** Nine wing lengths in mm. The target prior is μ|v ~ Normal(μ₀,v), v ~ IG(0.5,0.005); the baseline is proportional to 1/v. The example uses μ₀=1.9. In the expanded Section 5.2 campaign the full grids were −3 through 20 for the moment offset, 0 through 20 for augmentation and 0 through 7 for deletion (both signs). The example instead uses sparse grids. A repeated measurement can leave zero residual variation; the configured whole-path rule rejects such an inadmissible path, not just one candidate.
- **Eight Schools:** Each of the eight rows contains an effect estimate and its standard error. Both priors use μ ~ Normal(0,25²); the half-t₄ prior scale on τ is 6 versus 25. One EPSS unit is one school.
- **Lupus:** The 55 patient rows include 18 positive responses. Both priors use a t₇ intercept with location 0 and scale 10; slope scales are 2.5 and 1000. The target slope location here is 3. The example uses the observed predictor design and the compact Lupus moment default (median risk).

## Which figure am I making?

For a new package run, plot its `epss.csv` using `plotting/plot_epss.py`. For the paper, use the figures actually included by `PRIOR_NEW/draft_IMS.tex` in the full project; the small example configs are not substitutes for the production inputs.

From the package directory within the full paper checkout, use
`python plotting/reproduce_section5.py --project-root .. --output figures/section5`
to render the five main Section 5 comparison PDFs from the saved numerical inputs.
It checks the cited assets against the archived recipe before plotting and never writes to the manuscript. A standalone package checkout does not contain those production inputs.

The [three observed JSON files](../data/README.md) are inputs, not saved EPSS estimates.
