# Scientific description

PriorLens compares a baseline prior b and a prior of interest pi through
Z=T(theta). Targets are scalar marginals or explicitly named joint coordinates.
Marginalization integrates the remaining model parameters.

The public `epss` entry offers six curated matching methods; see the
[quick start](README.md). Advanced workflows use the same package.

The Stan-only posterior entry takes a Stan model, JSON observations and YAML
prior/target settings. It evaluates the baseline and informative prior grid
through NUTS or Stan-based IS. The [Stan guide](docs/stan_posterior.md) demonstrates this workflow with
the Lupus logistic model. EPSS workflows additionally specify the following
data-generation and matching components.

An EPSS configuration consists of the prior pair, target coordinates,
pseudo-data law, candidate sizes, discrepancy, aggregation and tie rule.

| Family | Compared objects | Aggregation |
|---|---|---|
| Reimherr | Informative risk at N vs baseline risk at N+m | Reduce risk, then select m |
| Wiesenfarth | Baseline risk at N vs informative risk at N-m | Reduce risk, then select m |
| Jones | Observed posterior vs opposite-prior augmented posterior | Select signed m per path, then average |
| CP | Reciprocal posterior-region probabilities | Select signed m per path, then average |
| Lin | Fixed baseline observed posterior vs informative fresh-data posterior | Default: select per path, then average; optionally average KL first |
| Clarke | Baseline candidate posterior vs informative prior | Minimize over candidate data and sizes |
| Morita | Informative-prior information vs epsilon-posterior information | Construct and match an information curve |

R/W compose bootstrap or plug-in likelihood with posterior-MSE,
squared-mean-error or variance losses. Their mean and median versions reduce
the same raw-risk bank. Jones uses scalar W2 and joint sliced W2. CP offers
central, PDF-HDR and KDE-HDR regions. Lin uses full posterior KL.

Use the [public API](README.md) for compact results and optional path evidence. Advanced research presets use a separate manifest format. The [case guide](docs/cases.md) describes the three observed examples.
