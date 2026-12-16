# Finite particle evidence audit

[![Validation](https://github.com/lcx0731/finite-particle-evidence-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/lcx0731/finite-particle-evidence-audit/actions/workflows/ci.yml)

A particle filter can estimate a sequence's probability without bias while its log probability and normalized filtering probabilities remain biased. This project makes those distinctions inspectable by enumerating the complete particle-population law in small finite models, including runs whose evidence estimate is zero.

It contains bootstrap and fully adapted multinomial particle filters, rational probability arithmetic, integer categorical sampling, a joint-law enumerator, and independent latent-path and random-ticket references. The focus is sequential Monte Carlo estimation, failure accounting, and reproducible numerical experiments. All models and likelihood sequences are deterministic synthetic examples, with no real or private data.

![Exact evidence variance, log bias, filtering bias, and the effect of discarding extinct runs](results/audit.png)

## Reproduce

Python 3.11 or newer, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
particle-evidence-demo --output results
```

The command checks 18 exact population laws, compares forward recursion with all 8 and 19,683 latent paths in two examples, runs 2,400 seeded particle filters, and writes `results/metrics.json` and `results/audit.png`. The core uses the standard library; plotting/testing dependencies are pinned in `requirements.txt`. Transitive dependencies are resolved by pip. CI runs tests and the full installed example on Python 3.11 and 3.13. Plot bytes and floating display values may differ across environments.

## Results from the included examples

The positive two-state example has true evidence `5/48` and terminal state-1 probability `3/5`. All eight enumerated positive-case laws reproduce the evidence and unnormalized filtering moments exactly. With two particles:

| Quantity | Bootstrap | Fully adapted |
|---|---:|---:|
| Exact mean evidence | `5/48` | `5/48` |
| Exact relative evidence variance | 0.198125 | 0.02765625 |
| Mean log-evidence error (floating display) | -0.09079016 | -0.01349390 |
| Exact mean estimated probability of state 1 | `2243/4096` | `8271/14000` |
| True probability of state 1 | `3/5` | `3/5` |

The evidence identity holds while the last two rows disagree. The adapted method reduces variance and bias in this constructed example, but does not remove either nonlinear bias.

The separate three-state, nine-step experiment gives these measured summaries from 400 repetitions per configuration. Evidence ratios use the exact forward probability as denominator, so their theoretical expectation is 1. Relative variance is the sample variance of these ratios, not variance divided by the sample mean squared.

| Method | Particles | Mean evidence ratio | Monte Carlo SE of mean | Sample relative variance | Mean log ratio |
|---|---:|---:|---:|---:|---:|
| Bootstrap | 4 | 1.009624 | 0.201345 | 16.216004 | -3.388353 |
| Bootstrap | 16 | 0.955025 | 0.079069 | 2.500771 | -1.347972 |
| Bootstrap | 64 | 1.009822 | 0.037613 | 0.565892 | -0.254618 |
| Adapted | 4 | 1.035358 | 0.069964 | 1.957982 | -0.686097 |
| Adapted | 16 | 1.074534 | 0.035298 | 0.498385 | -0.104450 |
| Adapted | 64 | 1.002638 | 0.015399 | 0.094851 | -0.042395 |

The exact-law identities establish unbiasedness in the tiny examples; proximity of a simulated mean to 1 is not used as a test. The large variation at four bootstrap particles also makes clear why a few runs can be misleading. The standard errors are sample diagnostics, not finite-sample coverage guarantees.

## Finite model and exact target

A model specifies an initial distribution, a time-homogeneous transition matrix, and one likelihood vector for each observed step. Entry `g[t][j]` is the probability of the fixed observation at time `t` given state `j`. A likelihood row need not sum to one across states. Initial and transition rows must sum **exactly** to one.

The exact target is the evidence `Z = P(y[0:T])` and the terminal filtering distribution. Forward recursion multiplies the initial probabilities by the first likelihood, then alternates transitions and likelihood multiplication. Summing its terminal unnormalized vector gives `Z`. A separate reference enumerates complete latent paths and sums their masses by terminal state.

Inputs are integers, `Fraction` objects, or exact strings such as `"1/10"`. Floats and booleans are rejected. Input probabilities lie in `[0,1]` with numerator and denominator at most 64 bits; models support 1–8 states and 1–100 observation steps. There is no automatic normalization or smoothing of zeros.

## Two particle filters

Both filters refresh the whole population at each observation with categorical draws that are independent conditional on the current proposal. State counts are sufficient in this finite setting, so ancestor labels are integrated out: multinomial resampling followed by transition simulation has the same marginal count law as drawing independently from the current empirical predictive mixture. The implementation does not store genealogies or return smoothed paths.

Let `p` be the predictive state distribution derived from the preceding particle approximation, and let `g` be the current likelihood vector. At the first step, `p` is the supplied initial distribution.

| Method | Draw `N` states from | Evidence increment | New filtering estimate |
|---|---|---|---|
| Bootstrap | `p` | `sum_j count[j] * g[j] / N` | Normalize `count[j] * g[j]` |
| Fully adapted | Normalize `p[j] * g[j]` | `sum_j p[j] * g[j]` | `count[j] / N` |

The evidence estimate is the product of the increments. Full adaptation here uses the exactly computable finite predictive likelihood. Its particles are drawn from an approximation based on the preceding empirical distribution, so full adaptation does not make them independent draws from the true filtering distribution at later steps.

Categorical probabilities are converted to integer masses using a common denominator. Sampling uses `random.Random.randrange(total)` and integer CDF edges, avoiding float rounding of small categorical probabilities. Counts, filtering weights, and evidence products use exact rational arithmetic. The statistical unbiasedness statements refer to ideal independent uniform integer tickets; seeded pseudorandom runs are reproducible simulations.

If an increment is zero, the run is marked extinct, its evidence estimate remains zero, and its filtering estimate is `None`. The history ends at that step. An impossible sequence can have true evidence zero, in which case a true conditional posterior is also undefined. A tiny positive rational evidence does not count as extinction, even if converting it to float would underflow.

## What is unbiased, and what is not

For either implemented multinomial scheme, the ideal probability law satisfies

$$E[\widehat Z]=Z,\qquad
E[\widehat Z\,\widehat\eta(j)]=P(y_{0:T},X_T=j).$$

The second expression uses a zero contribution from extinct runs, where the normalized estimate is undefined. The exact-law checks verify both identities using rational arithmetic. They do not imply `E[eta_hat] = eta`: division by a random normalizer changes the expectation.

For strictly positive evidence estimates, Jensen's inequality gives `E[log(Z_hat)] <= log(Z)`. If an estimator has positive probability of being zero, its unconditional expected log is minus infinity. JSON represents that case using `mean_log_evidence: null` and `mean_log_is_negative_infinity: true`, rather than dropping those runs or writing invalid JSON infinity values. Log expectations for positive laws are floating display calculations; probability-scale identities are exact.

### A hand-checkable extinction example

Take two equally likely states with identity transition and one likelihood vector `(0,1)`. The true evidence is `1/2`. In the bootstrap filter, if `K` of the `N` initial particles are in state 1, then `Z_hat = K/N`, with `K ~ Binomial(N,1/2)`.

$$P(\widehat Z=0)=2^{-N},\qquad
E[\widehat Z\mid\widehat Z>0]=\frac{1/2}{1-2^{-N}}.$$

With two particles, averaging all runs gives `1/2`, while averaging surviving runs gives `2/3`. Rejecting zero estimates and rerunning until success produces the same conditional-selection problem. The fully adapted filter avoids extinction in this one-step example and gives evidence `1/2` deterministically.

Adaptation does **not** eliminate extinction in general. Prepend an uninformative likelihood `(1,1)` to that example. With two particles, the later zero likelihood causes extinction with probability `3/8` for bootstrap and `1/4` for the adapted filter. Earlier particles can miss a state needed by a future observation. Both unconditional evidence means remain `1/2`.

## Exact population laws and verification

The enumerator visits count vectors with their multinomial probabilities, propagates the empirical filtering distribution and accumulated evidence, and merges identical pairs. A zero-evidence state is absorbing and retains its probability mass. It supports at most 3 states, 6 observations, and 6 particles, with a default cap of 20,000 joint states. Exceeding the cap raises `EnumerationLimit`; no truncated law is returned. This is deliberately a small-example reference, not a scalable particle-filter replacement.

The 29 tests and example assertions use several independent routes:

- Exact forward recursion versus enumeration of latent paths.
- Multinomial count probabilities versus all ordered categorical draw sequences.
- The complete branching tree of integer random tickets used by the actual executable sampler versus the population-law enumerator, for both methods in a two-step example.
- Exact total mass, evidence means, and unnormalized filtering moments across particle counts, with explicit extinction cases.
- Likelihood-scaling equivariance, deterministic evidence for state-independent likelihoods, seed reproducibility, and tiny positive evidence below float range.

These checks validate the implementation on the stated cases; the mathematical unbiasedness identity supplies the general interpretation within the stated model and resampling assumptions.

## API example

```python
import random
from fractions import Fraction
from particle_evidence import FiniteModel, forward, exact_law, law_moments, run_filter

model = FiniteModel(
    ["1/2", "1/2"],
    [[1, 0], [0, 1]],
    [[0, 1]],
)
run = run_filter(model, 2, method="bootstrap", rng=random.Random(7))
print(run.evidence, run.extinct_at)
moments = law_moments(exact_law(model, 2), states=2)
assert moments["mean_evidence"] == forward(model).evidence == Fraction(1, 2)
assert moments["mean_evidence_given_survival"] == Fraction(2, 3)
```

Simulation supports 1–1024 particles. The model stores immutable copies of probability rows. A `ParticleRun` contains stepwise counts, evidence increments, the terminal estimate, and an explicit extinction time. If adaptation encounters zero predictive likelihood, that step has no sampled count vector. Supply a `random.Random` instance to control reproducibility.

## Experiment scope and limitations

The positive exact-law example has initial distribution `(1/2,1/2)`, transition rows `(3/4,1/4)` and `(1/4,3/4)`, and likelihood vectors `(1/4,3/4)`, `(3/4,1/4)`, `(1/3,2/3)`. Particle counts are 1, 2, 4, and 6 for both methods.

The larger Monte Carlo example has three initially equally likely states, transition probability `0.9` to remain and `0.05` to each other state, and nine likelihood vectors favoring states `0,0,0,1,1,1,2,2,2`. A favored state's likelihood is `0.8`, others `0.1`. It uses 400 repetitions per method and particle count (4, 16, 64). The seed rule and all parameters are saved in JSON. Sample means and standard errors describe these repetitions; they are not exact-law identities or claims about other datasets. The strictly positive likelihoods make extinction impossible in this particular experiment.

The implementation is intended for transparent small finite problems. Exact forward inference is simpler and usually preferable when the finite transition matrix is available at this size. Rational arithmetic and ticket construction are slower than typical floating-point particle filters. No speed benchmark, general variance ordering between methods, parameter-learning algorithm, continuous-state model, adaptive resampling, or unbiased log/filtering estimator is claimed. Different resampling schemes or retry policies require their own analysis.

| File | Purpose |
|---|---|
| `src/particle_evidence/model.py` | Exact model validation, forward recursion, latent-path reference |
| `src/particle_evidence/filter.py` | Integer categorical sampling and two particle filters |
| `src/particle_evidence/law.py` | Joint population-law enumeration and moments |
| `src/particle_evidence/demo.py` | Synthetic experiment, JSON, and figure |
| `tests/` | Probability laws, executable random branches, and edge cases |

The code and experiments are original implementations of established methods. Background on sequential Monte Carlo and evidence estimation: [Naesseth, Lindsten, and Schön (2019), *Elements of Sequential Monte Carlo*](https://arxiv.org/abs/1903.04797). Auxiliary and fully adapted particle filtering: [Pitt and Shephard (1999), *Filtering via Simulation: Auxiliary Particle Filters*](https://doi.org/10.1080/01621459.1999.10474153). This project makes no claim of a new inference method.

Licensed under the [MIT License](LICENSE).
