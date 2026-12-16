"""Finite population-law enumeration, independent of the random ticket sampler."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import factorial, log

from .model import FiniteModel, positive_integer


class EnumerationLimit(ValueError):
    """Enumeration exceeded its declared scope; no partial law is returned."""


def _compositions(n, k):
    if k == 1:
        yield (n,)
    else:
        for first in range(n + 1):
            for rest in _compositions(n - first, k - 1):
                yield (first,) + rest


def multinomial_law(probabilities, n):
    """Yield count vectors and their rational multinomial masses (tiny cases)."""
    positive_integer(n, "particle count for enumeration", 6)
    probabilities = tuple(probabilities)
    if any(type(p) not in (int, Fraction) for p in probabilities):
        raise ValueError("categorical probabilities must be exact rationals")
    probabilities = tuple(Fraction(p) for p in probabilities)
    if not probabilities or any(p < 0 for p in probabilities) or sum(probabilities) != 1:
        raise ValueError("invalid categorical probabilities")
    for counts in _compositions(n, len(probabilities)):
        coefficient = factorial(n)
        for count in counts:
            coefficient //= factorial(count)
        mass = Fraction(coefficient)
        for p, count in zip(probabilities, counts):
            mass *= p**count
        if mass:
            yield counts, mass


@dataclass(frozen=True)
class Outcome:
    probability: Fraction
    evidence: Fraction
    filtering: tuple[Fraction, ...] | None


@dataclass(frozen=True)
class ParticleLaw:
    outcomes: tuple[Outcome, ...]
    peak_states: int


def exact_law(model, particles, *, method="bootstrap", max_states=20_000):
    """Enumerate the joint law of evidence and the terminal filtering estimate.

    At most 3 states, 6 observations and 6 particles; merge equal posterior /
    evidence pairs. Zero-evidence outcomes are absorbing and remain in the law.
    """
    if not isinstance(model, FiniteModel):
        raise ValueError("model must be a FiniteModel")
    positive_integer(particles, "particle count for enumeration", 6)
    positive_integer(max_states, "max_states", 100_000)
    if len(model.initial) > 3 or len(model.likelihoods) > 6:
        raise EnumerationLimit("exact law supports at most 3 states and 6 observations")
    if method not in ("bootstrap", "adapted"):
        raise ValueError("unknown method")
    states = {(model.initial, Fraction(1)): Fraction(1)}
    peak = 1
    k = len(model.initial)
    for t, likelihood in enumerate(model.likelihoods):
        next_states = defaultdict(Fraction)
        for (eta, z), probability in states.items():
            if z == 0:
                next_states[(None, Fraction(0))] += probability
                continue
            prediction = list(eta) if t == 0 else [
                sum(eta[i] * model.transition[i][j] for i in range(k)) for j in range(k)
            ]
            if method == "adapted":
                weighted = [p * g for p, g in zip(prediction, likelihood)]
                normalizer = sum(weighted)
                if normalizer == 0:
                    next_states[(None, Fraction(0))] += probability
                    continue
                proposal = [w / normalizer for w in weighted]
            else:
                proposal = prediction
            for counts, count_probability in multinomial_law(proposal, particles):
                if method == "bootstrap":
                    weighted = [c * g for c, g in zip(counts, likelihood)]
                    total_weight = sum(weighted)
                    z_new = z * total_weight / particles
                    eta_new = tuple(w / total_weight for w in weighted) if total_weight else None
                else:
                    z_new = z * normalizer
                    eta_new = tuple(Fraction(c, particles) for c in counts)
                next_states[(eta_new, z_new)] += probability * count_probability
                if len(next_states) > max_states:
                    raise EnumerationLimit("joint population law exceeds max_states")
        # Also check branches that went directly to the absorbing zero state.
        if len(next_states) > max_states:
            raise EnumerationLimit("joint population law exceeds max_states")
        states = dict(next_states)
        peak = max(peak, len(states))
    outcomes = tuple(Outcome(p, z, eta) for (eta, z), p in sorted(
        states.items(), key=lambda item: (item[0][1], item[0][0] or ())
    ))
    return ParticleLaw(outcomes, peak)


def log_fraction(value):
    """Floating display of an exact rational log; zero maps to minus infinity."""
    if value < 0:
        raise ValueError("log input must be nonnegative")
    return log(value.numerator) - log(value.denominator) if value else float("-inf")


def law_moments(law, states):
    """Exact probability-scale moments; log moments are floating display values."""
    positive_integer(states, "number of states", 8)
    mean = sum((o.probability * o.evidence for o in law.outcomes), Fraction(0))
    second = sum((o.probability * o.evidence**2 for o in law.outcomes), Fraction(0))
    extinct = sum((o.probability for o in law.outcomes if not o.evidence), Fraction(0))
    weighted_filter = tuple(sum((o.probability * o.evidence * o.filtering[j]
                                for o in law.outcomes if o.filtering is not None), Fraction(0))
                            for j in range(states))
    survival = 1 - extinct
    conditional_filter = (tuple(sum((o.probability * o.filtering[j] for o in law.outcomes
                                    if o.filtering is not None), Fraction(0)) / survival
                                for j in range(states)) if survival else None)
    return {
        "mass": sum((o.probability for o in law.outcomes), Fraction(0)),
        "mean_evidence": mean, "variance_evidence": second - mean**2,
        "zero_evidence_probability": extinct,
        "mean_evidence_given_survival": mean / survival if survival else None,
        "mean_weighted_filter": weighted_filter,
        "mean_filter_given_survival": conditional_filter,
        "mean_log_evidence": (sum(float(o.probability) * log_fraction(o.evidence) for o in law.outcomes)
                              if not extinct else None),
        "mean_log_is_negative_infinity": bool(extinct),
    }
