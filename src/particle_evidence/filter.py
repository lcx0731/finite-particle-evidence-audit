"""Particle counts with exact categorical tickets and rational evidence products."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
import random

from .model import FiniteModel, positive_integer


def integer_cdf(probabilities):
    """Convert an exact categorical probability vector to integer ticket edges."""
    probabilities = tuple(probabilities)
    if (not probabilities or any(type(p) not in (int, Fraction) or p < 0 for p in probabilities)
            or sum(probabilities) != 1):
        raise ValueError("categorical probabilities must be nonnegative exact rationals summing to one")
    probabilities = tuple(Fraction(p) for p in probabilities)
    total = lcm(*(p.denominator for p in probabilities))
    cumulative, mass = [], 0
    for p in probabilities:
        mass += p.numerator * (total // p.denominator)
        cumulative.append(mass)
    return tuple(cumulative), total


def draw_counts(probabilities, n, rng):
    positive_integer(n, "particle count", 1024)
    if not isinstance(rng, random.Random):
        raise ValueError("rng must be a random.Random instance")
    edges, total = integer_cdf(probabilities)
    counts = [0] * len(edges)
    for _ in range(n):
        counts[bisect_right(edges, rng.randrange(total))] += 1
    return tuple(counts)


@dataclass(frozen=True)
class ParticleStep:
    time: int
    counts: tuple[int, ...] | None
    increment: Fraction
    evidence: Fraction
    filtering: tuple[Fraction, ...] | None


@dataclass(frozen=True)
class ParticleRun:
    method: str
    particles: int
    evidence: Fraction
    filtering: tuple[Fraction, ...] | None
    extinct_at: int | None
    history: tuple[ParticleStep, ...]


def run_filter(model, particles, *, method="bootstrap", rng):
    """Multinomial resample/propagate, with ancestor labels integrated out.

    'adapted' draws from the exactly normalized finite predictive likelihood.
    Both methods refresh the whole population at each step. No genealogies or
    smoothed paths are retained. An extinct run keeps evidence zero.
    """
    if not isinstance(model, FiniteModel):
        raise ValueError("model must be a FiniteModel")
    positive_integer(particles, "particle count", 1024)
    if method not in ("bootstrap", "adapted"):
        raise ValueError("method must be 'bootstrap' or 'adapted'")
    if not isinstance(rng, random.Random):
        raise ValueError("rng must be a random.Random instance")
    k = len(model.initial)
    posterior = model.initial
    evidence = Fraction(1)
    history = []
    for t, g in enumerate(model.likelihoods):
        predictive = posterior if t == 0 else tuple(
            sum(posterior[i] * model.transition[i][j] for i in range(k)) for j in range(k)
        )
        if method == "bootstrap":
            counts = draw_counts(predictive, particles, rng)
            masses = tuple(Fraction(counts[j], particles) * g[j] for j in range(k))
            increment = sum(masses, Fraction(0))
            posterior = tuple(m / increment for m in masses) if increment else None
        else:
            masses = tuple(predictive[j] * g[j] for j in range(k))
            increment = sum(masses, Fraction(0))
            counts = draw_counts(tuple(m / increment for m in masses), particles, rng) if increment else None
            posterior = tuple(Fraction(c, particles) for c in counts) if counts is not None else None
        evidence *= increment
        history.append(ParticleStep(t, counts, increment, evidence, posterior))
        if not increment:
            return ParticleRun(method, particles, Fraction(0), None, t, tuple(history))
    return ParticleRun(method, particles, evidence, posterior, None, tuple(history))
