"""Small finite models with exact rational probabilities."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product


def positive_integer(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be a Python int in [1, {maximum}]")
    return value


def probability(value):
    if type(value) not in (int, str, Fraction):
        raise ValueError("probabilities must be int, Fraction, or exact strings; floats are rejected")
    if isinstance(value, str) and len(value) > 128:
        raise ValueError("probability string is too long")
    try:
        value = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid rational probability") from exc
    if not 0 <= value <= 1 or max(value.numerator.bit_length(), value.denominator.bit_length()) > 64:
        raise ValueError("input probability must be in [0,1] with numerator/denominator at most 64 bits")
    return value


def _row(values, size, normalized):
    if not isinstance(values, (tuple, list)) or len(values) != size:
        raise ValueError("incorrect probability row shape")
    row = tuple(probability(v) for v in values)
    if normalized and sum(row) != 1:
        raise ValueError("initial and transition probabilities must sum exactly to one")
    return row


@dataclass(frozen=True, init=False)
class FiniteModel:
    initial: tuple[Fraction, ...]
    transition: tuple[tuple[Fraction, ...], ...]
    likelihoods: tuple[tuple[Fraction, ...], ...]

    def __init__(self, initial, transition, likelihoods):
        if not isinstance(initial, (tuple, list)):
            raise ValueError("initial must be a list or tuple")
        k = positive_integer(len(initial), "number of states", 8)
        if not isinstance(transition, (tuple, list)) or len(transition) != k:
            raise ValueError("transition must be a square matrix")
        if not isinstance(likelihoods, (tuple, list)):
            raise ValueError("likelihoods must be a matrix")
        positive_integer(len(likelihoods), "number of observation steps", 100)
        object.__setattr__(self, "initial", _row(initial, k, True))
        object.__setattr__(self, "transition", tuple(_row(r, k, True) for r in transition))
        object.__setattr__(self, "likelihoods", tuple(_row(r, k, False) for r in likelihoods))


@dataclass(frozen=True)
class ForwardResult:
    evidence: Fraction
    unnormalized: tuple[Fraction, ...]
    filtering: tuple[Fraction, ...] | None


def forward(model):
    """Exact finite-state forward recursion, without any particle approximation."""
    alpha = model.initial
    k = len(alpha)
    for t, g in enumerate(model.likelihoods):
        if t:
            alpha = tuple(sum(alpha[i] * model.transition[i][j] for i in range(k)) for j in range(k))
        alpha = tuple(alpha[j] * g[j] for j in range(k))
    evidence = sum(alpha, Fraction(0))
    return ForwardResult(evidence, alpha, tuple(a / evidence for a in alpha) if evidence else None)


def path_reference(model, *, max_paths=100_000):
    """Independent tiny-case reference: enumerate every latent-state path."""
    positive_integer(max_paths, "max_paths", 1_000_000)
    k, steps = len(model.initial), len(model.likelihoods)
    if k**steps > max_paths:
        raise ValueError("latent-path enumeration exceeds max_paths")
    terminal = [Fraction(0) for _ in range(k)]
    for path in product(range(k), repeat=steps):
        mass = model.initial[path[0]]
        for t, state in enumerate(path):
            if t:
                mass *= model.transition[path[t-1]][state]
            mass *= model.likelihoods[t][state]
        terminal[path[-1]] += mass
    evidence = sum(terminal, Fraction(0))
    return ForwardResult(evidence, tuple(terminal), tuple(a/evidence for a in terminal) if evidence else None)
