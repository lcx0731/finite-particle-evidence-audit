from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import isfinite, log
import random

import pytest

from particle_evidence import FiniteModel, EnumerationLimit, exact_law, forward, law_moments, path_reference, run_filter
from particle_evidence.filter import draw_counts, integer_cdf
from particle_evidence.law import log_fraction, multinomial_law


def positive_model():
    return FiniteModel(["1/2", "1/2"], [["3/4", "1/4"], ["1/4", "3/4"]],
                       [["1/4", "3/4"], ["3/4", "1/4"], ["1/3", "2/3"]])


@pytest.mark.parametrize("method", ["bootstrap", "adapted"])
@pytest.mark.parametrize("particles", [1, 2, 4, 6])
def test_exact_evidence_and_unnormalized_measure_moments(method, particles):
    model = positive_model()
    truth = forward(model)
    assert truth == path_reference(model)
    law = exact_law(model, particles, method=method)
    moments = law_moments(law, 2)
    assert moments['mass'] == 1
    assert moments['mean_evidence'] == truth.evidence
    assert moments['mean_weighted_filter'] == truth.unnormalized
    assert moments['variance_evidence'] > 0
    assert moments['mean_log_evidence'] < log_fraction(truth.evidence)
    assert moments['mean_filter_given_survival'] != truth.filtering
    assert moments['zero_evidence_probability'] == 0


def test_integer_ticket_masses_and_zero_categories():
    probabilities = (F(0), F(1, 6), F(0), F(1, 3), F(1, 2))
    edges, total = integer_cdf(probabilities)
    actual = [0] * len(probabilities)
    for ticket in range(total):
        actual[bisect_right(edges, ticket)] += 1
    assert tuple(F(c, total) for c in actual) == probabilities
    assert sum(draw_counts(probabilities, 100, random.Random(7))) == 100


def test_multinomial_formula_matches_enumerating_ordered_draws():
    probabilities = (F(1, 6), F(1, 3), F(1, 2))
    ordered = defaultdict(F)
    for draws in product(range(3), repeat=4):
        counts = tuple(draws.count(i) for i in range(3))
        mass = F(1)
        for i in draws:
            mass *= probabilities[i]
        ordered[counts] += mass
    assert dict(multinomial_law(probabilities, 4)) == dict(ordered)


class NeedTicket(Exception):
    def __init__(self, total):
        self.total = total


class ReplayRandom(random.Random):
    def __init__(self, tickets):
        super().__init__(0)
        self.tickets = iter(tickets)

    def randrange(self, stop):
        try:
            ticket = next(self.tickets)
        except StopIteration:
            raise NeedTicket(stop)
        assert 0 <= ticket < stop
        return ticket


@pytest.mark.parametrize("method", ["bootstrap", "adapted"])
def test_actual_sampler_all_ticket_branches_equal_population_law(method):
    model = FiniteModel(["1/2", "1/2"], [["3/4", "1/4"], ["1/4", "3/4"]],
                       [["1/2", 1], [1, "1/2"]])
    stack = [((), F(1))]
    actual = defaultdict(F)
    while stack:
        tickets, mass = stack.pop()
        try:
            run = run_filter(model, 2, method=method, rng=ReplayRandom(tickets))
        except NeedTicket as branch:
            for ticket in range(branch.total):
                stack.append((tickets + (ticket,), mass / branch.total))
        else:
            actual[(run.evidence, run.filtering)] += mass
    law = exact_law(model, 2, method=method)
    expected = {(o.evidence, o.filtering): o.probability for o in law.outcomes}
    assert dict(actual) == expected


@pytest.mark.parametrize("particles", [1, 2, 4, 6])
def test_extinction_is_retained_in_unbiased_evidence_average(particles):
    model = FiniteModel(["1/2", "1/2"], [[1, 0], [0, 1]], [[0, 1]])
    moments = law_moments(exact_law(model, particles), 2)
    assert moments['zero_evidence_probability'] == F(1, 2**particles)
    assert moments['mean_evidence'] == F(1, 2)
    assert moments['mean_evidence_given_survival'] == F(1, 2) / (1 - F(1, 2**particles))
    assert moments['mean_log_evidence'] is None and moments['mean_log_is_negative_infinity']
    adapted = law_moments(exact_law(model, particles, method='adapted'), 2)
    assert adapted['zero_evidence_probability'] == adapted['variance_evidence'] == 0
    assert adapted['mean_evidence'] == F(1, 2)


def test_adaptation_can_still_go_extinct_after_earlier_particles_miss_support():
    model = FiniteModel(["1/2", "1/2"], [[1, 0], [0, 1]], [[1, 1], [0, 1]])
    for method, expected in [('bootstrap', F(3, 8)), ('adapted', F(1, 4))]:
        moments = law_moments(exact_law(model, 2, method=method), 2)
        assert moments['zero_evidence_probability'] == expected
        assert moments['mean_evidence'] == F(1, 2)
        assert moments['mean_weighted_filter'] == (F(0), F(1, 2))


@pytest.mark.parametrize("method", ["bootstrap", "adapted"])
def test_impossible_sequence_has_zero_evidence_and_no_posterior(method):
    model = FiniteModel([1, 0], [[1, 0], [0, 1]], [[1, 1], [0, 1]])
    assert forward(model).evidence == 0 and forward(model).filtering is None
    run = run_filter(model, 5, method=method, rng=random.Random(31))
    assert run.evidence == 0 and run.filtering is None and run.extinct_at == 1
    moments = law_moments(exact_law(model, 2, method=method), 2)
    assert moments['zero_evidence_probability'] == 1
    assert moments['mean_evidence_given_survival'] is None


def test_tiny_positive_evidence_does_not_become_an_extinct_run():
    g = F(1, 2**63)
    model = FiniteModel([1], [[1]], [[g]] * 100)
    for method in ['bootstrap', 'adapted']:
        run = run_filter(model, 1, method=method, rng=random.Random(3))
        assert run.evidence == g**100 and run.extinct_at is None
        assert float(run.evidence) == 0.0
        assert isfinite(log_fraction(run.evidence))
        assert abs(log_fraction(run.evidence) + 6300 * log(2)) < 1e-10


def test_constant_likelihood_gives_deterministic_evidence_and_scaling_equivariance():
    constant = FiniteModel(["1/2", "1/2"], [["3/4", "1/4"], ["1/4", "3/4"]], [["1/3", "1/3"]]*3)
    for method in ['bootstrap', 'adapted']:
        m = law_moments(exact_law(constant, 2, method=method), 2)
        assert m['mean_evidence'] == F(1, 27) and m['variance_evidence'] == 0
        base = positive_model()
        scaled = FiniteModel(base.initial, base.transition, [[g / 2 for g in row] for row in base.likelihoods])
        first = exact_law(base, 2, method=method)
        second = exact_law(scaled, 2, method=method)
        assert {(o.evidence/8, o.filtering):o.probability for o in first.outcomes} == {
            (o.evidence,o.filtering):o.probability for o in second.outcomes}


def test_seed_reproducibility_and_stepwise_evidence_product():
    model = positive_model()
    for method in ['bootstrap', 'adapted']:
        a = run_filter(model, 16, method=method, rng=random.Random(91))
        assert a == run_filter(model, 16, method=method, rng=random.Random(91))
        product_value = F(1)
        for step in a.history:
            product_value *= step.increment
            assert step.evidence == product_value
            assert sum(step.counts) == 16 and sum(step.filtering) == 1


@pytest.mark.parametrize('bad', [0.5, True, '1/0', '-1/2', '3/2', F(1, 2**64)])
def test_model_rejects_invalid_or_inexact_probabilities(bad):
    with pytest.raises(ValueError):
        FiniteModel([1], [[1]], [[bad]])


def test_shapes_normalization_limits_and_invalid_runtime_options():
    for initial, transition, likelihoods in [
        ([], [], []), ([1, 1], [[1, 0], [0, 1]], [[1, 1]]),
        ([1], [["1/2"]], [[1]]), ([1], [[1]], []), ([1], [[1]], [[1, 0]]),
        ([1], [[1]], [[1]] * 101),
    ]:
        with pytest.raises(ValueError):
            FiniteModel(initial, transition, likelihoods)
    model = positive_model()
    for n in [0, 1.0, True, 1025]:
        with pytest.raises(ValueError):
            run_filter(model, n, rng=random.Random(0))
    with pytest.raises(ValueError):
        run_filter(model, 2, method='unknown', rng=random.Random(0))
    with pytest.raises(ValueError):
        run_filter(model, 2, rng=None)
    with pytest.raises(EnumerationLimit):
        exact_law(model, 4, max_states=1)
    with pytest.raises(EnumerationLimit):
        exact_law(FiniteModel([1], [[1]], [[1]] * 7), 1)
    with pytest.raises(ValueError):
        path_reference(model, max_paths=1)
