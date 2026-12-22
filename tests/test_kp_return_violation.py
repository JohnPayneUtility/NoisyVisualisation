"""return_violation on the three penalised noisy knapsack evaluators (noisy CoLON, step 1).

    eval_noisy_kp_v1_penalty         posterior noise on the value only: the violation is the true violation
    eval_noisy_kp_v2_penalty         posterior noise on value and weight (two draws, value first): the violation
                                     uses the same noisy weight as the penalty
    eval_noisy_kp_1q_prior_bitwise   prior bitwise noise: the value and the violation both belong to the same
                                     perturbed bitstring

    contract     default (noisy_fitness,); with return_violation=True ((noisy_fitness,), noisy_value, violation)
    unchanged    same seed: same fitness, same RNG consumption and same logger records in both modes
    consistent   noisy_fitness == noisy_value - penalty * max(0, violation)
    per model    scripted draws pin which sample each returned quantity comes from

Randomness is scripted by replacing the knapsack module's `random` reference (never the global module),
and the logger by replacing its `get_active_logger` reference. In-process and small; writes nothing.
"""

from __future__ import annotations

import random

import pytest

import noisyvis.problems.knapsack as knapsack
from noisyvis.problems.knapsack import (
    eval_noisy_kp_1q_prior_bitwise,
    eval_noisy_kp_v1_penalty,
    eval_noisy_kp_v2_penalty,
)

# items: index -> (value, weight); mean weight 4.5
ITEMS = {0: (10, 4), 1: (7, 3), 2: (5, 6), 3: (8, 5)}
CAPACITY = 9
FEASIBLE = [1, 1, 0, 0]      # value 17, weight 7  (violation -2)
INFEASIBLE = [1, 0, 1, 1]    # value 23, weight 15 (violation +6)

EVALUATORS = {
    "v1_penalty": (eval_noisy_kp_v1_penalty, {"noise_intensity": 1.5}),
    "v2_penalty": (eval_noisy_kp_v2_penalty, {"noise_intensity": 1.5}),
    "1q_prior_bitwise": (eval_noisy_kp_1q_prior_bitwise, {"noise_intensity": 2}),
}
PENALTIES = (1, 10)
SEEDS = range(40)


def _sums(bits):
    value = sum(ITEMS[i][0] * b for i, b in enumerate(bits))
    weight = sum(ITEMS[i][1] * b for i, b in enumerate(bits))
    return value, weight


class ScriptedRandom:
    """Stands in for the `random` module inside knapsack.py: each draw pops the next scripted number."""

    def __init__(self, gauss=(), uniform=()):
        self._gauss = list(gauss)
        self._uniform = list(uniform)
        self.gauss_sigmas = []

    def gauss(self, mu, sigma):
        assert mu == 0
        self.gauss_sigmas.append(sigma)
        return self._gauss.pop(0)

    def random(self):
        return self._uniform.pop(0)

    def exhausted(self):
        return not self._gauss and not self._uniform


class RecordingLogger:
    def __init__(self):
        self.records = []

    def log_noisy_eval(self, original, noisy, true_fitness, noisy_fitness):
        self.records.append((list(original), list(noisy), true_fitness, noisy_fitness))


@pytest.fixture
def logger(monkeypatch):
    recorder = RecordingLogger()
    monkeypatch.setattr(knapsack, "get_active_logger", lambda: recorder)
    return recorder


def _call(fn, kwargs, bits, penalty, seed, **extra):
    random.seed(seed)
    out = fn(list(bits), ITEMS, CAPACITY, penalty=penalty, **kwargs, **extra)
    return out, random.getstate()


# ---------------------------------------------------------------- contract and unchanged behaviour

@pytest.mark.parametrize("name", EVALUATORS)
@pytest.mark.parametrize("bits", [FEASIBLE, INFEASIBLE], ids=["feasible", "infeasible"])
def test_default_returns_one_element_fitness_tuple(name, bits):
    fn, kwargs = EVALUATORS[name]
    out, _ = _call(fn, kwargs, bits, penalty=10, seed=3)
    assert isinstance(out, tuple) and len(out) == 1
    assert isinstance(out[0], (int, float))
    # explicit False is the same as the default
    explicit, _ = _call(fn, kwargs, bits, penalty=10, seed=3, return_violation=False)
    assert explicit == out


@pytest.mark.parametrize("name", EVALUATORS)
@pytest.mark.parametrize("bits", [FEASIBLE, INFEASIBLE], ids=["feasible", "infeasible"])
def test_return_violation_structure(name, bits):
    fn, kwargs = EVALUATORS[name]
    out, _ = _call(fn, kwargs, bits, penalty=10, seed=3, return_violation=True)
    assert isinstance(out, tuple) and len(out) == 3
    fitness, noisy_value, violation = out
    assert isinstance(fitness, tuple) and len(fitness) == 1
    assert isinstance(noisy_value, (int, float)) and isinstance(violation, (int, float))


@pytest.mark.parametrize("name", EVALUATORS)
@pytest.mark.parametrize("bits", [FEASIBLE, INFEASIBLE], ids=["feasible", "infeasible"])
@pytest.mark.parametrize("penalty", PENALTIES)
def test_same_seed_same_fitness_rng_and_log_in_both_modes(name, bits, penalty, monkeypatch):
    fn, kwargs = EVALUATORS[name]
    for seed in SEEDS:
        default_log, extended_log = RecordingLogger(), RecordingLogger()

        monkeypatch.setattr(knapsack, "get_active_logger", lambda: default_log)
        default, default_state = _call(fn, kwargs, bits, penalty, seed)
        monkeypatch.setattr(knapsack, "get_active_logger", lambda: extended_log)
        extended, extended_state = _call(fn, kwargs, bits, penalty, seed, return_violation=True)

        assert extended[0] == default
        assert extended_state == default_state, "return_violation changed RNG consumption"
        assert extended_log.records == default_log.records


@pytest.mark.parametrize("name", EVALUATORS)
@pytest.mark.parametrize("bits", [FEASIBLE, INFEASIBLE], ids=["feasible", "infeasible"])
@pytest.mark.parametrize("penalty", PENALTIES)
def test_fitness_is_value_minus_penalised_violation(name, bits, penalty):
    fn, kwargs = EVALUATORS[name]
    for seed in SEEDS:
        ((noisy_fitness,), noisy_value, violation), _ = _call(
            fn, kwargs, bits, penalty, seed, return_violation=True)
        assert noisy_fitness == noisy_value - penalty * max(0, violation)


# ---------------------------------------------------------------- per noise model

@pytest.mark.parametrize("bits", [FEASIBLE, INFEASIBLE], ids=["feasible", "infeasible"])
def test_v1_violation_is_true_violation(bits):
    _, true_weight = _sums(bits)
    for seed in SEEDS:
        (_, _, violation), _ = _call(eval_noisy_kp_v1_penalty, {"noise_intensity": 5}, bits, 10, seed,
                                     return_violation=True)
        assert violation == true_weight - CAPACITY


def test_v1_value_takes_the_single_draw(monkeypatch, logger):
    script = ScriptedRandom(gauss=[2.5])
    monkeypatch.setattr(knapsack, "random", script)
    (fitness,), noisy_value, violation = eval_noisy_kp_v1_penalty(
        FEASIBLE, ITEMS, CAPACITY, noise_intensity=1, penalty=10, return_violation=True)
    assert script.exhausted() and script.gauss_sigmas == [4.5]
    assert noisy_value == 17 + 2.5 and violation == 7 - CAPACITY and fitness == 19.5
    assert logger.records == [(FEASIBLE, FEASIBLE, 17, 19.5)]


@pytest.mark.parametrize(
    "bits, value_noise, weight_noise, expect_penalised",
    [
        (FEASIBLE, 1.0, 3.0, True),      # true weight 7 feasible, noisy weight 10 > 9 infeasible
        (INFEASIBLE, -1.0, -7.0, False),  # true weight 15 infeasible, noisy weight 8 <= 9 feasible
    ],
    ids=["feasible_looks_infeasible", "infeasible_looks_feasible"],
)
def test_v2_violation_uses_the_noisy_weight_of_the_penalty(monkeypatch, logger, bits, value_noise,
                                                         weight_noise, expect_penalised):
    true_value, true_weight = _sums(bits)
    script = ScriptedRandom(gauss=[value_noise, weight_noise])
    monkeypatch.setattr(knapsack, "random", script)

    (fitness,), noisy_value, violation = eval_noisy_kp_v2_penalty(
        bits, ITEMS, CAPACITY, noise_intensity=1, penalty=10, return_violation=True)

    assert script.exhausted() and script.gauss_sigmas == [4.5, 4.5]   # two draws, value first
    assert noisy_value == true_value + value_noise
    assert violation == true_weight + weight_noise - CAPACITY
    assert (violation > 0) == expect_penalised != (true_weight - CAPACITY > 0)
    assert fitness == noisy_value - 10 * max(0, violation)
    assert logger.records[0][3] == fitness


@pytest.mark.parametrize(
    "bits, uniforms, expect_noisy",
    [
        # q = 2/4: a draw below 0.5 flips that bit
        (FEASIBLE, [0.9, 0.9, 0.1, 0.9], [1, 1, 1, 0]),      # adds item 2: weight 13, looks infeasible
        (INFEASIBLE, [0.9, 0.9, 0.1, 0.1], [1, 0, 0, 0]),    # drops items 2, 3: weight 4, looks feasible
        (FEASIBLE, [0.9, 0.9, 0.9, 0.9], FEASIBLE),          # no flip: noisy == true
    ],
    ids=["feasible_looks_infeasible", "infeasible_looks_feasible", "unperturbed"],
)
def test_prior_value_and_violation_come_from_the_same_perturbed_bitstring(monkeypatch, logger, bits,
                                                                          uniforms, expect_noisy):
    script = ScriptedRandom(uniform=uniforms)
    monkeypatch.setattr(knapsack, "random", script)

    (fitness,), noisy_value, violation = eval_noisy_kp_1q_prior_bitwise(
        bits, ITEMS, CAPACITY, noise_intensity=2, penalty=10, return_violation=True)

    assert script.exhausted()                                  # exactly one draw per bit, none extra
    [(original, noisy_individual, _, logged_fitness)] = logger.records
    assert original == bits and noisy_individual == expect_noisy
    noisy_sum_value, noisy_sum_weight = _sums(noisy_individual)
    assert noisy_value == noisy_sum_value
    assert violation == noisy_sum_weight - CAPACITY
    assert fitness == logged_fitness == noisy_value - 10 * max(0, violation)


def test_prior_random_seed_logged_bitstring_matches_returned_quantities(logger):
    for seed in SEEDS:
        for bits in (FEASIBLE, INFEASIBLE):
            logger.records.clear()
            ((fitness,), noisy_value, violation), _ = _call(
                eval_noisy_kp_1q_prior_bitwise, {"noise_intensity": 2}, bits, 10, seed, return_violation=True)
            [(_, noisy_individual, _, _)] = logger.records
            assert (noisy_value, violation) == (_sums(noisy_individual)[0], _sums(noisy_individual)[1] - CAPACITY)
