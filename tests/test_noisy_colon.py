"""NoisyBinaryCoLON: constrained LONs built from paired noisy evaluations (noisy CoLON, step 2).

    lifecycle    re_evaluate_accepted_sol False keeps the selected evaluation (no extra call); True adds exactly
                 one paired evaluation per accepted move or perturbation; fitness/value/violation never mix
    control      a rejected perturbation is only another attempt (no descent, visit, observation or edge) and
                 counts towards the budget; every accepted perturbation, including the last, is descended;
                 real repeat arrivals give visits and self-loops; only_improving=False accepts everything
    statistics   obs == visits, nb_evals == visits x C(n, k) (also for n_flips_mut=2), edges join consecutive
                 arrivals only
    modes        "fitness" decides on penalised fitness alone; "deb" on noisy violation and noisy value alone;
                 true violation only annotates; apparently infeasible optima under "deb"
    noise models V1 perceived == true feasibility; V2 disagreement; prior-noise pairs from one bitstring
    noiseless    deterministic; equals BinaryCoLON (only_improving=False, one fewer attempt) and matches its
                 optima and non-self-loop edges (only_improving=True)

Scripted evaluators and scripted perturbations (noisy_colon.random_bit_flip replaced) make most cases exact.
In-process and small; writes nothing.
"""

from __future__ import annotations

import random
from math import comb

import pytest

import noisyvis.networks.noisy_colon as nc
import noisyvis.problems.knapsack as knapsack
from noisyvis.algorithms.operators import binary_attribute
from noisyvis.networks import BinaryCoLON, NoisyBinaryCoLON
from noisyvis.problems.constraints import knap_violation
from noisyvis.problems.knapsack import (
    eval_noisy_kp_1q_prior_bitwise,
    eval_noisy_kp_v1_penalty,
    eval_noisy_kp_v2_penalty,
)

PENALTY = 10
MODES = ("fitness", "deb")


# ---------------------------------------------------------------- scripted landscapes and helpers

def kp_triple(bits, items, capacity, penalty=PENALTY):
    """Noise-free (penalised fitness, value, violation) of a knapsack bitstring."""
    value = sum(items[i][0] * b for i, b in enumerate(bits))
    weight = sum(items[i][1] * b for i, b in enumerate(bits))
    violation = weight - capacity
    return value - penalty * max(0, violation), value, violation


# 3 items, maximise. Local optima under both modes: 101 (8) and 011 (7). No zero violations.
#   000 0 | 100 5 | 010 4 | 001 3 | 110 4 (inf) | 101 8 | 011 7 | 111 -13 (inf)
L3_ITEMS, L3_CAP = {0: (5, 4), 1: (4, 3), 2: (3, 2)}, 6.5


def l3(bits):
    return kp_triple(bits, L3_ITEMS, L3_CAP)


def l3_violation(ind):
    return l3(tuple(ind))[2]


class Stub:
    """Scripted paired evaluator: queues[genotype] samples are served first, then base(genotype)."""

    def __init__(self, base=l3, queues=None, transform=None):
        self.base = base
        self.queues = {g: list(samples) for g, samples in (queues or {}).items()}
        self.transform = transform  # (call_index, genotype, triple) -> triple
        self.calls = []             # (genotype, triple) per call, in order

    def __call__(self, ind, return_violation=False, **_):
        geno = tuple(ind)
        queue = self.queues.get(geno)
        triple = queue.pop(0) if queue else self.base(geno)
        if self.transform is not None:
            triple = self.transform(len(self.calls), geno, triple)
        self.calls.append((geno, triple))
        fit, value, viol = triple
        return ((fit,), value, viol) if return_violation else (fit,)


class ScriptedFlips:
    """Stands in for random_bit_flip: each perturbation returns the next scripted genotype."""

    def __init__(self, targets):
        self.targets = [list(t) for t in targets]
        self.calls = 0

    def __call__(self, bit_list, n_flips=1, exclude_indices=None):
        self.calls += 1
        return self.targets.pop(0), set()


def run(monkeypatch, stub, start, perts=(), pert_attempts=0, violation=l3_violation, **kwargs):
    flips = ScriptedFlips(perts)
    monkeypatch.setattr(nc, "random_bit_flip", flips)
    result = NoisyBinaryCoLON(pert_attempts, len(start), (1.0,), attr_function=binary_attribute,
                              fitness_function=(stub, {}), violation_function=(violation, {}),
                              starting_solution=list(start), **kwargs)
    assert flips.targets == [], "scripted perturbations left unused"
    return result, flips


def check_invariants(result, n_neighbours):
    stats, edges, noisy_edges = result["node_stats"], result["edges"], result["edge_noisy_feas"]
    assert set(result["local_optima"]) == set(stats) == set(result["true_feas"]) == set(result["true_neigh_feas"])
    assert len(result["local_optima"]) == len(set(result["local_optima"]))
    for st in stats.values():
        assert st["visits"] >= 1
        assert st["obs"] == st["visits"]
        assert st["nb_evals"] == st["visits"] * n_neighbours
        assert 0 <= st["noisy_feas"] <= st["obs"] and 0 <= st["nb_noisy_feas"] <= st["nb_evals"]
    assert sum(edges.values()) == sum(st["visits"] for st in stats.values()) - 1
    assert set(noisy_edges) == set(edges)
    for key, weight in edges.items():
        assert 0 <= noisy_edges[key] <= weight
        assert key[0] in stats and key[1] in stats


def visits(result):
    return {opt: st["visits"] for opt, st in result["node_stats"].items()}


# ---------------------------------------------------------------- evaluation lifecycle

@pytest.mark.parametrize("mode", MODES)
def test_retained_neighbour_sample_drives_the_next_round(monkeypatch, mode):
    # 100's first sample is lucky (9 > 101's 8). Kept, it blocks the move to 101; re-evaluated, it doesn't.
    queues = {(1, 0, 0): [(9.0, 9.0, -2.5)], (1, 0, 1): [(8.4, 8.4, -0.5), (8.2, 8.2, -0.5)]}

    stub = Stub(queues=queues)
    kept, _ = run(monkeypatch, stub, (0, 0, 0), comparison_mode=mode)
    assert kept["local_optima"] == [(1, 0, 0)]
    assert kept["node_stats"][(1, 0, 0)]["fit_sum"] == 9.0 and kept["node_stats"][(1, 0, 0)]["value_sum"] == 9.0
    assert len(stub.calls) == 1 + 3 + 3                       # no evaluation on acceptance

    stub = Stub(queues=queues)
    fresh, _ = run(monkeypatch, stub, (0, 0, 0), comparison_mode=mode, re_evaluate_accepted_sol=True)
    assert fresh["local_optima"] == [(1, 0, 1)]
    assert fresh["node_stats"][(1, 0, 1)]["fit_sum"] == 8.2  # the fresh sample, not the 8.4 that won
    assert len(stub.calls) == 1 + 3 + 1 + 3 + 1 + 3            # +1 per accepted move
    check_invariants(kept, 3), check_invariants(fresh, 3)


@pytest.mark.parametrize("mode", MODES)
def test_re_evaluation_adds_exactly_one_call_per_accepted_move(monkeypatch, mode):
    # Noise-free path 000 -> 100 -> 101: two accepted moves.
    kept_stub, fresh_stub = Stub(), Stub()
    kept, _ = run(monkeypatch, kept_stub, (0, 0, 0), comparison_mode=mode)
    fresh, _ = run(monkeypatch, fresh_stub, (0, 0, 0), comparison_mode=mode, re_evaluate_accepted_sol=True)
    assert kept["local_optima"] == fresh["local_optima"] == [(1, 0, 1)]
    assert len(fresh_stub.calls) - len(kept_stub.calls) == 2


@pytest.mark.parametrize("mode", MODES)
def test_accepted_perturbation_keeps_or_refreshes_its_sample(monkeypatch, mode):
    # From 011 (7) the perturbation to 101 is accepted (8.5), then one perturbation (001) is rejected.
    queues = {(1, 0, 1): [(8.5, 8.5, -0.5), (8.3, 8.3, -0.5)]}
    perts = [(1, 0, 1), (0, 0, 1)]

    stub = Stub(queues=queues)
    kept, flips = run(monkeypatch, stub, (0, 1, 1), perts, pert_attempts=1, comparison_mode=mode)
    assert kept["node_stats"][(1, 0, 1)]["fit_sum"] == 8.5
    assert len(stub.calls) == 1 + 3 + 1 + 3 + 1 and flips.calls == 2

    stub = Stub(queues=queues)
    fresh, flips = run(monkeypatch, stub, (0, 1, 1), perts, pert_attempts=1, comparison_mode=mode,
                       re_evaluate_accepted_sol=True)
    assert fresh["node_stats"][(1, 0, 1)]["fit_sum"] == 8.3
    assert len(stub.calls) == 1 + 3 + 1 + 1 + 3 + 1 and flips.calls == 2
    for result in (kept, fresh):
        assert result["local_optima"] == [(0, 1, 1), (1, 0, 1)]
        assert result["edges"] == {((0, 1, 1), (1, 0, 1)): 1}
        check_invariants(result, 3)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("re_eval", [False, True])
def test_fitness_value_and_violation_come_from_one_evaluation(monkeypatch, mode, re_eval):
    # Every call is tagged by its index s: fit and value both shift by s/1000, the violation by s/10000
    # (too small to change any decision). Mixing two evaluations would break value - fit or the sign lookup.
    def tag(s, geno, triple):
        fit, value, viol = triple
        return fit + s / 1000, value + s / 1000, viol + s / 10000

    stub = Stub(transform=tag)
    result, _ = run(monkeypatch, stub, (0, 0, 0), [(0, 1, 0), (1, 1, 1)], pert_attempts=2,
                    comparison_mode=mode, re_evaluate_accepted_sol=re_eval, only_improving_perturbations=False)
    assert visits(result) == {(1, 0, 1): 2, (0, 1, 1): 1}
    check_invariants(result, 3)
    for opt, st in result["node_stats"].items():
        base_fit, base_value, _ = l3(opt)
        assert st["value_sum"] - st["fit_sum"] == pytest.approx(st["obs"] * (base_value - base_fit), abs=1e-12)
        if st["obs"] == 1:
            [(geno, (_, _, viol))] = [(g, t) for g, t in stub.calls if t[0] == st["fit_sum"]]
            assert geno == opt and st["noisy_feas"] == int(viol <= 0)


@pytest.mark.parametrize("re_eval", [False, True])
def test_every_random_draw_belongs_to_a_paired_evaluation(monkeypatch, re_eval):
    """Real V2 evaluator: two Gaussian draws per evaluation and none anywhere else (perturbations use randint)."""

    class CountingRandom:
        def __init__(self):
            self.gauss_calls = 0

        def gauss(self, mu, sigma):
            self.gauss_calls += 1
            return random.gauss(mu, sigma)

    counter = CountingRandom()
    monkeypatch.setattr(knapsack, "random", counter)
    calls = []

    def spy(ind, **kwargs):
        calls.append(tuple(ind))
        return eval_noisy_kp_v2_penalty(ind, **kwargs)

    random.seed(5)
    NoisyBinaryCoLON(20, 4, (1.0,), attr_function=binary_attribute,
                     fitness_function=(spy, dict(items_dict=ITEMS4, capacity=CAP4, noise_intensity=1)),
                     violation_function=(knap_violation, dict(items_dict=ITEMS4, capacity=CAP4)),
                     re_evaluate_accepted_sol=re_eval)
    assert counter.gauss_calls == 2 * len(calls) > 0


# ---------------------------------------------------------------- perturbation control flow

@pytest.mark.parametrize("mode", MODES)
def test_rejected_perturbations_do_not_descend_or_record(monkeypatch, mode):
    stub = Stub()
    result, flips = run(monkeypatch, stub, (0, 0, 0), [(0, 0, 1)] * 4, pert_attempts=4, comparison_mode=mode)
    assert result["local_optima"] == [(1, 0, 1)]
    assert result["node_stats"][(1, 0, 1)] == {"visits": 1, "obs": 1, "fit_sum": 8.0, "value_sum": 8.0,
                                               "noisy_feas": 1, "nb_evals": 3, "nb_noisy_feas": 2}
    assert result["edges"] == {} and result["edge_noisy_feas"] == {}
    assert len(stub.calls) == 1 + 3 * 3 + 4             # descent rounds once, then 4 perturbation evaluations
    assert flips.calls == 4                              # budget exhausted by rejections alone


@pytest.mark.parametrize("mode", MODES)
def test_acceptance_resets_the_budget_and_rejections_count(monkeypatch, mode):
    # pert_attempts=3: one rejection, an acceptance (reset), then exactly three rejections end the run.
    perts = [(0, 0, 1), (1, 0, 1), (0, 0, 0), (0, 0, 0), (0, 0, 0)]
    result, flips = run(monkeypatch, Stub(), (0, 1, 1), perts, pert_attempts=3, comparison_mode=mode)
    assert flips.calls == 5
    assert visits(result) == {(0, 1, 1): 1, (1, 0, 1): 1}
    assert result["edges"] == {((0, 1, 1), (1, 0, 1)): 1}
    check_invariants(result, 3)


@pytest.mark.parametrize("mode", MODES)
def test_final_accepted_perturbation_is_descended_and_returns_as_a_repeat_visit(monkeypatch, mode):
    # only_improving=False, a single (final) attempt: 101 -> 100 accepted -> descent back to 101.
    stub = Stub()
    result, flips = run(monkeypatch, stub, (1, 0, 1), [(1, 0, 0)], pert_attempts=1, comparison_mode=mode,
                        only_improving_perturbations=False)
    assert flips.calls == 1
    st = result["node_stats"][(1, 0, 1)]
    assert (st["visits"], st["obs"], st["nb_evals"], st["fit_sum"]) == (2, 2, 6, 16.0)
    assert result["edges"] == {((1, 0, 1), (1, 0, 1)): 1}
    assert result["edge_noisy_feas"] == {((1, 0, 1), (1, 0, 1)): 1}
    assert len(stub.calls) == 1 + 3 + 1 + 3 + 3


@pytest.mark.parametrize("mode", MODES)
def test_noise_induced_return_after_accepted_perturbation_is_a_real_repeat_visit(monkeypatch, mode):
    # 101 starts with an unlucky 6.0; the perturbation to 100 looks 6.5 and is accepted; the descent finds a
    # fresh 101 (8) and returns. A second, rejected perturbation adds nothing.
    queues = {(1, 0, 1): [(6.0, 6.0, -0.5)], (1, 0, 0): [(5.0, 5.0, -2.5), (6.5, 6.5, -2.5)]}
    stub = Stub(queues=queues)
    result, flips = run(monkeypatch, stub, (1, 0, 1), [(1, 0, 0), (0, 0, 1)], pert_attempts=1,
                        comparison_mode=mode)
    assert result["local_optima"] == [(1, 0, 1)]
    st = result["node_stats"][(1, 0, 1)]
    assert (st["visits"], st["obs"], st["fit_sum"]) == (2, 2, 14.0)
    assert result["edges"] == {((1, 0, 1), (1, 0, 1)): 1}
    assert len(stub.calls) == 1 + 3 + 1 + 3 + 3 + 1 and flips.calls == 2


@pytest.mark.parametrize("mode", MODES)
def test_only_improving_false_accepts_and_descends_every_perturbation(monkeypatch, mode):
    perts = [(1, 0, 0), (0, 0, 1), (0, 1, 1)]   # all worse than 101; all accepted anyway
    result, flips = run(monkeypatch, Stub(), (1, 0, 1), perts, pert_attempts=3, comparison_mode=mode,
                        only_improving_perturbations=False)
    assert flips.calls == 3
    assert visits(result) == {(1, 0, 1): 3, (0, 1, 1): 1}
    assert result["edges"] == {((1, 0, 1), (1, 0, 1)): 2, ((1, 0, 1), (0, 1, 1)): 1}
    check_invariants(result, 3)


# ---------------------------------------------------------------- comparison modes and annotations

# 2 bits. From 00: the infeasible 10 has the higher penalised fitness; Deb prefers staying feasible.
MODE_TABLE = {(0, 0): (1, 1, -1), (1, 0): (5, 6, 1), (0, 1): (0, 0, -1), (1, 1): (-5, 10, 3)}


def mode_violation(ind):
    return MODE_TABLE[tuple(ind)][2]


@pytest.mark.parametrize("mode, expected", [("fitness", [(1, 0)]), ("deb", [(0, 0)])])
def test_modes_disagree_where_penalised_and_deb_orders_differ(monkeypatch, mode, expected):
    result, _ = run(monkeypatch, Stub(base=MODE_TABLE.__getitem__), (0, 0), violation=mode_violation,
                    comparison_mode=mode)
    assert result["local_optima"] == expected


def test_fitness_mode_ignores_value_and_violation(monkeypatch):
    def nonsense(geno):
        fit, _, _ = MODE_TABLE[geno]
        return fit, -999.0 * (geno[0] + 1), (7.0 if geno == (0, 0) else -7.0)

    sane, _ = run(monkeypatch, Stub(base=MODE_TABLE.__getitem__), (0, 0), [(0, 1)], pert_attempts=1,
                  violation=mode_violation, comparison_mode="fitness")
    odd, _ = run(monkeypatch, Stub(base=nonsense), (0, 0), [(0, 1)], pert_attempts=1,
                 violation=mode_violation, comparison_mode="fitness")
    assert odd["local_optima"] == sane["local_optima"] == [(1, 0)]
    assert odd["edges"] == sane["edges"] and visits(odd) == visits(sane)
    # perceived feasibility is still recorded from the (nonsense) violation
    assert odd["node_stats"][(1, 0)]["noisy_feas"] == 1 and sane["node_stats"][(1, 0)]["noisy_feas"] == 0


def test_deb_mode_ignores_penalised_fitness_and_true_violation(monkeypatch):
    def upside_down(geno):
        fit, value, viol = MODE_TABLE[geno]
        return -100 * fit, value, viol

    sane, _ = run(monkeypatch, Stub(base=MODE_TABLE.__getitem__), (0, 0), violation=mode_violation,
                  comparison_mode="deb")
    odd, _ = run(monkeypatch, Stub(base=upside_down), (0, 0), violation=lambda ind: 5.0, comparison_mode="deb")
    assert odd["local_optima"] == sane["local_optima"] == [(0, 0)]
    assert odd["true_feas"] == {(0, 0): 0} and odd["true_neigh_feas"] == {(0, 0): 0.0}   # annotation only
    assert odd["node_stats"][(0, 0)]["noisy_feas"] == 1


def test_deb_apparently_infeasible_optimum_records_zero_noisy_neighbourhood(monkeypatch):
    table = {(1, 1): (-10, 5, 1), (1, 0): (-20, 4, 2), (0, 1): (-30, 3, 3), (0, 0): (0, 0, -1)}
    true = {(1, 1): 1, (1, 0): -1, (0, 1): 3, (0, 0): -1}   # truly, 10 is feasible
    result, _ = run(monkeypatch, Stub(base=table.__getitem__), (1, 1), violation=lambda ind: true[tuple(ind)],
                    comparison_mode="deb")
    st = result["node_stats"][(1, 1)]
    assert result["local_optima"] == [(1, 1)]
    assert (st["noisy_feas"], st["nb_evals"], st["nb_noisy_feas"]) == (0, 2, 0)
    assert result["true_feas"] == {(1, 1): 0} and result["true_neigh_feas"] == {(1, 1): 0.5}


@pytest.mark.parametrize("kwargs, error", [
    ({"comparison_mode": "pareto"}, ValueError),
    ({"include_start_nodes": True}, NotImplementedError),
])
def test_rejected_arguments(monkeypatch, kwargs, error):
    with pytest.raises(error):
        run(monkeypatch, Stub(), (0, 0, 0), **kwargs)


def test_fitness_function_without_paired_return_is_rejected(monkeypatch):
    def legacy(ind, **_):
        return (1.0,)

    with pytest.raises(TypeError, match="return_violation"):
        run(monkeypatch, legacy, (0, 0, 0))
    with pytest.raises(TypeError):  # an evaluator that doesn't accept the keyword at all
        run(monkeypatch, knapsack.eval_ind_kp, (0, 0, 0))


# ---------------------------------------------------------------- real noise models

ITEMS4, CAP4 = {0: (10, 4), 1: (7, 3), 2: (5, 6), 3: (8, 5)}, 9


def run_real(fn, noise, mode, seed, pert_attempts=30, n_flips_mut=1, logger=None, **kwargs):
    random.seed(seed)
    return NoisyBinaryCoLON(pert_attempts, 4, (1.0,), attr_function=binary_attribute, n_flips_mut=n_flips_mut,
                            fitness_function=(fn, dict(items_dict=ITEMS4, capacity=CAP4, noise_intensity=noise,
                                                       penalty=PENALTY)),
                            violation_function=(knap_violation, dict(items_dict=ITEMS4, capacity=CAP4)),
                            comparison_mode=mode, **kwargs)


def perceived_matches_true(result, n_neighbours):
    for opt, st in result["node_stats"].items():
        if st["noisy_feas"] != st["obs"] * result["true_feas"][opt]:
            return False
        if st["nb_noisy_feas"] != st["visits"] * round(result["true_neigh_feas"][opt] * n_neighbours):
            return False
    return True


@pytest.mark.parametrize("mode", MODES)
def test_v1_perceived_feasibility_is_true_feasibility(mode):
    differs = False
    for seed in range(5):
        result = run_real(eval_noisy_kp_v1_penalty, 1.5, mode, seed)
        check_invariants(result, 4)
        assert perceived_matches_true(result, 4)
        differs |= any(st["fit_sum"] / st["obs"] != kp_triple(opt, ITEMS4, CAP4)[0]
                       for opt, st in result["node_stats"].items())
    assert differs, "the value noise never showed in the recorded fitness"


@pytest.mark.parametrize("mode", MODES)
def test_v2_perceived_feasibility_can_disagree(mode):
    results = [run_real(eval_noisy_kp_v2_penalty, 3, mode, seed) for seed in range(5)]
    for result in results:
        check_invariants(result, 4)
    assert not all(perceived_matches_true(result, 4) for result in results)


@pytest.mark.parametrize("mode", MODES)
def test_prior_noise_pairs_value_and_violation_from_one_bitstring(monkeypatch, mode):
    logged, returned = [], []

    class Logger:
        def log_noisy_eval(self, original, noisy, true_fitness, noisy_fitness):
            logged.append(list(noisy))

    def spy(ind, **kwargs):
        out = eval_noisy_kp_1q_prior_bitwise(ind, **kwargs)
        returned.append(out)
        return out

    monkeypatch.setattr(knapsack, "get_active_logger", lambda: Logger())
    result = run_real(spy, 2, mode, seed=3)
    check_invariants(result, 4)
    assert len(logged) == len(returned) > 0
    for noisy_bits, ((fit,), value, viol) in zip(logged, returned):
        true_fit, true_value, true_viol = kp_triple(noisy_bits, ITEMS4, CAP4)
        assert (fit, value, viol) == (true_fit, true_value, true_viol)
    for st in result["node_stats"].values():
        if st["obs"] == 1:
            assert any(fit == st["fit_sum"] and value == st["value_sum"] and int(viol <= 0) == st["noisy_feas"]
                       for (fit,), value, viol in returned)


def test_two_bit_neighbourhoods_are_counted_from_the_terminating_round():
    for mode in MODES:
        result = run_real(eval_noisy_kp_v1_penalty, 1.5, mode, seed=2, n_flips_mut=2)
        check_invariants(result, comb(4, 2))


# ---------------------------------------------------------------- noiseless behaviour

@pytest.mark.parametrize("fn", [eval_noisy_kp_v1_penalty, eval_noisy_kp_v2_penalty, eval_noisy_kp_1q_prior_bitwise],
                         ids=["v1", "v2", "prior"])
@pytest.mark.parametrize("mode", MODES)
def test_noiseless_runs_are_deterministic_and_perceive_the_truth(fn, mode):
    first, second = run_real(fn, 0, mode, seed=7), run_real(fn, 0, mode, seed=7)
    assert first == second
    check_invariants(first, 4)
    assert perceived_matches_true(first, 4)
    for opt, st in first["node_stats"].items():
        fit, value, _ = kp_triple(opt, ITEMS4, CAP4)
        assert st["fit_sum"] == st["obs"] * fit and st["value_sum"] == st["obs"] * value


ITEMS8 = {0: (12, 7), 1: (9, 4), 2: (15, 9), 3: (4, 2), 4: (11, 6), 5: (7, 5), 6: (13, 8), 7: (5, 3)}
CAP8 = 20


def det_kp(ind, items_dict, capacity, penalty=PENALTY, return_violation=False):
    """RNG-free evaluator speaking both conventions, so BinaryCoLON and NoisyBinaryCoLON draw identically."""
    fit, value, viol = kp_triple(tuple(ind), items_dict, capacity, penalty)
    return ((fit,), value, viol) if return_violation else (fit,)


def _both(seed, only_improving, colon_attempts, noisy_attempts):
    common = dict(attr_function=binary_attribute, n_flips_mut=1, n_flips_pert=2,
                  fitness_function=(det_kp, dict(items_dict=ITEMS8, capacity=CAP8)),
                  violation_function=(knap_violation, dict(items_dict=ITEMS8, capacity=CAP8)),
                  only_improving_perturbations=only_improving)
    random.seed(seed)
    colon = BinaryCoLON(colon_attempts, 8, (1.0,), **common)
    random.seed(seed)
    noisy = NoisyBinaryCoLON(noisy_attempts, 8, (1.0,), comparison_mode="deb", **common)
    return colon, noisy


@pytest.mark.parametrize("seed", range(3))
def test_noiseless_deb_equals_binary_colon_when_every_perturbation_is_accepted(seed):
    # BinaryCoLON never descends its last perturbation; NoisyBinaryCoLON does, so it needs one fewer attempt.
    (optima, fitness, edges, opt_feas, _, neigh_feas, visit_count), noisy = _both(seed, False, 12, 11)
    assert noisy["local_optima"] == optima
    assert noisy["edges"] == {(s, d): w for s, d, w in edges}
    assert visits(noisy) == visit_count
    assert [noisy["true_feas"][o] for o in optima] == opt_feas
    assert [noisy["true_neigh_feas"][o] for o in optima] == neigh_feas
    assert [noisy["node_stats"][o]["fit_sum"] / noisy["node_stats"][o]["obs"] for o in optima] == fitness
    check_invariants(noisy, 8)


@pytest.mark.parametrize("seed", range(3))
def test_noiseless_deb_matches_binary_colon_apart_from_rejection_self_loops(seed):
    (optima, _, edges, opt_feas, _, neigh_feas, visit_count), noisy = _both(seed, True, 15, 15)
    assert noisy["local_optima"] == optima
    assert {k: w for k, w in noisy["edges"].items() if k[0] != k[1]} == \
           {(s, d): w for s, d, w in edges if s != d}
    assert [noisy["true_feas"][o] for o in optima] == opt_feas
    assert [noisy["true_neigh_feas"][o] for o in optima] == neigh_feas
    assert all(noisy["node_stats"][o]["visits"] <= visit_count[o] for o in optima)
    check_invariants(noisy, 8)
