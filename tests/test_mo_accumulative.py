"""SEMO_accumulative (genotype-pooled accumulative resampling) and its sampled-estimate record (mo_record v3).

    archive      scripted 4-bit runs: a worsening estimate removes the archived genotype it leaves dominated,
                 an improving one removes the members it now dominates, an unchanged dominance keeps the member
                 in place; rejected and removed genotypes keep their statistics and are never readmitted from
                 them, while the passive current-estimate archive (the record's) recovers them
    natural      knapsack runs (k = 1, 3): the live archive stays non-dominated with pooled-mean fitness, every
                 call is counted, logging on and off give the same run, the budget is never exceeded
    recording    one estimate event per assessment carrying the pooled mean, its new samples beside it and its
                 genotype's previous estimate as parent; historical populations keep their earlier estimates

In-process and small; writes nothing.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from harness.mo_runs import Counting, cocz_objectives, knapsack, problem, report, rng_state, step_run
from noisyvis.algorithms.multi_objective import SEMO_accumulative
from noisyvis.algorithms.operators import binary_attribute
from noisyvis.common.sampling import SampleStats
from noisyvis.results.mo_view import MORunView
from noisyvis.tracking.logger import clear_active_logger, get_active_logger


@pytest.fixture(autouse=True)
def no_active_logger():
    clear_active_logger()
    yield
    assert get_active_logger() is None, "an active logger leaked out of the test"


def make(prob="kp1", log=True, seed=1, fitness=None, **params):
    """SEMO_accumulative on the 10-bit knapsack (or another harness problem), constructed as the runner would."""
    fn, fit_params, _, weights, ref_point = problem(prob)
    kwargs = dict(sol_length=knapsack()[0], opt_weights=weights, attr_function=binary_attribute,
                  fitness_function=(fitness or fn, fit_params), ref_point=ref_point, gen_limit=60,
                  log_evaluations=log)
    kwargs.update(params)
    random.seed(seed)
    np.random.seed(seed)
    return SEMO_accumulative(**kwargs)


def trajectory(algo):
    """Per generation: the population's genotypes and fitness values, then the counters and RNG state."""
    states = []
    step_run(algo, lambda a: states.append([(tuple(ind), tuple(ind.fitness.values)) for ind in a.population]))
    return states, algo.evals, algo.gens, algo.stop_trigger, rng_state()


# ------------------------------------------------------------------------------ scripted archive cases

A, B, C, D = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)


class Scripted:
    """Test evaluator: each genotype returns its scripted samples in order, reported as the production ones do."""

    def __init__(self, samples):
        self.samples = {g: list(ys) for g, ys in samples.items()}

    def __call__(self, individual, **_):
        y = self.samples[tuple(individual)].pop(0)
        report(individual, cocz_objectives(individual), y)
        return y


def scripted_run(start, samples, offspring):
    """
    A logged 4-bit SEMO_accumulative (both objectives maximised) whose initial solution is `start`, whose
    evaluator returns the scripted samples per genotype and whose mutation produces the scripted offspring in
    order. Generation 0 is observed; advance with step().
    """
    algo = make(prob="cocz1", fitness=Counting(Scripted(samples)), sol_length=4, starting_solution=list(start),
                gen_limit=None)
    script = iter(offspring)

    def mutate(ind):
        ind[:] = next(script)
        return (ind,)

    algo.toolbox.register("mutate_one_bit", mutate)
    algo._observe_generation()
    return algo


def step(algo):
    algo.gens += 1
    algo.perform_generation()
    algo._observe_generation()


def archive(algo):
    return [(tuple(p), tuple(p.fitness.values)) for p in algo.population]


def stats_of(algo, genotype):
    stats, event = algo._genotype_stats[genotype]
    return stats.n, stats.mean, event


def test_worsening_estimate_removes_the_dominated_member():
    """A (110,100) and B (100,110) are both archived; A's second sample (70,80) pools to (90,90), which B
    dominates, so A is removed. The new event extends A's first one; generation 1 still shows A at (110,100)."""
    algo = scripted_run(A, {A: [(110, 100), (70, 80)], B: [(100, 110)]}, [B, A])
    step(algo)
    assert archive(algo) == [(A, (110.0, 100.0)), (B, (100.0, 110.0))]
    step(algo)
    assert archive(algo) == [(B, (100.0, 110.0))]
    assert stats_of(algo, A) == (2, (90.0, 90.0), 2)
    assert algo.evals == algo.fitness_function[0].calls == 3

    view = MORunView(algo.eval_log.finalise())
    assert view.version == 3 and (view.n_evals, view.n_fitness_evals) == (3, 3)
    assert [view.parent(e) for e in range(3)] == [-1, -1, 0]
    np.testing.assert_array_equal(view.new_samples(2), [(70, 80)])
    np.testing.assert_array_equal(view.samples(2), [(110, 100), (70, 80)])
    assert tuple(view.event(2).observed) == (90.0, 90.0) and tuple(view.event(0).observed) == (110.0, 100.0)
    assert list(view.population(1).eval_ids) == [0, 1]
    np.testing.assert_array_equal(view.population(1).observed, [(110, 100), (100, 110)])
    assert list(view.population(2).eval_ids) == [1]


def test_improving_estimate_removes_members_it_now_dominates():
    """Archive [C (130,90), A (100,100), B (95,105)]; A's second sample (120,120) pools to (110,110), which
    dominates B but not C: the archive becomes [C, A], A keeping its place."""
    algo = scripted_run(C, {C: [(130, 90)], A: [(100, 100), (120, 120)], B: [(95, 105)]}, [A, B, A])
    step(algo)
    step(algo)
    assert [g for g, _ in archive(algo)] == [C, A, B]
    step(algo)
    assert archive(algo) == [(C, (130.0, 90.0)), (A, (110.0, 110.0))]
    assert algo.eval_log.resolve(algo.population[1]) == 3
    view = MORunView(algo.eval_log.finalise())
    assert view.parent(3) == 1 and list(view.population(3).eval_ids) == [0, 3]


def test_duplicate_update_without_dominance_change_updates_in_place():
    """A's second sample (112,100) pools to (111,100): still non-dominated beside B, so the archive keeps both
    in their order, A now carrying (and resolving to) the new estimate; the earlier event is unchanged."""
    algo = scripted_run(A, {A: [(110, 100), (112, 100)], B: [(100, 110)]}, [B, A])
    step(algo)
    step(algo)
    assert archive(algo) == [(A, (111.0, 100.0)), (B, (100.0, 110.0))]
    assert [algo.eval_log.resolve(p) for p in algo.population] == [2, 1]
    view = MORunView(algo.eval_log.finalise())
    assert list(view.population(1).eval_ids) == [0, 1] and list(view.population(2).eval_ids) == [2, 1]
    assert tuple(view.event(0).observed) == (110.0, 100.0) and view.parent(2) == 0


def test_rejected_genotype_keeps_its_statistics_and_is_not_readmitted():
    """
    D (90,90) is rejected; A falls to (90,90) and is removed; B falls to (80,90). By latest estimates A and D
    are now non-dominated (the passive current-estimate archive is {A, D}) but the live archive stays [B]:
    nothing is readmitted from the statistics. D, generated again, pools (110,110) with its kept sample to
    (100,100) and enters by SEMO's rule, removing B.
    """
    samples = {A: [(110, 100), (70, 80)], B: [(100, 110), (60, 70)], D: [(90, 90), (110, 110)]}
    algo = scripted_run(A, samples, [B, D, A, B, D])
    step(algo)
    step(algo)
    assert [g for g, _ in archive(algo)] == [A, B]  # D rejected ...
    assert stats_of(algo, D) == (1, (90.0, 90.0), 2)  # ... its statistics kept
    step(algo)
    assert archive(algo) == [(B, (100.0, 110.0))]  # A removed
    step(algo)
    assert archive(algo) == [(B, (80.0, 90.0))]  # A and D not readmitted
    step(algo)
    assert stats_of(algo, D) == (2, (100.0, 100.0), 5)
    assert archive(algo) == [(D, (100.0, 100.0))]

    view = MORunView(algo.eval_log.finalise())
    geno = {name: algo.eval_log.intern(g) for name, g in (("A", A), ("B", B), ("D", D))}
    passive = view.current_estimate_archive(4)
    assert sorted(passive.geno_ids) == sorted([geno["A"], geno["D"]]) and list(passive.eval_ids) == [2, 3]
    assert list(view.population(4).eval_ids) == [4]  # the live archive at generation 4: B only
    assert view.parent(5) == 2
    np.testing.assert_array_equal(view.samples(5), [(90, 90), (110, 110)])


# ------------------------------------------------------------------------------ natural runs

@pytest.mark.parametrize("k", [1, 3])
def test_invariants_every_generation(k):
    """After every generation: a mutually non-dominated archive of distinct genotypes, each member carrying its
    genotype's pooled mean, and every fitness-function call counted once in the statistics."""
    algo = make(num_samples=k)
    fn = algo.fitness_function[0]

    def check(a):
        pop = a.population
        assert len({tuple(p) for p in pop}) == len(pop)
        assert not any(q.fitness.dominates(p.fitness) for p in pop for q in pop)
        for p in pop:
            assert tuple(p.fitness.values) == a._genotype_stats[tuple(p)][0].mean
        assert a.evals == fn.calls == sum(s.n for s, _ in a._genotype_stats.values())

    step_run(algo, check)
    assert any(s.n > k for s, _ in algo._genotype_stats.values()), "the run should re-encounter some genotype"


@pytest.mark.parametrize("k", [1, 3])
def test_record_matches_the_algorithm(k):
    """
    Replaying the evaluator's calls in order (k per assessment, pooled per genotype with SampleStats) gives
    each event's estimate exactly, its parent (the genotype's previous estimate) and its new samples; the
    record holds each call once, and each recorded population keeps the estimates it carried then.
    """
    algo = make(num_samples=k)
    fn = algo.fitness_function[0]
    seen = []
    step_run(algo, lambda a: seen.append([tuple(p.fitness.values) for p in a.population]))
    record = algo.eval_log.finalise()
    view = MORunView(record)

    assert view.version == 3 and view.n_fitness_evals == algo.evals == fn.calls == k * view.n_evals
    np.testing.assert_array_equal(record["samples"]["values"], np.array([y for _, y in fn.log], dtype=float))
    pooled, last = {}, {}
    for e in range(view.n_evals):
        calls = fn.log[e * k:(e + 1) * k]
        x = calls[0][0]
        assert all(g == x for g, _ in calls) and tuple(view.genotype(view.event(e).orig_geno)) == x
        ys = [y for _, y in calls]
        pooled[x] = SampleStats.of(ys) if x not in pooled else pooled[x].add(ys)
        assert tuple(view.event(e).observed) == pooled[x].mean
        assert view.parent(e) == last.get(x, -1)
        last[x] = e
        np.testing.assert_array_equal(view.new_samples(e), ys)
        assert len(view.samples(e)) == pooled[x].n
        np.testing.assert_allclose(view.samples(e).mean(axis=0), view.event(e).observed)
    assert {x: (s, last[x]) for x, s in pooled.items()} == algo._genotype_stats
    assert any(view.parent(e) >= 0 for e in range(view.n_evals))

    for g, fitnesses in enumerate(seen):  # historical populations are unchanged by later estimates
        np.testing.assert_array_equal(view.population(g).observed, np.array(fitnesses, dtype=float))
    for p in algo.population:
        assert tuple(p.fitness.values) == algo.eval_log.observed[algo.eval_log.resolve(p)]


@pytest.mark.parametrize("k", [1, 3])
def test_logging_on_and_off_give_the_same_run(k):
    logged = make(num_samples=k, log=True)
    expected = trajectory(logged)
    unlogged = make(num_samples=k, log=False)
    assert trajectory(unlogged) == expected
    assert {g: s for g, (s, _) in unlogged._genotype_stats.items()} == \
        {g: s for g, (s, _) in logged._genotype_stats.items()}
    assert all(event == -1 for _, event in unlogged._genotype_stats.values())


@pytest.mark.parametrize("k, eval_limit, spent", [(3, 9, 9), (3, 10, 9), (1, 10, 10)])
def test_the_evaluation_budget_is_never_exceeded(k, eval_limit, spent):
    algo = make(num_samples=k, eval_limit=eval_limit, gen_limit=None)
    algo.run()
    assert (algo.evals, algo.fitness_function[0].calls, algo.stop_trigger) == (spent, spent, "eval_limit")


def test_num_samples_is_validated_and_named():
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            make(num_samples=bad)
    algo = make(num_samples=2, log=False)
    assert (algo.name, algo.type) == ("SEMO_accumulative(k=2)", "SEMO_accumulative")
    assert make(log=False).num_samples == 1
