"""SEMO_accumulative_recoverable: SEMO_accumulative whose live archive is ND(every genotype seen, latest estimates).

    recovery     scripted 4-bit runs: rejected genotypes return when their dominator's estimate worsens, a
                 removed member returns, a still-dominated genotype stays out, survivors keep their order and
                 recovered genotypes follow in first-evaluation order; rebuilds happen only when an archived
                 genotype is re-assessed and never evaluate anything
    natural      knapsack and COCZ runs: the archive is the ND set of the seen store at every generation, its
                 members are the stored latest-estimate individuals, every call is counted; logging on and off
                 give the same run; the budget is never exceeded
    recording    the live archive's genotypes equal MORunView.current_estimate_archive's at every generation;
                 recovered members resolve to their existing latest estimate events; history is unchanged
    config       the Hydra algorithm config runs through the MO runner

In-process and small; writes nothing.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

import noisyvis.algorithms
import noisyvis.problems
from harness.mo_runs import Counting, cocz_objectives, knapsack, problem, report, rng_state, step_run
from noisyvis.algorithms.multi_objective import SEMO_accumulative, SEMO_accumulative_recoverable
from noisyvis.algorithms.operators import binary_attribute
from noisyvis.common.pareto import nondominated_mask
from noisyvis.common.sampling import SampleStats
from noisyvis.results.mo_view import MORunView
from noisyvis.tracking.logger import clear_active_logger, get_active_logger

WORKSPACE = Path(__file__).resolve().parents[1]
RECOVERABLE = SEMO_accumulative_recoverable


@pytest.fixture(autouse=True)
def no_active_logger():
    clear_active_logger()
    yield
    assert get_active_logger() is None, "an active logger leaked out of the test"


def make(cls=RECOVERABLE, prob="kp1", log=True, seed=1, fitness=None, **params):
    """One accumulative SEMO on the 10-bit knapsack (or another harness problem), constructed as the runner would."""
    fn, fit_params, _, weights, ref_point = problem(prob)
    kwargs = dict(sol_length=knapsack()[0], opt_weights=weights, attr_function=binary_attribute,
                  fitness_function=(fitness or fn, fit_params), ref_point=ref_point, gen_limit=100,
                  log_evaluations=log)
    kwargs.update(params)
    random.seed(seed)
    np.random.seed(seed)
    return cls(**kwargs)


def trajectory(algo):
    """Per generation: the population's genotypes and fitness values, then the counters and RNG state."""
    states = []
    step_run(algo, lambda a: states.append([(tuple(ind), tuple(ind.fitness.values)) for ind in a.population]))
    return states, algo.evals, algo.gens, algo.stop_trigger, rng_state()


# ------------------------------------------------------------------------------ scripted recovery

A, B, C, D, E = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 0, 0)


class Scripted:
    """Test evaluator: each genotype returns its scripted samples in order, reported as the production ones do."""

    def __init__(self, samples):
        self.samples = {g: list(ys) for g, ys in samples.items()}

    def __call__(self, individual, **_):
        y = self.samples[tuple(individual)].pop(0)
        report(individual, cocz_objectives(individual), y)
        return y


def scripted_run(start, samples, offspring, cls=RECOVERABLE):
    """A logged 4-bit run (both objectives maximised) from `start`, with scripted samples per genotype and
    scripted offspring; generation 0 is observed, advance with step()."""
    algo = make(cls, prob="cocz1", fitness=Counting(Scripted(samples)), sol_length=4,
                starting_solution=list(start), gen_limit=None)
    script = iter(offspring)

    def mutate(ind):
        ind[:] = next(script)
        return (ind,)

    algo.toolbox.register("mutate_one_bit", mutate)
    algo._observe_generation()
    return algo


def step(algo, n=1):
    for _ in range(n):
        algo.gens += 1
        algo.perform_generation()
        algo._observe_generation()


def archive(algo):
    return [(tuple(p), tuple(p.fitness.values)) for p in algo.population]


def resolved(algo):
    return [algo.eval_log.resolve(p) for p in algo.population]


def test_rejected_genotypes_return_when_their_dominator_worsens():
    """A (110,110) dominates B (100,105) and C (105,100), both rejected; A's second sample (70,70) pools to
    (90,90) and the archive becomes [B, C] at their original estimates, with no evaluation. SEMO_accumulative,
    on the same script, keeps [A]."""
    script = ({A: [(110, 110), (70, 70)], B: [(100, 105)], C: [(105, 100)]}, [B, C, A])
    algo = scripted_run(A, *script)
    step(algo, 2)
    assert archive(algo) == [(A, (110.0, 110.0))]
    step(algo)
    assert archive(algo) == [(B, (100.0, 105.0)), (C, (105.0, 100.0))]
    assert resolved(algo) == [1, 2]
    assert len(algo.eval_log) == algo.fitness_function[0].calls == algo.evals == 4
    view = MORunView(algo.eval_log.finalise())
    assert list(view.population(3).eval_ids) == [1, 2] and list(view.population(2).eval_ids) == [0]

    irreversible = scripted_run(A, *script, cls=SEMO_accumulative)
    step(irreversible, 3)
    assert archive(irreversible) == [(A, (90.0, 90.0))]


def test_a_removed_member_returns_when_its_dominator_worsens():
    algo = scripted_run(A, {A: [(100, 100)], B: [(110, 110), (70, 70)]}, [B, B])
    step(algo)
    assert archive(algo) == [(B, (110.0, 110.0))]  # A removed
    step(algo)
    assert archive(algo) == [(A, (100.0, 100.0))] and resolved(algo) == [0]
    assert algo._genotype_stats[A][0].n == 1 and algo.fitness_function[0].calls == 3
    view = MORunView(algo.eval_log.finalise())
    assert list(view.population(2).eval_ids) == [0] and view.parent(2) == 1


def test_a_genotype_still_dominated_is_not_recovered():
    """After A falls to (90,90), E (95,95) is still dominated (by the recovered B), so it stays out."""
    algo = scripted_run(A, {A: [(110, 110), (70, 70)], B: [(100, 105)], E: [(95, 95)]}, [B, E, A])
    step(algo, 3)
    assert archive(algo) == [(B, (100.0, 105.0))]
    assert E in algo._seen_solutions and algo._genotype_stats[E][0].n == 1


def test_rebuild_keeps_survivors_first_then_recovered_in_first_evaluation_order():
    """[C (130,90), A (110,110)] with B (100,105) and D (105,100) rejected; A falls to (90,90), which C
    dominates: the archive becomes [C, B, D]."""
    samples = {C: [(130, 90)], A: [(110, 110), (70, 70)], B: [(100, 105)], D: [(105, 100)]}
    algo = scripted_run(C, samples, [A, B, D, A])
    step(algo, 3)
    assert [g for g, _ in archive(algo)] == [C, A]
    step(algo)
    assert [g for g, _ in archive(algo)] == [C, B, D] and resolved(algo) == [0, 2, 3]


def test_rebuilds_only_when_an_archived_genotype_is_reassessed():
    """A new genotype and a re-encountered rejected one go through SEMO's insertion; only re-assessing an
    archived genotype rebuilds, and a rebuild makes no evaluation."""
    samples = {A: [(110, 100)], B: [(100, 90), (120, 120), (110, 105)], C: [(50, 200)]}
    algo = scripted_run(A, samples, [B, B, B, C])
    fn, rebuilds, original = algo.fitness_function[0], [], algo._rebuild_archive

    def spy():
        calls = fn.calls
        original()
        assert fn.calls == calls
        rebuilds.append(algo.gens)

    algo._rebuild_archive = spy
    step(algo)
    assert archive(algo) == [(A, (110.0, 100.0))] and rebuilds == []  # B rejected
    step(algo)
    assert archive(algo) == [(B, (110.0, 105.0))] and rebuilds == []  # B re-encountered: inserted, A pruned
    assert algo._genotype_stats[B][0].n == 2 and algo._genotype_stats[B][1] == 2
    step(algo)
    assert archive(algo) == [(B, (110.0, 105.0))] and rebuilds == [3]  # archived B re-assessed
    step(algo)
    assert [g for g, _ in archive(algo)] == [B, C] and rebuilds == [3]  # new genotype
    view = MORunView(algo.eval_log.finalise())
    assert [view.parent(e) for e in range(5)] == [-1, -1, 1, 2, -1]
    np.testing.assert_array_equal(view.samples(3), [(100, 90), (120, 120), (110, 105)])


# ------------------------------------------------------------------------------ natural runs

NATURAL = [("kp1", 1), ("kp1", 3), ("cocz1", 1)]


def check_invariants(algo):
    """The archive is ND(seen store) as a genotype set, its members are the stored latest-estimate individuals
    with their pooled means, and every fitness-function call is in the statistics exactly once."""
    keys = [tuple(p) for p in algo.population]
    assert len(set(keys)) == len(keys)
    seen = list(algo._seen_solutions.values())
    mask = nondominated_mask([s.fitness.wvalues for s in seen])
    assert set(keys) == {tuple(s) for s, keep in zip(seen, mask) if keep}
    assert set(algo._seen_solutions) == set(algo._genotype_stats)
    for p, key in zip(algo.population, keys):
        assert algo._seen_solutions[key] is p
        assert tuple(p.fitness.values) == algo._genotype_stats[key][0].mean
    assert algo.evals == algo.fitness_function[0].calls == sum(s.n for s, _ in algo._genotype_stats.values())


@pytest.mark.parametrize("prob, k", NATURAL)
def test_invariants_every_generation(prob, k):
    step_run(make(prob=prob, num_samples=k), check_invariants)


@pytest.mark.parametrize("prob, k", NATURAL)
def test_live_archive_matches_the_passive_current_estimate_archive(prob, k):
    """At every generation the live archive's genotype set is the record's current-estimate archive's; members
    resolve to their latest estimates; recorded populations, samples and parents are as the run made them."""
    algo = make(prob=prob, num_samples=k)
    fn = algo.fitness_function[0]
    live = []
    step_run(algo, lambda a: live.append(([tuple(p) for p in a.population],
                                          [tuple(p.fitness.values) for p in a.population])))
    record = algo.eval_log.finalise()
    view = MORunView(record)
    assert view.n_generations == len(live)
    for g, (genotypes, fitnesses) in enumerate(live):
        passive = view.current_estimate_archive(g)
        assert set(genotypes) == {tuple(int(b) for b in view.genotype(int(i))) for i in passive.geno_ids}, g
        np.testing.assert_array_equal(view.population(g).observed, np.array(fitnesses, dtype=float))
    for p in algo.population:
        assert tuple(p.fitness.values) == algo.eval_log.observed[algo.eval_log.resolve(p)]

    np.testing.assert_array_equal(record["samples"]["values"], np.array([y for _, y in fn.log], dtype=float))
    pooled, last = {}, {}
    for e in range(view.n_evals):
        calls = fn.log[e * k:(e + 1) * k]
        x, ys = calls[0][0], [y for _, y in calls]
        pooled[x] = SampleStats.of(ys) if x not in pooled else pooled[x].add(ys)
        assert tuple(view.event(e).observed) == pooled[x].mean and view.parent(e) == last.get(x, -1)
        last[x] = e
    assert view.n_fitness_evals == algo.evals == fn.calls == k * view.n_evals


@pytest.mark.parametrize("k", [1, 3])
def test_logging_on_and_off_give_the_same_deterministic_run(k):
    expected = trajectory(make(num_samples=k, log=True))
    assert trajectory(make(num_samples=k, log=True)) == expected  # seeded: deterministic, rebuilds draw no RNG
    unlogged = make(num_samples=k, log=False)
    assert trajectory(unlogged) == expected
    assert all(event == -1 for _, event in unlogged._genotype_stats.values())


@pytest.mark.parametrize("eval_limit", [9, 10])
def test_the_evaluation_budget_is_never_exceeded(eval_limit):
    algo = make(num_samples=3, eval_limit=eval_limit, gen_limit=None)
    algo.run()
    assert (algo.evals, algo.fitness_function[0].calls, algo.stop_trigger) == (9, 9, "eval_limit")


def test_num_samples_is_validated_and_named():
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            make(num_samples=bad)
    algo = make(num_samples=2, log=False)
    assert (algo.name, algo.type) == ("SEMO_accumulative_recoverable(k=2)", "SEMO_accumulative_recoverable")
    assert make(log=False).num_samples == 1


# ------------------------------------------------------------------------------ config

def test_default_config_runs_through_the_mo_runner():
    from hydra.utils import instantiate  # noqa: F401  (the runner's own dependency)
    from noisyvis.experiments.config.workflows import resolve_mo_config
    from noisyvis.experiments.runner import mo_algo_data_single

    cfg = OmegaConf.create(yaml.safe_load((WORKSPACE / "tests" / "configs" / "mo_knapsack.yaml").read_text()))
    path = WORKSPACE / "configs/defaults/multiobjective/algos/semo_accumulative_recoverable.yaml"
    cfg.algo = OmegaConf.create(yaml.safe_load(path.read_text())["algo"])
    cfg.run.max_gens = 3
    cfg.run.eval_limit = None
    cfg = resolve_mo_config(cfg)

    algo_params = {
        "sol_length": cfg.problem.dimensions,
        "opt_weights": tuple(cfg.problem.weights),
        "eval_limit": cfg.run.eval_limit,
        "attr_function": getattr(noisyvis.algorithms, cfg.problem.attr_function),
        "starting_solution": None,
        "target_stop": None,
        "gen_limit": cfg.run.max_gens,
        "stop_without_improvement_in_gens": None,
        "fitness_function": (getattr(noisyvis.problems, cfg.problem.fitness_fn), dict(cfg.problem.fitness_params)),
        "ref_point": cfg.problem.get("ref_point", None),
        "verbose_rate": 0,
    }
    prob_info = {key: None for key in ("name", "type", "goal", "dimensions", "opt_global", "mean_value",
                                       "mean_weight", "PID", "experiment_name", "experiment_description")}
    row = mo_algo_data_single(prob_info, cfg.algo.init_args, algo_params, seed=1)
    assert (row["algo_type"], row["algo_name"]) == ("SEMO_accumulative_recoverable",
                                                    "SEMO_accumulative_recoverable(k=1)")
    assert (row["n_gens"], row["n_evals"], row["stop_trigger"]) == (3, 4, "gen_limit")
    view = MORunView(row["mo_record"])
    assert view.n_generations == 4 and view.n_fitness_evals == 4
