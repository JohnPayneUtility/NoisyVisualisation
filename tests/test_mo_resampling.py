"""SEMO_resampling (independent fixed resampling), SampleStats and the sampled-estimate record (mo_record v3).

    algorithm    SEMO_resampling(k=1) is SEMO exactly; k=3 evaluates the initial solution and every offspring
                 three times, assigns the mean, counts every evaluation and never exceeds eval_limit; logging
                 on and off give the same run; a failing evaluation ends the run without a record
    statistics   SampleStats: Welford means and variances, immutable Chan merges
    recording    one estimate event per assessment carrying the mean, the raw samples and parent -1 beside
                 it, unchanged true fitness and provenance; v2 kept where samples are derivable; v3 validated
    future       a simulated accumulative update (estimate extending its parent, individual re-tagged) keeps
                 both historical states; the passive current-estimate archive recovers dominated genotypes
    dashboard    multi-run budgets count fitness evaluations, not estimate events

In-process and small; writes nothing.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import pytest
from deap import creator

from harness.mo_runs import COCZ_WEIGHTS, Counting, Lab, knapsack, problem, report, rng_state, step_run
from noisyvis.algorithms.multi_objective import SEMO, SEMO_resampling
from noisyvis.algorithms.operators import binary_attribute
from noisyvis.common.pareto import nondominated_mask
from noisyvis.common.sampling import SampleStats
from noisyvis.dashboard import mo_frames
from noisyvis.results.mo_view import MORecordError, MORunView
from noisyvis.tracking.logger import clear_active_logger, get_active_logger
from noisyvis.tracking.mo_logger import EvaluationLogError, MOEvaluationLogger, ProvenanceError


@pytest.fixture(autouse=True)
def no_active_logger():
    clear_active_logger()
    yield
    assert get_active_logger() is None, "an active logger leaked out of the test"


def make(cls, prob="kp1", log=True, seed=1, fitness=None, **params):
    """One MO algorithm on the 10-bit knapsack (or another harness problem), constructed as the runner would."""
    fn, fit_params, true_fitness, weights, ref_point = problem(prob)
    kwargs = dict(sol_length=knapsack()[0], opt_weights=weights, attr_function=binary_attribute,
                  fitness_function=(fitness or fn, fit_params), ref_point=ref_point, gen_limit=30,
                  log_evaluations=log)
    kwargs.update(params)
    random.seed(seed)
    np.random.seed(seed)
    algo = cls(**kwargs)
    algo.test_true_fitness = true_fitness
    return algo


def records_equal(a, b) -> bool:
    """Deep equality of two plain-data records: same keys, values, array dtypes and shapes."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(records_equal(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return (isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=True))
    return type(a) is type(b) and a == b


def trajectory(algo):
    """Per generation: the population's genotypes and fitness values, then the counters and RNG state."""
    states = []
    step_run(algo, lambda a: states.append([(tuple(ind), tuple(ind.fitness.values)) for ind in a.population]))
    return states, algo.evals, algo.gens, algo.stop_trigger, rng_state()


# ------------------------------------------------------------------------------ algorithm

@pytest.mark.parametrize("prob", ["kp1", "prior"])
@pytest.mark.parametrize("log", [True, False])
def test_k1_reproduces_semo(prob, log):
    """num_samples=1: the same evaluations, RNG draws, fitness trajectory, stops and (v2) record as SEMO,
    under posterior and prior noise; only the algorithm's name and type differ."""
    semo = make(SEMO, prob, log, stop_without_improvement_in_gens=5)
    expected = trajectory(semo)  # each run seeds the global RNG at construction: construct and run in turn
    resampled = make(SEMO_resampling, prob, log, stop_without_improvement_in_gens=5, num_samples=1)
    assert trajectory(resampled) == expected
    assert (resampled.name, resampled.type, semo.name) == ("SEMO_resampling(k=1)", "SEMO_resampling", "SEMO")
    if log:
        record = resampled.eval_log.finalise()
        assert record["version"] == 2 and records_equal(record, semo.eval_log.finalise())


def test_fixed_resampling_run():
    """k=3: three fresh evaluations per assessment (initial solution included), the mean assigned and recorded
    as one estimate event beside its raw samples, every evaluation counted, assessments never pooled."""
    algo = make(SEMO_resampling, num_samples=3)
    fn, log = algo.fitness_function[0], algo.eval_log
    assert fn.calls == algo.evals == 3 and len(log) == 1  # the initial solution, resampled

    algo._observe_generation()
    while not algo.stop_condition():
        calls, evals = fn.calls, algo.evals
        algo.gens += 1
        algo.perform_generation()
        assert fn.calls - calls == algo.evals - evals == 3
        algo._observe_generation()
    assert log._staged == [] and len(log._sampled) == len(log)  # every event is a committed estimate

    for ind in algo.population:  # provenance: each member carries its event's estimate
        assert tuple(ind.fitness.values) == log.observed[log.resolve(ind)]

    record = log.finalise()
    view = MORunView(record)
    assert record["version"] == 3
    assert fn.calls == algo.evals == view.n_fitness_evals == 3 * view.n_evals
    assert view.fitness_evals_through(view.n_generations - 1) == algo.evals
    # raw samples: exactly the evaluator's returns, in call order, each of its event's genotype
    np.testing.assert_array_equal(record["samples"]["values"], np.array([y for _, y in fn.log], dtype=float))
    assert all(tuple(view.genotype(view.event(i // 3).orig_geno)) == x for i, (x, _) in enumerate(fn.log))
    repeated = 0
    for e in range(view.n_evals):
        assert tuple(view.event(e).observed) == SampleStats.of(view.new_samples(e)).mean
        assert view.parent(e) == -1 and np.array_equal(view.samples(e), view.new_samples(e))
        repeated += view.event(e).orig_geno in view.events().orig_geno[:e]
    assert repeated > 0, "the run should re-assess some genotype independently"
    # true fitness: the noise-free objectives, once per genotype
    true_fn, true_params = algo.test_true_fitness
    for g in np.unique(view.events().orig_geno):
        bits = [int(b) for b in view.genotype(int(g))]
        assert tuple(view.true_objectives(int(g))) == true_fn(bits, **true_params)


def test_logging_on_and_off_give_the_same_run():
    logged = trajectory(make(SEMO_resampling, log=True))
    assert trajectory(make(SEMO_resampling, log=False)) == logged


@pytest.mark.parametrize("eval_limit", [9, 10])
def test_the_evaluation_budget_is_never_exceeded(eval_limit):
    algo = make(SEMO_resampling, eval_limit=eval_limit, gen_limit=None, num_samples=3)
    algo.run()
    assert (algo.evals, algo.fitness_function[0].calls, algo.stop_trigger) == (9, 9, "eval_limit")


def test_num_samples_is_validated():
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            make(SEMO_resampling, num_samples=bad)


def test_a_failed_evaluation_ends_the_run_without_a_record():
    """The evaluator raises during the first offspring's assessment: the error propagates, only the initial
    assessment is committed and counted, the active logger is restored and no record can be finalised."""
    inner = problem("kp1")[0]

    def failing(individual, **kwargs):
        if inner.calls == 4:
            raise RuntimeError("evaluator failure")
        return inner(individual, **kwargs)

    algo = make(SEMO_resampling, fitness=failing, num_samples=3)
    with pytest.raises(RuntimeError, match="evaluator failure"):
        algo.run()
    assert (len(algo.eval_log), algo.evals, get_active_logger()) == (1, 3, None)
    with pytest.raises(EvaluationLogError):
        algo.eval_log.finalise()


# ------------------------------------------------------------------------------ statistics

def test_sample_stats():
    samples = [(98, 51), (104, 48), (101, 54)]
    stats = SampleStats.of(samples)
    assert (stats.n, stats.mean) == (3, (101.0, 51.0))
    np.testing.assert_allclose(stats.variance(), np.var(samples, axis=0, ddof=1))

    more = stats.add([(99, 50), (102, 52)])
    assert (stats.n, stats.mean) == (3, (101.0, 51.0))  # immutable: the earlier estimate is unchanged
    everything = samples + [(99, 50), (102, 52)]
    assert more.n == 5 and more.mean == pytest.approx((100.8, 51.0))
    np.testing.assert_allclose(more.mean, SampleStats.of(everything).mean)
    np.testing.assert_allclose(more.variance(), np.var(everything, axis=0, ddof=1))

    assert SampleStats.of([(0.1, 7.3)]).mean == (0.1, 7.3)  # exact for one sample ...
    assert SampleStats.of([(0.1, 7.3)] * 4).mean == (0.1, 7.3)  # ... and for identical samples
    with pytest.raises(ValueError):
        SampleStats.of([(0.1, 7.3)]).variance()
    with pytest.raises(ValueError):
        SampleStats.of([])


# ------------------------------------------------------------------------------ future: accumulative estimates

def scripted(samples, true):
    """A test evaluator returning the scripted samples in order, reporting them as the production ones do."""
    script = iter(samples)

    def fn(individual):
        y = next(script)
        report(individual, true, y)
        return y

    return fn


def assess(log, bits_or_ind, samples, true, prior=None, parent=-1):
    """Capture the samples of one estimate, compute it as an algorithm would, commit it and tag the holder."""
    ind = bits_or_ind if hasattr(bits_or_ind, "fitness") else creator.Individual(bits_or_ind)
    fn = scripted(samples, true)
    ys = [log.capture_sample(fn, ind, {}) for _ in samples]
    stats = SampleStats.of(ys) if prior is None else prior.add(ys)
    log.tag(ind, log.commit_estimate(ind, stats.mean, parent=parent))
    ind.fitness.values = stats.mean
    return ind, stats


def test_simulated_accumulative_update_keeps_both_historical_states():
    """Without an accumulative algorithm: an estimate extends its parent with two new samples, the individual
    is re-tagged, and both generations' populations, the parent link and all five samples are reconstructed."""
    log = Lab().log  # knapsack weights: maximise value, minimise weight
    bits, true = [0, 1, 1, 0], (100, 50)
    a, first = assess(log, bits, [(98, 51), (104, 48), (101, 54)], true)
    log.observe_generation(0, [a])
    a, second = assess(log, a, [(99, 50), (102, 52)], true, prior=first, parent=0)
    log.observe_generation(1, [a])
    assert log.resolve(a) == 1

    view = MORunView(log.finalise())
    assert view.version == 3 and (view.n_evals, view.n_fitness_evals) == (2, 5)
    assert list(view.population(0).eval_ids) == [0] and tuple(view.population(0).observed[0]) == (101.0, 51.0)
    assert list(view.population(1).eval_ids) == [1]
    np.testing.assert_allclose(view.population(1).observed[0], (100.8, 51.0))
    assert tuple(view.event(0).observed) == (101.0, 51.0)  # the earlier estimate is immutable
    assert (view.parent(0), view.parent(1)) == (-1, 0)
    np.testing.assert_array_equal(view.new_samples(1), [(99, 50), (102, 52)])
    np.testing.assert_array_equal(view.samples(1), [(98, 51), (104, 48), (101, 54), (99, 50), (102, 52)])
    assert [view.fitness_evals_through(g) for g in range(2)] == [3, 5]
    assert tuple(view.true_objectives(view.event(1).orig_geno)) == true  # one deterministic f(x)

    a.fitness.values = (1.0, 1.0)  # provenance still guards the assigned estimate
    with pytest.raises(ProvenanceError):
        log.resolve(a)


def test_current_estimate_archive_recovers_previously_dominated_genotypes():
    """A (110,110) dominates B (100,100) and C (95,105); a later independent assessment puts A at (90,90), and
    the passive current-estimate archive becomes {B, C}. The historical noisy archive is unchanged."""
    make(SEMO_resampling, prob="cocz1", log=False, num_samples=1)  # creator.Individual with maximise-both weights
    log = MOEvaluationLogger(COCZ_WEIGHTS, (0.0, 0.0))
    A, B, C = [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]
    a, _ = assess(log, A, [(110, 110)], (1, 3))
    assess(log, B, [(100, 100)], (1, 3))  # assessed, then rejected by the live archive
    assess(log, C, [(95, 105)], (1, 3))
    log.observe_generation(0, [a])
    a2, _ = assess(log, A, [(88, 92), (92, 88)], (1, 3))  # independent re-assessment: parent -1, mean (90, 90)
    log.observe_generation(1, [a2])

    view = MORunView(log.finalise())
    geno = {name: log.intern(bits) for name, bits in (("A", A), ("B", B), ("C", C))}
    at = [view.current_estimate_archive(g) for g in range(2)]
    assert list(at[0].geno_ids) == [geno["A"]] and list(at[0].eval_ids) == [0]
    assert sorted(at[1].geno_ids) == sorted([geno["B"], geno["C"]]) and list(at[1].eval_ids) == [1, 2]
    np.testing.assert_array_equal(at[1].observed, [(100, 100), (95, 105)])
    assert at[1].kind == "current_estimate_archive" and view.parent(3) == -1
    historical = view.noisy_archive(1)  # every estimate ever assigned: A's first estimate still dominates
    assert list(historical.eval_ids) == [0]


# ------------------------------------------------------------------------------ record compatibility

@pytest.fixture(scope="module")
def v3_record():
    algo = make(SEMO_resampling, num_samples=3, gen_limit=8)
    algo.run()
    return algo.eval_log.finalise()


def test_records_with_one_sample_per_event_read_as_before():
    algo = make(SEMO)
    algo.run()
    record = algo.eval_log.finalise()
    view = MORunView(record)
    assert record["version"] == 2 and "samples" not in record and "parent" not in record["events"]
    assert view.n_fitness_evals == view.n_evals
    assert all(view.fitness_evals_through(g) == view.evals_through(g) for g in range(view.n_generations))
    for e in range(view.n_evals):
        assert view.parent(e) == -1
        np.testing.assert_array_equal(view.new_samples(e), record["events"]["obs_obj"][e:e + 1])
    # the current-estimate archive of a v2 record: ND of each genotype's latest evaluation
    events = view.events()
    for g in range(view.n_generations):
        n = view.evals_through(g)
        latest = np.array(sorted({int(o): e for e, o in enumerate(events.orig_geno[:n])}.values()))
        keep = nondominated_mask(events.observed[latest] * np.asarray(view.weights))
        assert list(view.current_estimate_archive(g).eval_ids) == list(latest[keep])


def _corrupt(record, how):
    record = copy.deepcopy(record)
    if how == "offsets_not_strictly_increasing":
        record["samples"]["event_offsets"][1] = 0
    elif how == "sample_count_mismatch":
        record["meta"]["n_fitness_evals"] += 1
    elif how == "missing_sample_rows":
        record["samples"]["values"] = record["samples"]["values"][:-1]
    elif how == "non_finite_sample":
        record["samples"]["values"][0, 0] = np.nan
    elif how == "parent_not_earlier":
        record["events"]["parent"][0] = 0
    elif how == "parent_of_another_genotype":
        orig = record["events"]["orig_geno"]
        e = int(np.flatnonzero(orig != orig[0])[0])
        record["events"]["parent"][e] = 0
    elif how == "version_3_without_samples":
        del record["samples"]
    elif how == "version_2_with_samples":
        record["version"] = 2
    return record


@pytest.mark.parametrize("how", ["offsets_not_strictly_increasing", "sample_count_mismatch", "missing_sample_rows",
                                 "non_finite_sample", "parent_not_earlier", "parent_of_another_genotype",
                                 "version_3_without_samples", "version_2_with_samples"])
def test_malformed_version_3_records_are_rejected(v3_record, how):
    MORunView(v3_record)  # the intact record is valid
    with pytest.raises(MORecordError):
        MORunView(_corrupt(v3_record, how))


# ------------------------------------------------------------------------------ dashboard budgets

def test_multi_run_budgets_count_fitness_evaluations():
    """SEMO (one evaluation per generation) beside SEMO_resampling(k=3) (three): at a shared budget each run is
    shown at its latest generation within that many fitness evaluations, not that many estimate events."""
    records = []
    for cls, params in ((SEMO, {}), (SEMO_resampling, {"num_samples": 3})):
        algo = make(cls, gen_limit=20, **params)
        algo.run()
        records.append((algo.name, algo.eval_log.finalise()))
    meta = {"noise": 1.0, "seed": 1, "fit_func": "eval_noisy_kp_v1_mo", "PID": "f1_l-d_kp_10_269",
            "problem_name": "knapsack"}
    df = pd.DataFrame([{**meta, "algo_name": name, "mo_record": record} for name, record in records])
    rows = [{"algo_name": name, "noise": 1.0, "_row": i} for i, (name, _) in enumerate(records)]
    semo, resampled = (mo_frames.row_view(df, i) for i in range(2))

    assert mo_frames.gen_at_budget(semo, 15) == 14  # generation g has spent g + 1 evaluations
    assert mo_frames.gen_at_budget(resampled, 15) == 4  # ... and 3 (g + 1) with k=3
    assert mo_frames.gen_at_budget(resampled, 2) == -1
    resampled_points = set(mo_frames.budget_steps([resampled], "population").tolist())
    assert resampled_points and all(p % 3 == 0 for p in resampled_points)
    assert max(resampled_points) == resampled.n_fitness_evals == 3 * resampled.n_evals

    selection = mo_frames.rank_multi_selection(df, rows, runs=[0, 1], evals=15)
    entries = {entry["row"]: entry for entry in selection["runs"]}
    assert (entries[0]["generation"], entries[0]["n_evals"]) == (14, 15)
    assert (entries[1]["generation"], entries[1]["n_evals"]) == (4, 15)
    assert entries[1]["first_evals"] == 3 and entries[1]["layers"]["n_evals"] == 15
