"""SEMO_probabilistic: Fieldsend & Everson (CEC 2005) probabilistic dominance with Bayesian noise variance.

    estimator    inverse-gamma posteriors per objective (Eqs. 21-26): hand-calculated updates, b/(a-1), only
                 within-batch scatter, undefined means raise, parameter validation
    dominance    Gaussian plug-in probabilities (Eqs. 11, 15-18) against statistics.NormalDist: products, objective
                 directions, unequal sample counts, trade-offs, ties (the documented 1/2 per tied objective) and
                 extreme values
    archive      Eq. 8 (strict) and Eq. 9 (non-strict, summed, self-excluded, simultaneous on the post-admission
                 snapshot) with scripted probabilities; no re-examination when only the variance changes; a member
                 dominated under its sample means is kept and recorded
    algorithm    fixed independent resampling, one posterior update per assessment, budget, reproducibility,
                 logging on and off, variance learning towards the true noise (truth used in assertions only)
    recording    v3 estimates and samples; the variance history replayed from the record with the configured prior
    leakage      the optimiser's inputs are its observations and configuration only
    config       the Hydra algorithm config runs through the MO runner

In-process and small; writes nothing.
"""

from __future__ import annotations

import inspect
import math
import random
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

import noisyvis.algorithms
import noisyvis.common.noise_model as noise_model
import noisyvis.problems
from harness.mo_runs import Counting, cocz_objectives, knapsack, problem, report, rng_state, step_run
from noisyvis.algorithms.multi_objective import SEMO_probabilistic
from noisyvis.algorithms.operators import binary_attribute
from noisyvis.common.noise_model import BayesianNoiseVariance, probability_of_dominance
from noisyvis.common.sampling import SampleStats
from noisyvis.problems.knapsack_mo import mean_weight, noisy_mokp_v1
from noisyvis.results.mo_view import MORunView
from noisyvis.tracking.logger import clear_active_logger, get_active_logger

WORKSPACE = Path(__file__).resolve().parents[1]
PHI = NormalDist().cdf


@pytest.fixture(autouse=True)
def no_active_logger():
    clear_active_logger()
    yield
    assert get_active_logger() is None, "an active logger leaked out of the test"


def make(prob="kp1", log=True, seed=1, fitness=None, fit_params=None, **params):
    """SEMO_probabilistic on the 10-bit knapsack (or another harness problem), constructed as the runner would."""
    fn, problem_params, _, weights, ref_point = problem(prob)
    kwargs = dict(sol_length=knapsack()[0], opt_weights=weights, attr_function=binary_attribute,
                  fitness_function=(fitness or fn, problem_params if fit_params is None else fit_params),
                  ref_point=ref_point, gen_limit=40, log_evaluations=log)
    kwargs.update(params)
    random.seed(seed)
    np.random.seed(seed)
    return SEMO_probabilistic(**kwargs)


def trajectory(algo):
    """Per generation: the population's genotypes and fitness values and the posterior, then counters and RNG."""
    states = []
    step_run(algo, lambda a: states.append(([(tuple(ind), tuple(ind.fitness.values)) for ind in a.population],
                                            a.noise_variance.a, a.noise_variance.b)))
    return states, algo.evals, algo.gens, algo.stop_trigger, rng_state()


# ------------------------------------------------------------------------------ estimator (Eqs. 21-26)

def test_posterior_updates_by_hand():
    est = BayesianNoiseVariance(2, 0.001, 0.001)
    assert not est.defined
    with pytest.raises(ValueError, match="undefined"):
        est.expected_variance()
    est.update(SampleStats.of([(1, 10), (3, 14), (2, 12)]))  # m2 = (2, 8): a += 1, b += (1, 4)
    assert est.a == pytest.approx((1.001, 1.001)) and est.b == pytest.approx((1.001, 4.001))
    assert est.expected_variance() == pytest.approx((1001.0, 4001.0))  # b / (a - 1), each objective its own
    est.update(SampleStats.of([(5, 0), (7, 0)]))  # m2 = (2, 0): a += 0.5, b += (1, 0)
    assert est.a == pytest.approx((1.501, 1.501)) and est.b == pytest.approx((2.001, 4.001))
    assert est.expected_variance() == pytest.approx((2.001 / 0.501, 4.001 / 0.501))
    assert est.n_updates == 2


def test_only_within_batch_scatter_enters():
    """Batches with very different means but the same spread give the posterior of same-mean batches; a single
    observation carries no variance information."""
    far, near = BayesianNoiseVariance(2, 0.5, 0.5), BayesianNoiseVariance(2, 0.5, 0.5)
    far.update(SampleStats.of([(0, 0), (2, 2)]))
    far.update(SampleStats.of([(1000, -500), (1002, -498)]))
    near.update(SampleStats.of([(0, 0), (2, 2)]))
    near.update(SampleStats.of([(0, 0), (2, 2)]))
    assert (far.a, far.b) == (near.a, near.b)
    before = (near.a, near.b)
    near.update(SampleStats.of([(123.0, 4.5)]))
    assert (near.a, near.b) == before and near.n_updates == 3


def test_estimator_validation():
    for bad in ((0, 1, 1), (2, 0, 1), (2, 1, 0), (2, -1, 1), (2, math.nan, 1), (2, 1, math.inf), (2, True, 1)):
        with pytest.raises(ValueError):
            BayesianNoiseVariance(*bad)
    with pytest.raises(ValueError):
        BayesianNoiseVariance(3, 1, 1).update(SampleStats.of([(1, 2), (3, 4)]))


# ------------------------------------------------------------------------------ dominance (Eqs. 11, 15-18)

def test_gaussian_probability_matches_the_normal_cdf():
    # one objective better by 1, one equal: Phi(1 / sqrt(1 + 1)) * Phi(0)
    p = probability_of_dominance((1, 0), (0, 0), 1, 1, (1, 1), (1, 1))
    assert p == pytest.approx(PHI(1 / math.sqrt(2)) * 0.5, rel=1e-12)
    # product over objectives, sample counts in the denominator once each: var * (1/n_a + 1/n_b)
    mean_a, mean_b, var = (3.0, -1.0, 7.5), (2.0, 0.5, 7.0), (2.0, 0.5, 4.0)
    expected = math.prod(PHI((ya - yb) / math.sqrt(v * (1 / 3 + 1 / 7))) for ya, yb, v in zip(mean_a, mean_b, var))
    assert probability_of_dominance(mean_a, mean_b, 3, 7, var, (1, 1, 1)) == pytest.approx(expected, rel=1e-12)


def test_objective_directions():
    """A negative weight (minimisation) flips that objective's difference; magnitudes are ignored."""
    mixed = probability_of_dominance((3, 1), (2, 2), 5, 5, (1, 1), (1.0, -1.0))
    assert mixed == pytest.approx(probability_of_dominance((3, -1), (2, -2), 5, 5, (1, 1), (1, 1)), rel=1e-15)
    assert probability_of_dominance((3, 1), (2, 2), 5, 5, (1, 1), (2.0, -0.5)) == mixed
    minimise = probability_of_dominance((1, 1), (2, 2), 5, 5, (1, 1), (-1, -1))
    assert minimise == pytest.approx(PHI(1 / math.sqrt(0.4)) ** 2, rel=1e-12)


def test_trade_offs_are_not_complementary():
    a_over_b = probability_of_dominance((2, 0), (0, 2), 1, 1, (1, 1), (1, 1))
    b_over_a = probability_of_dominance((0, 2), (2, 0), 1, 1, (1, 1), (1, 1))
    assert a_over_b == pytest.approx(PHI(math.sqrt(2)) * PHI(-math.sqrt(2)), rel=1e-12)
    assert a_over_b == pytest.approx(b_over_a) and a_over_b + b_over_a < 1
    assert probability_of_dominance((5, 5, 5), (5, 5, 5), 4, 4, (1, 1, 1), (1, 1, 1)) == 0.125  # equal: 2^-m


def test_exact_tie_contributes_one_half():
    """The documented limitation of the continuous model: an objective with exactly equal means contributes
    Phi(0) = 1/2 however small the estimated variance, in either direction of optimisation."""
    tiny = (1e-12, 1e-12)
    assert probability_of_dominance((10, 5), (9, 5), 5, 5, tiny, (1, 1)) == 0.5
    assert probability_of_dominance((9, 5), (10, 5), 5, 5, tiny, (1, 1)) == 0.0
    assert probability_of_dominance((10, 5), (9, 5), 5, 5, tiny, (1, -1)) == 0.5


def test_extreme_values_stay_finite():
    tiny = (1e-12,)
    assert probability_of_dominance((1e6,), (0.0,), 1, 1, tiny, (1,)) == 1.0
    assert probability_of_dominance((0.0,), (1e6,), 1, 1, tiny, (1,)) == 0.0
    assert probability_of_dominance((1e300,), (-1e300,), 1, 1, tiny, (1,)) == 1.0
    p = probability_of_dominance((1.0, -1.0), (0.0, 0.0), 1, 1, (1e-300, 1e300), (1, 1))
    assert math.isfinite(p) and 0 <= p <= 1


@pytest.mark.parametrize("args", [
    ((1,), (0,), 1, 1, (0.0,), (1,)),            # zero variance
    ((math.nan,), (0,), 1, 1, (1.0,), (1,)),     # non-finite mean
    ((1,), (0,), 1, 1, (1.0,), (0,)),            # zero weight
    ((1,), (0,), 0, 1, (1.0,), (1,)),            # no observations
    ((1, 2), (0,), 1, 1, (1.0,), (1,)),          # mismatched objectives
])
def test_invalid_dominance_inputs_raise(args):
    with pytest.raises(ValueError):
        probability_of_dominance(*args)


# ------------------------------------------------------------------------------ archive rules (Eqs. 8 and 9)

A, B, C, D = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)


class Scripted:
    """Test evaluator: each genotype returns its scripted samples in order, reported as the production ones do."""

    def __init__(self, samples):
        self.samples = {g: list(ys) for g, ys in samples.items()}

    def __call__(self, individual, **_):
        y = self.samples[tuple(individual)].pop(0)
        report(individual, cocz_objectives(individual), y)
        return y


def scripted_run(start, samples, offspring, probabilities=None, alpha=0.75, k=2):
    """
    A logged 4-bit run (both objectives maximised) from `start` with scripted samples per genotype (k per
    assessment) and scripted offspring. With `probabilities` (a function of (z genotype, x genotype, variance)),
    the dominance probabilities are scripted so the archive rules can be checked at exact thresholds; it asserts
    that no self-comparison is ever made. Generation 0 is observed; advance with step().
    """
    algo = make(prob="cocz1", fitness=Counting(Scripted(samples)), sol_length=4, starting_solution=list(start),
                gen_limit=None, num_samples=k, alpha=alpha)
    script = iter(offspring)

    def mutate(ind):
        ind[:] = next(script)
        return (ind,)

    algo.toolbox.register("mutate_one_bit", mutate)
    if probabilities is not None:
        def scripted(z, x, variance):
            assert z is not x, "self-comparison"
            return probabilities(tuple(z), tuple(x), variance)
        algo._probability = scripted
    algo._observe_generation()
    return algo


def step(algo, n=1):
    for _ in range(n):
        algo.gens += 1
        algo.perform_generation()
        algo._observe_generation()


def genotypes(algo):
    return [tuple(p) for p in algo.population]


def table(entries):
    return lambda z, x, variance: entries.get((z, x), 0.0)


def flat(*genos):
    return {g: [(1.0, 1.0)] * 2 for g in genos}  # zero scatter: the samples do not matter with scripted probabilities


def test_admission_is_strict():
    """alpha = 0.75 so 1 - alpha = 0.25 exactly: a summed probability of exactly 0.25 is rejected, 0.1875 admitted."""
    algo = scripted_run(A, flat(A, B, C), [B, C], table({(A, C): 0.125, (B, C): 0.125}))
    step(algo, 2)
    assert genotypes(algo) == [A, B]
    algo = scripted_run(A, flat(A, B, C), [B, C], table({(A, C): 0.125, (B, C): 0.0625}))
    step(algo, 2)
    assert genotypes(algo) == [A, B, C]
    assert algo._admission_sum(algo.population[0], [], algo.noise_variance.expected_variance()) == 0.0


def test_removal_is_non_strict_and_summed():
    """After C is admitted: A's summed probability of being dominated is exactly 0.75 (removed, >=); B's is 0.5;
    no single probability reaches alpha."""
    probs = {(B, A): 0.5, (C, A): 0.25, (C, B): 0.5}
    algo = scripted_run(A, flat(A, B, C), [B, C], table(probs))
    step(algo, 2)
    assert genotypes(algo) == [B, C]
    assert max(probs.values()) < algo.alpha


def test_removal_is_simultaneous_on_the_post_admission_snapshot():
    """A and B each have summed probability 0.75 on [A, B, C] and are both removed; removing A first would have
    left B at 0.25 and kept it."""
    probs = {(B, A): 0.5, (C, A): 0.25, (A, B): 0.5, (C, B): 0.25}
    algo = scripted_run(A, flat(A, B, C), [B, C], table({(B, A): 0.0, (A, B): 0.0}))
    step(algo)  # B admitted while the probabilities are zero
    algo._probability = lambda z, x, variance: probs.get((tuple(z), tuple(x)), 0.0)
    step(algo)
    assert genotypes(algo) == [C]


def test_variance_changes_alone_do_not_reexamine_the_archive():
    """
    B dominates A with probability 0.8 once the learned variance of objective 0 exceeds 100. A duplicate
    offspring of A with wide scatter pushes it past 100: A is not removed (Eq. 9 only follows an admission), nor
    when C is rejected by Eq. 8; when D is admitted, removal runs with the current variance and A goes. Every
    assessment, rejected and duplicate included, updates the posterior once.
    """
    def probs(z, x, variance):
        if (z, x) == (B, A):
            return 0.8 if variance[0] > 100 else 0.0
        return 0.5 if (z, x) == (A, C) else 0.0

    samples = {A: [(10, 10)] * 2 + [(0, 10), (100, 10)], B: [(11, 9)] * 2, C: [(1, 1)] * 2, D: [(2, 2)] * 2}
    algo = scripted_run(A, samples, [B, A, C, D], probs)
    step(algo)
    assert genotypes(algo) == [A, B] and algo.noise_variance.expected_variance()[0] < 100
    step(algo)  # duplicate A: posterior updated, archive untouched
    variance = algo.noise_variance.expected_variance()
    assert variance[0] > 100 and genotypes(algo) == [A, B]
    assert algo._removal_mask(algo.population, variance) == [True, False]  # would now remove A, but is not asked
    step(algo)  # C rejected by Eq. 8
    assert genotypes(algo) == [A, B]
    step(algo)  # D admitted: Eq. 9 on [A, B, D]
    assert genotypes(algo) == [B, D]
    assert algo.noise_variance.n_updates == 5 and algo.evals == algo.fitness_function[0].calls == 10


def test_a_member_dominated_under_its_sample_means_is_kept_and_recorded():
    """B is far better on objective 0 and only slightly better on objective 1: it is admitted, but A's probability
    of being dominated stays below alpha = 0.95, so the archive keeps A although B dominates it under the means."""
    samples = {A: [(9.9, 9.9), (10.1, 10.1), (10, 10), (10, 10), (10, 10)],
               B: [(19.9, 9.92), (20.1, 10.12), (20, 10.02), (20, 10.02), (20, 10.02)]}
    algo = scripted_run(A, samples, [B], alpha=0.95, k=5)
    step(algo)
    a, b = algo.population
    assert genotypes(algo) == [A, B] and b.fitness.dominates(a.fitness)
    variance = algo.noise_variance.expected_variance()
    assert algo._probability(b, a, variance) < algo.alpha

    view = MORunView(algo.eval_log.finalise())
    snapshot = view.population(1)
    assert list(snapshot.eval_ids) == [0, 1] and sorted(snapshot.noisy_rank.tolist()) == [0, 1]
    assert len(view.current_noisy_front(1).obs_ids) == 1


# ------------------------------------------------------------------------------ algorithm

def test_independent_fixed_resampling_and_one_update_per_assessment():
    algo = make()
    fn = algo.fitness_function[0]
    step_run(algo)
    assessments = algo.gens + 1
    assert fn.calls == algo.evals == 5 * assessments and algo.noise_variance.n_updates == assessments
    view = MORunView(algo.eval_log.finalise())
    assert view.version == 3 and view.n_evals == assessments and view.n_fitness_evals == algo.evals
    np.testing.assert_array_equal(algo.eval_log.finalise()["samples"]["values"],
                                  np.array([y for _, y in fn.log], dtype=float))
    for e in range(view.n_evals):  # never pooled: each estimate is the mean of its own five samples
        assert view.parent(e) == -1 and len(view.new_samples(e)) == 5
        assert tuple(view.event(e).observed) == SampleStats.of(view.new_samples(e)).mean
    for p in algo.population:
        assert tuple(p.fitness.values) == algo.eval_log.observed[algo.eval_log.resolve(p)]


@pytest.mark.parametrize("eval_limit, spent", [(14, 10), (15, 15)])
def test_the_evaluation_budget_is_never_exceeded(eval_limit, spent):
    algo = make(eval_limit=eval_limit, gen_limit=None)
    algo.run()
    assert (algo.evals, algo.fitness_function[0].calls, algo.stop_trigger) == (spent, spent, "eval_limit")


def test_runs_are_reproducible_and_logging_does_not_change_them():
    expected = trajectory(make(log=True))
    assert trajectory(make(log=True)) == expected
    assert trajectory(make(log=False)) == expected


def test_parameters_are_validated_and_named():
    bad = [{"num_samples": 1}, {"num_samples": 0}, {"num_samples": 2.0}, {"num_samples": True},
           {"alpha": 0.5}, {"alpha": 1}, {"alpha": 0.3}, {"alpha": math.nan}, {"alpha": True},
           {"prior_a": 0}, {"prior_a": -1.0}, {"prior_a": math.inf}, {"prior_b": 0}, {"prior_b": math.nan},
           {"opt_weights": (1.0, 0.0)}, {"opt_weights": ()}]
    for params in bad:
        with pytest.raises(ValueError):
            make(log=False, **params)
    algo = make(log=False, num_samples=2, gen_limit=1)  # k=2: defined at the first comparison (a = 1.001)
    algo.run()
    assert algo.noise_variance.a == pytest.approx((1.001, 1.001))
    algo = make(log=False)
    assert (algo.num_samples, algo.alpha) == (5, 0.95)
    assert (algo.noise_variance.n_obj, algo.type) == (2, "SEMO_probabilistic")
    assert algo.name == "SEMO_probabilistic(k=5, α=0.95, a0=0.001, b0=0.001)"


@pytest.mark.parametrize("prob", ["kp1", "cocz1"])
def test_variance_estimate_learns_the_true_noise(prob):
    """Both objectives carry independent Gaussian noise (kp1: sd = noise_intensity * mean item weight; cocz1:
    sd = noise_intensity). After 300 assessments the estimate is within 20% of the truth, which is used only here."""
    algo = make(prob=prob, log=False, gen_limit=299)
    algo.run()
    params = algo.fitness_function[1]
    sd = params["noise_intensity"] * (mean_weight(params["items_dict"]) if prob == "kp1" else 1)
    assert algo.noise_variance.expected_variance() == pytest.approx((sd ** 2, sd ** 2), rel=0.2)


def test_a_noise_free_objective_keeps_the_prior_scale():
    """noisy_mokp_v1 leaves the weight noise-free: every m2 of that objective is zero, so its expected variance is
    exactly prior_b / (a - 1), small and positive; nothing treats the objective specially."""
    _, kp_params, _, _, _ = problem("kp1")
    algo = make(log=False, fitness=noisy_mokp_v1, fit_params=dict(kp_params, noise_intensity=1), gen_limit=50)
    algo.run()
    a, b = algo.noise_variance.a, algo.noise_variance.b
    variance = algo.noise_variance.expected_variance()
    assert b[1] == 0.001 and variance[1] == pytest.approx(0.001 / (a[1] - 1), rel=1e-12) and variance[1] > 0
    assert variance[0] > 1


# ------------------------------------------------------------------------------ recording

def test_variance_history_reconstructs_from_the_record():
    """The posterior at every generation, replayed from the recorded raw samples with the configured prior
    (supplied explicitly, never parsed from the algorithm's name), equals the algorithm's own."""
    prior_a, prior_b, k = 0.002, 0.003, 4
    algo = make(num_samples=k, prior_a=prior_a, prior_b=prior_b)
    history, captured = [], []
    step_run(algo, lambda a: (history.append((a.noise_variance.a, a.noise_variance.b)),
                              captured.append([tuple(p.fitness.values) for p in a.population])))
    view = MORunView(algo.eval_log.finalise())

    replay, done = BayesianNoiseVariance(view.n_obj, prior_a, prior_b), 0
    for g in range(view.n_generations):
        for e in range(done, view.evals_through(g)):
            replay.update(SampleStats.of(view.new_samples(e)))
        done = view.evals_through(g)
        assert (replay.a, replay.b) == history[g], g
        np.testing.assert_array_equal(view.population(g).observed, np.array(captured[g], dtype=float))


# ------------------------------------------------------------------------------ no leakage

FORBIDDEN = ("noise_intensity", "true_obj", "true_fitness", "log_mo_eval", ".observed", "eval_log._",
             "fitness_function[1]", "mean_weight")


def test_the_optimiser_reads_no_privileged_information():
    for source in (inspect.getsource(SEMO_probabilistic), inspect.getsource(noise_model)):
        assert not [token for token in FORBIDDEN if token in source]


class OwnNoise:
    """A test evaluator with its own noise stream that ignores its parameters (noise_intensity included)."""

    def __init__(self):
        self.rng = random.Random(7)
        self.log = []

    def __call__(self, individual, **_):
        true = cocz_objectives(individual)
        y = tuple(t + self.rng.gauss(0, 0.5) for t in true)
        self.log.append(y)
        report(individual, true, y)
        return y


def test_the_estimator_learns_only_from_observations_and_configuration():
    """Declared noise intensities 0 and 7 with identical observations give identical runs and posteriors, and
    the posterior is always the configured prior plus the observed batches."""
    runs = []
    for declared in (0, 7):
        fn = OwnNoise()
        algo = make(prob="cocz1", log=False, fitness=fn, fit_params={"noise_intensity": declared})
        posteriors = []
        step_run(algo, lambda a: posteriors.append((a.noise_variance.a, a.noise_variance.b)))
        replay = BayesianNoiseVariance(2, 0.001, 0.001)
        for i in range(0, len(fn.log), 5):
            replay.update(SampleStats.of(fn.log[i:i + 5]))
        assert (replay.a, replay.b) == posteriors[-1]
        runs.append((posteriors, [tuple(p) for p in algo.population], fn.log))
    assert runs[0] == runs[1]


# ------------------------------------------------------------------------------ config

def test_default_config_runs_through_the_mo_runner():
    from hydra.utils import instantiate  # noqa: F401  (the runner's own dependency)
    from noisyvis.experiments.config.workflows import resolve_mo_config
    from noisyvis.experiments.runner import mo_algo_data_single

    cfg = OmegaConf.create(yaml.safe_load((WORKSPACE / "tests" / "configs" / "mo_knapsack.yaml").read_text()))
    path = WORKSPACE / "configs/defaults/multiobjective/algos/semo_probabilistic.yaml"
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
    assert row["algo_type"] == "SEMO_probabilistic"
    assert (row["n_gens"], row["n_evals"], row["stop_trigger"]) == (3, 20, "gen_limit")
    view = MORunView(row["mo_record"])
    assert view.n_generations == 4 and view.n_fitness_evals == 20 and view.version == 3
