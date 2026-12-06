"""SEMO: simple evolutionary multi-objective optimiser Implementaions"""

"""
Expect multi-objective fitness: opt_weights = (w1, w2, ..., wm)
Use negative weights for minimization (DEAP maximizes by default)
"""

# IMPORTS
import random
import math
from noisyvis.common.noise_model import BayesianNoiseVariance, probability_of_dominance
from noisyvis.common.sampling import SampleStats
from .base import OptimisationAlgorithm

# ==============================
# Mutation Functions
# ==============================

def mut_flip_one_bit(individual):
    i = random.randrange(len(individual))
    individual[i] = 1 - individual[i]  # assumes binary
    return (individual,)

# ==============================
# Evolutionary Algorithm Subclasses
# ==============================

class SEMO(OptimisationAlgorithm):
    def __init__(self, **kwargs):
        """
        Basic SEMO implementation
        """
        super().__init__(**kwargs)
        self.gens = 0
        self.evals = 0
        self.name = "SEMO"
        self.type = "SEMO"

        # Register one-bit mutation and (optional) helper
        self.toolbox.register("mutate_one_bit", mut_flip_one_bit)

        # Initialise archive P with a single random solution
        self.initialise_population(pop_size=1)   # P = {x}

    # SEMO archive helpers
    @staticmethod
    def same_genotype(a, b):
        return tuple(a) == tuple(b)

    def dominated_by_archive(self, cand):
        # y' is dominated by any p in P?
        for p in self.population:
            if p.fitness.dominates(cand.fitness):
                return True
        return False

    def prune_dominated_by(self, cand):
        # Remove all p ∈ P that y' dominates
        newP = []
        for p in self.population:
            if cand.fitness.dominates(p.fitness):
                continue
            newP.append(p)
        self.population = newP

    def already_in_archive(self, cand):
        return any(self.same_genotype(cand, p) for p in self.population)

    # perform SEMO generation
    def perform_generation(self):
        # pick parent uniformly from the archive P
        parent = random.choice(self.population)

        # apply one-bit mutation
        offspring = self.toolbox.clone(parent)
        offspring, = self.toolbox.mutate_one_bit(offspring)

        # evaluate offspring
        del offspring.fitness.values
        offspring.fitness.values = self.toolbox.evaluate(offspring)
        self.evals += 1

        # dominance-based archive update
        if self.dominated_by_archive(offspring):
            return  # discard y'
        if self.already_in_archive(offspring):
            return  # y' ∈ P -> do nothing

        # keep only non-dominated
        self.prune_dominated_by(offspring)
        self.population.append(offspring)


class SEMO_resampling(SEMO):
    """
    SEMO with independent fixed resampling
    """

    def __init__(self, num_samples: int = 3, **kwargs):
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError(f"num_samples must be an integer >= 1, got {num_samples!r}")
        # Set before SEMO.__init__, which evaluates the initial solution through initialise_population
        self.num_samples = num_samples
        super().__init__(**kwargs)
        self.name = f"SEMO_resampling(k={num_samples})"
        self.type = "SEMO_resampling"

    def _assess(self, ind) -> SampleStats:
        """
        One independent assessment of ind: num_samples fresh fitness-function calls, the mean of the
        returned objective vectors as ind's fitness, and num_samples evaluations counted. 
        Each call is captured as a sample and the mean is committed as one estimate event in the logger.
        """
        fn, kwargs = self.fitness_function
        if self.eval_log is None:
            samples = [fn(ind, **kwargs) for _ in range(self.num_samples)]
        else:
            samples = [self.eval_log.capture_sample(fn, ind, kwargs) for _ in range(self.num_samples)]
        stats = SampleStats.of(samples)
        if self.eval_log is not None:
            self.eval_log.tag(ind, self.eval_log.commit_estimate(ind, stats.mean))
        ind.fitness.values = stats.mean
        self.evals += self.num_samples
        return stats

    def initialise_population(self, pop_size):
        self.population = self.toolbox.population(n=pop_size)
        # If a starting solution is provided, initialize all individuals with it
        if self.starting_solution is not None:
            for ind in self.population:
                ind[:] = self.starting_solution[:]
        for ind in self.population:
            self._assess(ind)

    def perform_generation(self):
        # 1) pick parent uniformly from archive P; 2) one-bit mutation
        parent = random.choice(self.population)
        offspring = self.toolbox.clone(parent)
        offspring, = self.toolbox.mutate_one_bit(offspring)

        # 3) assess with num_samples fresh evaluations
        del offspring.fitness.values
        self._assess(offspring)

        # 4) dominance-based archive update, as SEMO
        if self.dominated_by_archive(offspring):
            return  # discard y'
        if self.already_in_archive(offspring):
            return  # y' ∈ P -> do nothing
        self.prune_dominated_by(offspring)
        self.population.append(offspring)

    def stop_condition(self) -> bool:
        if self.num_samples == 1:
            return super().stop_condition()
        # A generation costs num_samples evaluations: stop when the next one would exceed the budget
        if self.eval_limit is not None and self.evals + self.num_samples > self.eval_limit:
            self.stop_trigger = 'eval_limit'
            return True
        return super().stop_condition()


class SEMO_accumulative(SEMO):
    """
    SEMO with genotype-pooled accumulative resampling: every assessment (the initial solution and every
    offspring) takes num_samples new fitness-function calls and adds them to the sampling statistics of the
    individual's genotype, kept for every genotype ever assessed (rejected and removed ones included). The
    fitness is the arithmetic mean of all the genotype's observations so far, and SEMO's deterministic
    dominance applies to those means. Parent selection and one-bit mutation are SEMO's own.

    The statistics are the algorithm's own (noisyvis.common.sampling.SampleStats in _genotype_stats); the
    evaluation log, when on, records each new sample and the estimate assigned, with the genotype's previous
    estimate event as its parent, and never supplies either. The stored event id only links provenance.
    Every fitness-function call counts towards the evaluation budget, and a generation is only started if its
    assessment fits within eval_limit.

    Archive. An offspring whose genotype is already archived replaces that member in place (same genotype,
    updated estimate) and the archive is corrected: the member is removed if another member now dominates it,
    otherwise the members it now dominates are removed. The archive is checked for the genotype before
    dominance, so an archived genotype whose estimate worsened never keeps its stale estimate. An offspring of
    a genotype not archived changes no archived estimate and goes through SEMO's own insertion rule. Genotypes
    once rejected or removed are never readmitted from the statistics; they return only by being generated
    again. num_samples=1 does not reproduce SEMO: re-encountered genotypes get pooled estimates.

    Prior noise (x~ != x) is not supported with logging on: the log refuses to pool such samples, so the
    first re-assessment raises EvaluationLogError. Every production MO evaluator is posterior-noise.
    """

    def __init__(self, num_samples: int = 1, **kwargs):
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError(f"num_samples must be an integer >= 1, got {num_samples!r}")
        # Set before SEMO.__init__, which assesses the initial solution through initialise_population
        self.num_samples = num_samples
        # tuple(genes) -> (SampleStats of every observation so far, eval_id of its latest estimate or -1)
        self._genotype_stats = {}
        super().__init__(**kwargs)
        self.name = f"SEMO_accumulative(k={num_samples})"
        self.type = "SEMO_accumulative"

    def _assess(self, ind) -> int:
        """
        One accumulative assessment of ind: num_samples new fitness-function calls added to its genotype's
        statistics (fresh ones for a genotype not seen before), the pooled mean assigned as ind's fitness, and
        num_samples evaluations counted. With logging on, each call is captured as a sample and the mean is
        committed as one estimate event extending the genotype's previous one, which ind is tagged with before
        the fitness is assigned. Returns that eval_id (-1 with logging off).
        """
        key = tuple(ind)
        fn, kwargs = self.fitness_function
        if self.eval_log is None:
            samples = [fn(ind, **kwargs) for _ in range(self.num_samples)]
        else:
            samples = [self.eval_log.capture_sample(fn, ind, kwargs) for _ in range(self.num_samples)]
        previous = self._genotype_stats.get(key)
        stats = SampleStats.of(samples) if previous is None else previous[0].add(samples)
        event = -1
        if self.eval_log is not None:
            parent = -1 if previous is None else previous[1]
            event = self.eval_log.commit_estimate(ind, stats.mean, parent=parent)
            self.eval_log.tag(ind, event)
        ind.fitness.values = stats.mean
        self._genotype_stats[key] = (stats, event)
        self.evals += self.num_samples
        return event

    def _archived_index(self, ind):
        """Index of the archive member with ind's genotype, or None (the archive holds each genotype once)."""
        for i, p in enumerate(self.population):
            if self.same_genotype(ind, p):
                return i
        return None

    def _correct_archive(self, member):
        """
        Restore mutual non-dominance after member's estimate changed. The archive was non-dominated before
        and only member changed, so every new dominance involves member, and member cannot both be dominated
        and dominate another (transitivity): remove it if dominated, else remove what it now dominates.
        """
        if self.dominated_by_archive(member):
            self.population = [p for p in self.population if p is not member]
        else:
            self.prune_dominated_by(member)  # member never dominates itself, so it keeps its place

    def initialise_population(self, pop_size):
        self.population = self.toolbox.population(n=pop_size)
        # If a starting solution is provided, initialize all individuals with it
        if self.starting_solution is not None:
            for ind in self.population:
                ind[:] = self.starting_solution[:]
        for ind in self.population:
            self._assess(ind)

    def perform_generation(self):
        # 1) pick parent uniformly from archive P; 2) one-bit mutation
        parent = random.choice(self.population)
        offspring = self.toolbox.clone(parent)
        offspring, = self.toolbox.mutate_one_bit(offspring)

        # 3) assess: num_samples new evaluations pooled with the genotype's earlier ones
        del offspring.fitness.values
        self._assess(offspring)

        # 4a) genotype already archived: its estimate changed, so replace it in place and correct P
        i = self._archived_index(offspring)
        if i is not None:
            self.population[i] = offspring
            self._correct_archive(offspring)
            return

        # 4b) new to P: no archived estimate changed, SEMO's dominance-based update
        if self.dominated_by_archive(offspring):
            return  # discard y'
        self.prune_dominated_by(offspring)
        self.population.append(offspring)

    def stop_condition(self) -> bool:
        # A generation costs num_samples evaluations: stop when the next one would exceed the budget
        # (for num_samples=1 this is the base evals >= eval_limit)
        if self.eval_limit is not None and self.evals + self.num_samples > self.eval_limit:
            self.stop_trigger = 'eval_limit'
            return True
        return super().stop_condition()


class SEMO_accumulative_recoverable(SEMO_accumulative):
    """
    SEMO_accumulative whose live archive can recover solutions: the archive is always the non-dominated set
    of every genotype evaluated so far, each at its latest pooled estimate, so a genotype once rejected or
    removed returns as soon as the estimates that dominated it change. Sampling, _assess, parent selection,
    one-bit mutation, deterministic dominance, the evaluation budget and logging are SEMO_accumulative's.

    _seen_solutions maps each genotype ever assessed to the individual carrying its latest estimate (the one
    its latest _assess tagged and assigned; never modified afterwards, as SEMO only mutates clones). The
    statistics stay in _genotype_stats. A recovered solution is that stored individual: its fitness and
    provenance tag are its latest estimate event, so recovery needs no evaluation and no new event.

    Rebuild condition. With P = ND(all genotypes at their latest estimates) before a generation, SEMO's own
    insertion keeps it exact when the offspring is a new genotype, or a seen genotype not in P (its earlier
    estimate was dominated, so it was no element's only dominator). Only a change to an archived genotype's
    estimate can free dominated genotypes, so _correct_archive (inherited perform_generation's branch for an
    archived genotype) rebuilds P from _seen_solutions.

    Ordering. A rebuild keeps the surviving archive members in their current order and appends recovered ones
    in first-evaluation order; it draws no RNG and evaluates nothing. Ties are kept, as SEMO keeps them.
    """

    def __init__(self, num_samples: int = 1, **kwargs):
        # Set before SEMO.__init__, whose initialise_population assesses the initial solution through _assess
        self._seen_solutions = {}
        super().__init__(num_samples=num_samples, **kwargs)
        self.name = f"SEMO_accumulative_recoverable(k={num_samples})"
        self.type = "SEMO_accumulative_recoverable"

    def _assess(self, ind) -> int:
        """SEMO_accumulative's assessment; ind then holds its genotype's latest estimate."""
        event = super()._assess(ind)
        self._seen_solutions[tuple(ind)] = ind
        return event

    def _correct_archive(self, member):
        """An archived genotype's estimate changed: rebuild P from every genotype seen."""
        self._rebuild_archive()

    def _rebuild_archive(self):
        """
        P = the non-dominated set of _seen_solutions under Fitness.dominates (built by archive insertion in
        first-evaluation order, O(U * |P|)), survivors in their current order, then recovered ones.
        """
        front = []
        for ind in self._seen_solutions.values():
            if any(f.fitness.dominates(ind.fitness) for f in front):
                continue
            front = [f for f in front if not ind.fitness.dominates(f.fitness)]
            front.append(ind)
        by_key = {tuple(f): f for f in front}
        survivors = [by_key.pop(tuple(p)) for p in self.population if tuple(p) in by_key]
        self.population = survivors + list(by_key.values())


class SEMO_probabilistic(SEMO):
    """
    SEMO with the probabilistic dominance archive of Fieldsend & Everson (CEC 2005). Parent selection and one-bit
    mutation are SEMO's; every assessment (the initial solution and every offspring) is num_samples fresh
    evaluations whose mean is the fitness (independent fixed resampling: never pooled across assessments).

    Noise variance: one inverse-gamma posterior per objective (noisyvis.common.noise_model.BayesianNoiseVariance,
    Eqs. 21-26), updated from every assessment's within-batch scatter, including rejected offspring and
    duplicates, before that offspring's archive decision. It learns only from the observations the algorithm
    obtains: nothing reads the problem's noise settings, true objectives or the evaluation log.

    Archive F, for an assessed offspring x (posterior expected variance from Eq. 26, Gaussian plug-in dominance
    probabilities from Eqs. 11, 15-18):
        x's genotype already in F         rejected (SEMO's uniqueness rule, an adaptation; not from the paper)
        admission, Eq. 8                  admit iff  sum_{z in F} P(z > x)  <  1 - alpha
        removal, Eq. 9 (after admission)  on the snapshot F' = F + [x], remove simultaneously every x' with
                                          sum_{z in F', z is not x'} P(z > x')  >=  alpha
    With alpha > 0.5 the newcomer is never removed (its removal sum is its admission sum < 1 - alpha < alpha), so
    F is never empty. F is not re-examined when only the variance estimate changes, and rejected genotypes return
    only by being generated again and admitted. F may hold members dominated under their sample means.

    Limitation (the paper's continuous model, kept deliberately): an objective with exactly equal means
    contributes Phi(0) = 1/2 however small its estimated variance, so ties on noise-free or discrete objectives
    weaken dominance probabilities.

    Parameters (all configurable): num_samples (>= 2; the paper uses 3, 5 and 30), alpha in (0.5, 1), prior_a and
    prior_b > 0 (the paper discusses only the limit a, b -> 0; the defaults are ours); together these make the
    variance defined at the first comparison (shape prior_a + num_samples - 1 > 1). Every fitness-function call
    counts towards the budget, and a generation is only started if its assessment fits within eval_limit.
    """

    def __init__(self, num_samples: int = 5, alpha: float = 0.95, prior_a: float = 0.001, prior_b: float = 0.001,
                 **kwargs):
        if type(num_samples) is not int or num_samples < 2:
            raise ValueError(f"num_samples must be an integer >= 2 (one sample carries no variance information), "
                             f"got {num_samples!r}")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.5 < alpha < 1:
            raise ValueError(f"alpha must be a number in (0.5, 1), got {alpha!r}")
        weights = tuple(kwargs.get("opt_weights") or ())
        if not weights or not all(math.isfinite(w) and w != 0 for w in weights):
            raise ValueError(f"opt_weights must hold at least one finite non-zero weight, got {weights!r}")
        # Validates prior_a, prior_b > 0; created before SEMO.__init__, which assesses the initial solution. The
        # first comparison follows two assessments, at shape prior_a + (num_samples - 1) > 1 (num_samples >= 2,
        # prior_a > 0): the variance is always defined by then, and expected_variance() raises if it ever is not.
        self.noise_variance = BayesianNoiseVariance(len(weights), prior_a, prior_b)
        self.num_samples = num_samples
        self.alpha = float(alpha)
        super().__init__(**kwargs)
        # a descriptive label; the configuration, not this name, is the record of the parameters
        self.name = f"SEMO_probabilistic(k={num_samples}, α={alpha}, a0={prior_a}, b0={prior_b})"
        self.type = "SEMO_probabilistic"

    def _assess(self, ind) -> SampleStats:
        """
        One independent assessment of ind: num_samples fresh fitness-function calls, their statistics added to the
        noise-variance posterior, their mean assigned as ind's fitness, num_samples evaluations counted. With
        logging on, each call is captured as a sample and the mean committed as one independent estimate event
        that ind is tagged with before the fitness is assigned.
        """
        fn, kwargs = self.fitness_function
        if self.eval_log is None:
            samples = [fn(ind, **kwargs) for _ in range(self.num_samples)]
        else:
            samples = [self.eval_log.capture_sample(fn, ind, kwargs) for _ in range(self.num_samples)]
        stats = SampleStats.of(samples)
        if not all(math.isfinite(v) for v in stats.mean):
            raise ValueError(f"non-finite fitness estimate {stats.mean!r}")
        self.noise_variance.update(stats)
        if self.eval_log is not None:
            self.eval_log.tag(ind, self.eval_log.commit_estimate(ind, stats.mean))
        ind.fitness.values = stats.mean
        ind._sample_stats = stats
        self.evals += self.num_samples
        return stats

    def initialise_population(self, pop_size):
        self.population = self.toolbox.population(n=pop_size)
        # If a starting solution is provided, initialize all individuals with it
        if self.starting_solution is not None:
            for ind in self.population:
                ind[:] = self.starting_solution[:]
        for ind in self.population:
            self._assess(ind)

    def _probability(self, z, x, variance) -> float:
        """P(z dominates x) from their sample means and counts (Eqs. 11, 15-18)."""
        return probability_of_dominance(z.fitness.values, x.fitness.values, z._sample_stats.n,
                                        x._sample_stats.n, variance, self.opt_weights)

    def _admission_sum(self, x, archive, variance) -> float:
        """Eq. 8's left-hand side: sum over the archive of P(z dominates x)."""
        return math.fsum(self._probability(z, x, variance) for z in archive)

    def _removal_mask(self, archive, variance) -> list:
        """Eq. 9 on one archive snapshot: True for each member whose summed probability of being dominated by
        the other members is >= alpha (self-comparisons excluded)."""
        return [math.fsum(self._probability(z, x, variance) for z in archive if z is not x) >= self.alpha
                for x in archive]

    def perform_generation(self):
        # 1) pick parent uniformly from archive F; 2) one-bit mutation
        parent = random.choice(self.population)
        offspring = self.toolbox.clone(parent)
        offspring, = self.toolbox.mutate_one_bit(offspring)

        # 3) assess with num_samples fresh evaluations (this also updates the noise-variance posterior)
        del offspring.fitness.values
        self._assess(offspring)

        # 4) SEMO's genotype uniqueness (adaptation): a genotype already in F is not admitted again
        if self.already_in_archive(offspring):
            return

        # 5) Eq. 8 admission (strict), against F as it stands, with the updated variance estimate
        variance = self.noise_variance.expected_variance()
        if not self._admission_sum(offspring, self.population, variance) < 1 - self.alpha:
            return

        # 6) admit, then Eq. 9 removal (non-strict) decided simultaneously on the post-admission snapshot
        archive = self.population + [offspring]
        remove = self._removal_mask(archive, variance)
        self.population = [x for x, drop in zip(archive, remove) if not drop]

    def stop_condition(self) -> bool:
        # A generation costs num_samples evaluations: stop when the next one would exceed the budget
        if self.eval_limit is not None and self.evals + self.num_samples > self.eval_limit:
            self.stop_trigger = 'eval_limit'
            return True
        return super().stop_condition()
