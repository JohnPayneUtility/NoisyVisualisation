"""SEMO: simple evolutionary multi-objective optimiser Implementaions"""

"""
Expect multi-objective fitness: opt_weights = (w1, w2, ..., wm)
Use negative weights for minimization (DEAP maximizes by default)
"""

# IMPORTS
import random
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
