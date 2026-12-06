"""Bayesian noise-variance estimation and Gaussian probabilistic dominance (Fieldsend & Everson, CEC 2005).

Model (paper Eq. 1): y_j(x) = f_j(x) + eps_j with eps_j ~ N(0, sigma_j^2), independent between objectives and of
constant variance per objective; the variances are unknown and learned from the observations alone.

    BayesianNoiseVariance       one inverse-gamma posterior per objective (Eq. 21, shape-scale), updated from the
                                within-assessment scatter of each independent assessment (Eqs. 23-24):
                                    a_j += (n - 1) / 2        b_j += (n - 1) S_j^2 / 2 = m2_j / 2
                                and read as the posterior expected variance (Eq. 26): b_j / (a_j - 1), defined
                                only when a_j > 1. Only within-batch scatter enters, so differences between the
                                means of different solutions never inflate the estimate.
    probability_of_dominance    P(A dominates B) = prod_j Phi(z_j) (Eq. 11) with the Gaussian plug-in (Eqs. 15-18)
                                    z_j = s_j (mean_A,j - mean_B,j) / sqrt(sigma_j^2 (1/n_A + 1/n_B))
                                where sigma_j^2 is the variance of ONE observation (divided by the sample counts
                                here, once) and s_j = sign(w_j) of the DEAP weight (raw values, any direction).
                                Phi(z) = erfc(-z / sqrt 2) / 2, accurate in both tails.

Limitation, kept deliberately (the paper's continuous model applied literally): an objective on which the two
means are exactly equal contributes Phi(0) = 1/2 however small the estimated variance, so genuinely noise-free or
discrete objectives with exact ties weaken dominance probabilities. Nothing here detects noise-free objectives.

The Student-t marginal (Eqs. 27-28) and the forgetting factor for time-varying noise (Section 2.5) are not
implemented. Standard library only; no RNG, no DEAP, no logger.
"""

import math
from typing import Tuple

from .sampling import SampleStats

_SQRT2 = math.sqrt(2.0)


def _positive_finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return float(value)


class BayesianNoiseVariance:
    """
    Independent inverse-gamma posteriors InvGamma(a_j, b_j) (shape-scale) on the observational noise variance of
    each objective, all starting from the same prior (prior_a, prior_b). Each update() is one independent
    assessment's SampleStats; the posterior after it is the prior of the next.
    """

    def __init__(self, n_obj: int, prior_a: float, prior_b: float):
        if isinstance(n_obj, bool) or not isinstance(n_obj, int) or n_obj < 1:
            raise ValueError(f"n_obj must be an integer >= 1, got {n_obj!r}")
        prior_a = _positive_finite("prior_a", prior_a)
        prior_b = _positive_finite("prior_b", prior_b)
        self.n_obj = n_obj
        self.a: Tuple[float, ...] = (prior_a,) * n_obj
        self.b: Tuple[float, ...] = (prior_b,) * n_obj
        self.n_updates = 0

    def update(self, stats: SampleStats) -> None:
        """Eqs. 23-24 for one assessment of n observations: a_j += (n-1)/2, b_j += m2_j/2 (m2_j = (n-1) S_j^2)."""
        if len(stats.m2) != self.n_obj:
            raise ValueError(f"the assessment has {len(stats.m2)} objectives, expected {self.n_obj}")
        half = (stats.n - 1) / 2
        self.a = tuple(a + half for a in self.a)
        self.b = tuple(b + m2 / 2 for b, m2 in zip(self.b, stats.m2))
        self.n_updates += 1

    @property
    def defined(self) -> bool:
        """Whether the posterior expected variance exists (every a_j > 1)."""
        return all(a > 1 for a in self.a)

    def expected_variance(self) -> Tuple[float, ...]:
        """Eq. 26: E[sigma_j^2 | Y] = b_j / (a_j - 1). Raises unless every a_j > 1 (the mean is undefined)."""
        if not self.defined:
            raise ValueError(f"the posterior expected noise variance is undefined: shape a = {self.a} must exceed 1")
        return tuple(b / (a - 1) for a, b in zip(self.a, self.b))


def probability_of_dominance(mean_a, mean_b, n_a, n_b, noise_variance, weights) -> float:
    """
    P(A dominates B) under independent Gaussian noise: the product over objectives (Eq. 11) of the probability
    that A's true value is better than B's (Eqs. 15-18), with noise_variance the per-observation variance of each
    objective and n_a, n_b the numbers of observations averaged into mean_a and mean_b. weights are DEAP fitness
    weights: positive maximises, negative minimises (their magnitude is ignored). Returns a float in [0, 1].
    """
    m = len(weights)
    if not (len(mean_a) == len(mean_b) == len(noise_variance) == m) or m == 0:
        raise ValueError("mean_a, mean_b, noise_variance and weights need the same number (>= 1) of objectives")
    for name, n in (("n_a", n_a), ("n_b", n_b)):
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"{name} must be an integer >= 1, got {n!r}")
    p = 1.0
    for ya, yb, var, w in zip(mean_a, mean_b, noise_variance, weights):
        if not (math.isfinite(ya) and math.isfinite(yb)):
            raise ValueError(f"means must be finite, got {ya!r} and {yb!r}")
        if not (math.isfinite(var) and var > 0):
            raise ValueError(f"noise variances must be finite and > 0, got {var!r}")
        if not (math.isfinite(w) and w != 0):
            raise ValueError(f"weights must be finite and non-zero, got {w!r}")
        z = math.copysign(1.0, w) * (ya - yb) / math.sqrt(var * (1.0 / n_a + 1.0 / n_b))  # Eq. 18
        p *= 0.5 * math.erfc(-z / _SQRT2)  # Phi(z), Eqs. 15-16
    return p
