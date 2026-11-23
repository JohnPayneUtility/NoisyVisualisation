"""Sampling statistics for fitness estimates built from repeated noisy evaluations.

`SampleStats` holds, per objective, the number of observations, their mean and the sum of squared deviations
about that mean (m2), from which the sample variance follows. It is immutable: adding observations returns a
new object, so an estimate that has been assigned to an individual (and recorded) can never change afterwards.

It depends on nothing but the standard library: no algorithm, no logger, no DEAP. Algorithms own their
statistics; the evaluation log records the samples and the estimate an algorithm assigned, and never computes
either.

    of(samples)         Welford's update over the samples, seeded with the first one, so one sample (or any
                        number of identical samples) gives a mean exactly equal to it
    add(samples)        the statistics of every observation so far plus the new ones (Chan's pairwise merge)
    variance()          m2 / (n - 1) per objective

The m2 increments of successive estimates (new.m2 - old.m2 with new.n - old.n) are what a pooled variance
estimate consumes, so observations are never counted twice.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SampleStats:
    """Count, per-objective mean and per-objective sum of squared deviations of a set of observations."""
    n: int
    mean: Tuple[float, ...]
    m2: Tuple[float, ...]

    @classmethod
    def of(cls, samples) -> "SampleStats":
        """The statistics of one or more observations (objective vectors of equal length)."""
        samples = [tuple(s) for s in samples]
        if not samples:
            raise ValueError("SampleStats needs at least one observation")
        width = len(samples[0])
        if any(len(s) != width for s in samples):
            raise ValueError("every observation must have the same number of objectives")
        mean = [float(v) for v in samples[0]]
        m2 = [0.0] * width
        for n, sample in enumerate(samples[1:], start=2):
            for i, v in enumerate(sample):
                delta = v - mean[i]
                mean[i] += delta / n
                m2[i] += delta * (v - mean[i])
        return cls(len(samples), tuple(mean), tuple(m2))

    def add(self, samples) -> "SampleStats":
        """A new SampleStats over these observations and the new ones; this one is unchanged."""
        other = SampleStats.of(samples)
        if len(other.mean) != len(self.mean):
            raise ValueError("every observation must have the same number of objectives")
        n = self.n + other.n
        mean, m2 = [], []
        for ma, mb, m2a, m2b in zip(self.mean, other.mean, self.m2, other.m2):
            delta = mb - ma
            mean.append(ma + delta * other.n / n)
            m2.append(m2a + m2b + delta * delta * self.n * other.n / n)
        return SampleStats(n, tuple(mean), tuple(m2))

    def variance(self) -> Tuple[float, ...]:
        """The unbiased sample variance of each objective (needs at least two observations)."""
        if self.n < 2:
            raise ValueError("the sample variance needs at least two observations")
        return tuple(m / (self.n - 1) for m in self.m2)
