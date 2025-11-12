from __future__ import annotations

from collections.abc import Generator, Iterable
from dataclasses import dataclass, field
from functools import cache
from copy import copy
import numpy as np
import numpy.typing as npt


@cache
def binomial_coefficient(a: int, b: int) -> int:
    if b > a:
        return 0
    if a == 0:
        return 1
    if b == a:
        return 1
    return binomial_coefficient(a-1, b-1) + binomial_coefficient(a-1, b)


@cache
def factorial(n: int) -> int:
    if n == 0:
        return 1
    return n * factorial(n - 1)


def product(iter: Iterable[int]) -> int:
    n = 1
    for item in iter:
        n *= item
    return n


MAX_HAND: npt.NDArray[np.uint64] = np.array([4] * 9 + [16], dtype=np.uint64)


@dataclass
class Hand:
    n_cards: int = 0
    score: int = 0
    counts: npt.NDArray[np.uint64] = field(default_factory=lambda: np.array([0]*10, dtype=np.uint64))

    def __hash__(self) -> int:
        return hash(tuple(self.counts))
        # h = 0
        # for (i, n) in enumerate(self.counts):
        #     h += n << (2 * i)
        # return h

    def __eq__(self, other) -> bool:
        return (self.counts == other.counts).all()

    def draw(self) -> Generator[tuple[int, Hand]]:
        """Generates new hands with multiplicity."""
        for i in range(len(self.counts)):
            n = self.counts[i]
            m = MAX_HAND[i]
            if n < m:
                c = copy(self.counts)
                c[i] += 1
                yield (m - n, Hand(self.n_cards + 1, self.score + i + 1, c))


@dataclass
class Histogram:
    data: npt.NDArray[np.float64] = field(default_factory=lambda: np.array([], dtype=np.float64))

    @staticmethod
    def singleton(n: int) -> Histogram:
        data = np.zeros(n+1, dtype=np.float64)
        data[-1] = 1
        return Histogram(data)

    def __add__(self, other: Histogram) -> Histogram:
        max_size = max(len(self.data), len(other.data))
        new_data = np.zeros(max_size, dtype=np.float64)
        new_data[:len(self.data)] += self.data
        new_data[:len(other.data)] += other.data
        return Histogram(new_data)

    def __rmul__(self, factor: float | int) -> Histogram:
        return Histogram(self.data * factor)


@cache
def count_paths(x: int, h: Hand) -> Histogram:
    if h.score >= x:
        return Histogram.singleton(h.n_cards)
    else:
        return (1.0 / (52 - h.n_cards)) * sum((m * count_paths(x, h2) for (m, h2) in h.draw()), Histogram())


