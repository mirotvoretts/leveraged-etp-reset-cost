"""Sharp bounds for a peak reset under a two-state terminal law.

All prices are multiples of the previous close. Costs are fractions of
initial wealth unless the output label explicitly ends with _pp.
"""

import dataclasses
import itertools
import math
from typing import NamedTuple

import numpy as np
from numpy import typing as npt
from scipy import optimize
from scipy import sparse

type Levels = tuple[float, ...]
type Array = npt.NDArray[np.float64]


class Bounds(NamedTuple):
    """Minimum and supremum for the same touch probability."""

    lower: float
    upper: float


@dataclasses.dataclass(frozen=True)
class Market:
    """Prices and terms for a single inverse reset."""

    high: float
    low: float = 1.0
    start: float = 1.2
    leverage: float = -3.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in dataclasses.astuple(self)):
            raise ValueError("All inputs must be finite.")
        if self.leverage >= 0.0 or self.start <= 1.0:
            raise ValueError("Require inverse leverage and an upper trigger.")
        if not 0.0 < self.low < self.start < self.barrier < self.high:
            raise ValueError("Check the terminal support and the barrier.")

    @property
    def barrier(self) -> float:
        """Index level at which a peak reset exhausts capital."""
        return 1.0 - 1.0 / self.leverage

    @property
    def minimum_hit(self) -> float:
        """Probability of the high terminal state."""
        return (self.start - self.low) / (self.high - self.low)

    @property
    def maximum_hit(self) -> float:
        """Largest admissible probability of a touch."""
        return (self.start - self.low) / (self.barrier - self.low)

    def hit(self, mix: float) -> float:
        """Interpolates between the endpoint touch probabilities."""
        if not 0.0 <= mix <= 1.0:
            raise ValueError("Mix must be in [0, 1].")
        return (1.0 - mix) * self.minimum_hit + mix * self.maximum_hit


def payoff(market: Market, level: float, end: float) -> float:
    """Evaluates the floored two-factor product directly."""
    capital: float = 1.0 + market.leverage * (level - 1.0)
    recovery: float = 1.0 + market.leverage * (end / level - 1.0)

    return max(0.0, capital * recovery)


def loss(market: Market, level: float) -> float:
    """Returns the factored loss on paths ending at the low value."""
    factor: float = market.leverage * (market.leverage - 1.0)
    peak: float = min(level, market.barrier)
    weight: float = 1.0 - market.low / (market.start * peak)

    return factor * (peak - market.start) * weight


def weight(market: Market, level: float) -> float:
    """Returns the low-state weight at an interior record."""
    return 1.0 / (level - market.low) - 1.0 / (market.high - market.low)


def log_slope(market: Market, level: float) -> float:
    """Evaluates the log derivative before the last upper-tail factor."""
    first: float = 1.0 / (level - market.start) - 1.0 / (level - market.low)
    second: float = 1.0 / (level - market.low / market.start) - 1.0 / level

    return first + second


def threshold(market: Market) -> float:
    """Returns the critical high terminal price in Corollary B.2."""
    return market.barrier + 1.0 / log_slope(market, market.barrier)


def best_level(market: Market) -> float:
    """Finds the free optimum with one interior date by bisection."""
    if market.high >= threshold(market):
        return market.barrier

    left: float = market.start
    right: float = market.barrier
    for _ in range(64):
        mid: float = (left + right) / 2.0
        if mid in (left, right):
            break

        if log_slope(market, mid) > 1.0 / (market.high - mid):
            left = mid
        else:
            right = mid

    return right


def combine(market: Market, mix: float, free: float, hit: float) -> Bounds:
    """Converts two record objectives to the conditional cost bounds."""
    probability: float = market.hit(mix)
    base: float = market.minimum_hit * payoff(market, market.start, market.high)
    low_mass: float = probability - market.minimum_hit
    objective: float = (1.0 - mix) * free + mix * hit

    return Bounds(
        base + low_mass * loss(market, market.barrier),
        base + (market.start - market.low) * objective,
    )


def one_date(market: Market, mix: float) -> Bounds:
    """Returns unrestricted bounds for exactly one interior observation."""
    level: float = best_level(market)
    free: float = loss(market, level) * weight(market, level)
    hit: float = loss(market, market.barrier) * weight(market, market.barrier)

    return combine(market, mix, free, hit)


def price_set(market: Market, divisions: int = 8) -> Levels:
    """Includes downward moves and overshoots in the numerical audit."""
    if divisions < 1:
        raise ValueError("Use at least one subinterval.")

    records: Array = np.linspace(market.start, market.barrier, divisions + 1)
    below: float = (market.low + market.start) / 2.0
    above: float = (market.high + market.barrier) / 2.0

    return (market.low, below, *records.tolist(), above, market.high)


def check_grid(market: Market, levels: Levels, dates: int) -> None:
    """Checks the finite-set assumptions shared by both algorithms."""
    if dates < 1 or not levels or tuple(sorted(set(levels))) != levels:
        raise ValueError("Use positive dates and a sorted distinct price set.")
    if levels[0] != market.low or levels[-1] != market.high:
        raise ValueError("The endpoints must match the terminal support.")
    if market.start not in levels or market.barrier not in levels:
        raise ValueError("The set must contain the start and the barrier.")


def grid_bounds(
    market: Market, levels: Levels, dates: int, mix: float
) -> Bounds:
    """Maximises the record sums on the finite set by dynamic programming."""
    check_grid(market, levels, dates)
    nodes: Levels = tuple(
        x for x in levels if market.start <= x <= market.barrier
    )
    values: Array = np.array([loss(market, x) for x in nodes])
    weights: Array = np.array([weight(market, x) for x in nodes])
    reward: Array = (values[:, None] - values[None, :]) * weights[:, None]

    # Each row represents a new record. Equal levels pad shorter lists.
    reward[np.triu_indices(len(nodes), k=1)] = -np.inf
    scores: Array = np.full(len(nodes), -np.inf)
    scores[0] = 0.0

    for _ in range(dates):
        scores = np.max(reward + scores[None, :], axis=1)

    return combine(market, mix, float(scores[:-1].max()), float(scores[-1]))


def path_matrix(market: Market, levels: Levels, dates: int) -> Array:
    """Lists every path, including reversals and unattainable histories."""
    check_grid(market, levels, dates)
    ends: Levels = (market.low, market.high)

    return np.array(
        [
            (market.start, *history, end)
            for history in itertools.product(levels, repeat=dates)
            for end in ends
        ]
    )


def history_rows(paths: Array) -> sparse.csr_matrix:
    """Imposes zero conditional increments for every prefix of every path."""
    prefixes: dict[Levels, int] = {}
    rows: list[int] = []
    columns: list[int] = []
    data: list[float] = []

    for column, path in enumerate(paths):
        for time in range(1, len(path)):
            prefix: Levels = tuple(path[:time])
            row: int = prefixes.setdefault(prefix, len(prefixes))
            rows.append(row)
            columns.append(column)
            data.append(float(path[time] - path[time - 1]))

    return sparse.csr_matrix(
        (data, (rows, columns)), shape=(len(prefixes), len(paths))
    )


def solve(costs: Array, matrix: sparse.csr_matrix, target: Array) -> float:
    """Minimises a signed payoff and checks the primal constraints."""
    result = optimize.linprog(
        costs,
        A_eq=matrix.toarray(),
        b_eq=target,
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success or result.x is None or result.fun is None:
        raise RuntimeError(result.message)

    np.testing.assert_allclose(matrix @ result.x, target, atol=1e-8, rtol=0.0)
    if np.min(result.x) < -1e-8:
        raise ArithmeticError("Negative path probability.")

    return float(result.fun)


def path_bounds(
    market: Market, levels: Levels, dates: int, probability: float
) -> Bounds:
    """Solves both path programs without the record formulas."""
    paths: Array = path_matrix(market, levels, dates)
    peaks: Array = paths.max(axis=1)
    hits: Array = (peaks >= market.barrier).astype(float)
    payoffs: Array = np.array(
        [
            payoff(market, market.start, end) - payoff(market, peak, end)
            for peak, end in zip(peaks, paths[:, -1], strict=True)
        ]
    )

    constraints = sparse.csr_matrix(np.vstack((np.ones(len(paths)), hits)))
    matrix = sparse.vstack((constraints, history_rows(paths)), format="csr")
    target: Array = np.zeros(matrix.shape[0])
    target[:2] = (1.0, probability)

    return Bounds(
        solve(payoffs, matrix, target), -solve(-payoffs, matrix, target)
    )
