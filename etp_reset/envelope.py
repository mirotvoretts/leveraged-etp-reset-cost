"""Upper envelopes beyond the fixed three-price example.

The one-date functions need one terminal price above the barrier and all
other terminal prices below the trigger. The limit over the number of dates
holds for every finite terminal law. No random numbers are used.
"""

import dataclasses
import math
from typing import NamedTuple, Self

import numpy as np
from numpy import typing as npt
from scipy import integrate
from scipy import optimize

from etp_reset import records

TOLERANCE: float = 1e-14


class Window(NamedTuple):
    """Middle masses that create a strictly concave segment."""

    left: float
    right: float


def split_law(law: records.Law) -> tuple[records.Levels, float]:
    """Returns the lower prices and the high price of a one-date law."""
    lows: records.Levels = law.prices[:-1]
    high: float = law.prices[-1]
    if not lows or lows[-1] >= law.start or high <= law.barrier:
        raise ValueError("Use one price above the barrier, others below start.")

    return lows, high


def ratio(high: float, low: float, level: float) -> float:
    """Returns high mass needed per unit of low mass at a split level."""
    return (level - low) / (high - level)


def rate(law: records.Law, high: float, low: float, level: float) -> float:
    """Returns the marginal loss per unit of high mass."""
    scale: float = law.leverage * (law.leverage - 1.0)
    return scale * (1.0 - low / level**2) * (high - level) ** 2 / (high - low)


def tangent_level(law: records.Law, high: float, low: float) -> float:
    """Maximises loss per unit of high mass up to the barrier."""

    def residual(level: float) -> float:
        value: float = rate(law, high, low, level) * ratio(high, low, level)
        return value - law.cost(level, low) + law.cost(law.start, low)

    if residual(law.barrier) >= 0.0:
        return law.barrier

    return float(
        optimize.brentq(residual, law.start, law.barrier, xtol=TOLERANCE)
    )


def tangent_rate(law: records.Law, high: float, low: float) -> float:
    """Returns the largest loss per unit of high mass."""
    level: float = tangent_level(law, high, low)
    extra: float = law.cost(level, low) - law.cost(law.start, low)
    return extra / ratio(high, low, level)


def priced_level(
    law: records.Law, high: float, low: float, price: float
) -> float:
    """Returns the best level at a price below the tangent rate."""
    first: float = tangent_level(law, high, low)
    if price <= rate(law, high, low, law.barrier) or first == law.barrier:
        return law.barrier
    if price >= rate(law, high, low, first):
        return first

    return float(
        optimize.brentq(
            lambda x: rate(law, high, low, x) - price,
            first,
            law.barrier,
            xtol=TOLERANCE,
        )
    )


def one_date_upper(law: records.Law, quote: float) -> float:
    """Evaluates the sharp one-date supremum for any number of low prices."""
    lows, high = split_law(law)
    records.tail_minimum(law, quote)
    left: float = quote - law.masses[-1]
    supply: float = law.masses[-1]
    value: float = sum(
        mass * law.cost(law.start, price)
        for price, mass in zip(law.prices, law.masses, strict=True)
    )
    unused: list[tuple[float, float]] = []

    for low, mass in zip(lows[::-1], law.masses[-2::-1], strict=True):
        hit: float = min(max(left, 0.0), mass)
        left -= hit
        supply -= hit * ratio(high, low, law.barrier)
        value += hit * law.wealth(law.start, low)
        unused.append((low, mass - hit))

    top: float = max(tangent_rate(law, high, low) for low, _ in unused)

    def dual(price: float) -> float:
        total: float = price * max(supply, 0.0)
        for low, mass in unused:
            if price < tangent_rate(law, high, low):
                level: float = priced_level(law, high, low, price)
                extra: float = law.cost(level, low) - law.cost(law.start, low)
                total += mass * (extra - price * ratio(high, low, level))
        return total

    def excess(price: float) -> float:
        demand: float = sum(
            mass * ratio(high, low, priced_level(law, high, low, price))
            for low, mass in unused
            if price < tangent_rate(law, high, low)
        )
        return demand - supply

    lower: float = 0.0
    for _ in range(60):
        middle: float = 0.5 * (lower + top)
        if excess(middle) > 0.0:
            lower = middle
        else:
            top = middle

    return value + dual(top)


def curvature_window(
    lows: tuple[float, float], high: float, start: float, leverage: float
) -> Window | None:
    """Returns the exact window for three prices, or None if it is empty."""
    low, middle = lows
    # The tangency level does not depend on the masses.
    share: float = (start - low) / (high - low)
    law: records.Law = records.Law(
        (low, high), (1.0 - share, share), start, leverage
    )
    level: float = tangent_level(law, high, middle)
    if level == law.barrier:
        return None

    return Window(
        *(
            (start - low)
            / (middle - low + (high - low) * ratio(high, middle, x))
            for x in (law.barrier, level)
        )
    )


def limit_upper(law: records.Law) -> float:
    """Returns the supremum over all finite numbers of dates and quotes."""
    value: float = 0.0
    mass_above: float = 0.0
    moment: float = 0.0

    for price, mass in zip(law.prices[::-1], law.masses[::-1], strict=True):

        def loss(
            share: float,
            price: float = price,
            above: float = mass_above,
            total: float = moment,
        ) -> float:
            alive: float = above + share
            peak: float = (total + price * share) / alive if alive else price
            return law.cost(min(peak, law.barrier), price)

        points: list[float] = []
        gap: float = law.barrier - price
        surplus: float = moment - law.barrier * mass_above
        if gap > 0.0 and 0.0 < surplus / gap < mass:
            points.append(surplus / gap)

        part, _ = integrate.quad(
            loss, 0.0, mass, points=points or None, epsabs=1e-13
        )
        value += part
        mass_above += mass
        moment += price * mass

    return value


def limit_error(law: records.Law, dates: int) -> float:
    """Bounds the gap to the limit uniformly over feasible quotes."""
    if dates < 1:
        raise ValueError("Use at least one interior date.")

    scale: float = law.leverage * (law.leverage - 1.0)
    return scale * (law.barrier - law.start) / dates


def touch_tail(law: records.Law, level: float) -> tuple[float, float]:
    """Returns the largest touch probability and the last price it uses."""
    alive: float = 0.0
    moment: float = 0.0
    for price, mass in zip(law.prices[::-1], law.masses[::-1], strict=True):
        if price < level:
            share: float = (moment - level * alive) / (level - price)
            if share <= mass:
                return alive + share, price
        alive += mass
        moment += price * mass

    return 1.0, law.prices[0]


def date_density(law: records.Law, level: float) -> float:
    """Returns the square root whose integral sets the optimal levels."""
    tail, price = touch_tail(law, level)
    scale: float = law.leverage * (law.leverage - 1.0)
    weight: float = 1.0 / level**2 + (1.0 - 1.0 / level) / (level - price)
    return math.sqrt(scale * tail * weight)


def limit_constant(law: records.Law) -> float:
    """Returns the limit of the number of dates times the gap to the limit."""
    if law.prices[-1] <= law.barrier:
        raise ValueError("The largest price must exceed the barrier.")

    points: list[float] = []
    alive: float = 0.0
    moment: float = 0.0
    for price, mass in zip(law.prices[::-1], law.masses[::-1], strict=True):
        alive += mass
        moment += price * mass
        if law.start < moment / alive < law.barrier:
            points.append(moment / alive)

    root, _ = integrate.quad(
        lambda level: date_density(law, level),
        law.start,
        law.barrier,
        points=points or None,
        epsabs=1e-12,
    )
    return 0.5 * root**2


@dataclasses.dataclass(frozen=True)
class Tail:
    """Largest touch probabilities for a law with many prices.

    Between two neighbouring tail means the last price used is constant, so
    the probability is an explicit function of the level.
    """

    law: records.Law
    edges: records.Vector
    lows: records.Vector
    weights: records.Vector

    @classmethod
    def build(cls, law: records.Law) -> Self:
        """Finds the levels at which the last price of the tail changes."""
        prices: records.Vector = np.array(law.prices[::-1])
        masses: records.Vector = np.array(law.masses[::-1])
        alive: records.Vector = np.cumsum(masses)
        means: records.Vector = np.cumsum(prices * masses) / alive
        inside: records.Vector = np.array(
            [x for x in means[::-1] if law.start < x < law.barrier]
        )
        edges: records.Vector = np.concatenate(
            ([law.start], inside, [law.barrier])
        )
        middle: records.Vector = 0.5 * (edges[1:] + edges[:-1])
        order: npt.NDArray[np.intp] = np.searchsorted(-means, -middle)
        order = np.minimum(order, len(prices) - 1)
        lows: records.Vector = prices[order]
        above: records.Vector = alive[order] * (means[order] - lows)
        return cls(law, edges, lows, above)

    def probability(self, level: records.Vector) -> records.Vector:
        """Returns the largest touch probability at each level."""
        cell: npt.NDArray[np.intp] = self.cell(level)
        return self.weights[cell] / (level - self.lows[cell])

    def cell(self, level: records.Vector) -> npt.NDArray[np.intp]:
        """Returns the interval of each level."""
        found: npt.NDArray[np.intp] = np.searchsorted(
            self.edges, level, side="right"
        )
        return np.clip(found - 1, 0, len(self.lows) - 1)

    def nodes(self) -> tuple[records.Vector, records.Vector]:
        """Returns Gauss points and weights on every interval."""
        points, weights = np.polynomial.legendre.leggauss(12)
        half: records.Vector = 0.5 * np.diff(self.edges)[:, None]
        centre: records.Vector = self.edges[:-1, None] + half
        return centre + half * points, half * weights

    def density(self, level: records.Vector) -> records.Vector:
        """Returns the square root whose integral sets the optimal levels."""
        scale: float = self.law.leverage * (self.law.leverage - 1.0)
        gap: records.Vector = level - self.lows[self.cell(level)]
        weight: records.Vector = 1.0 / level**2 + (1.0 - 1.0 / level) / gap
        return np.sqrt(scale * self.probability(level) * weight)

    def immediate(self, price: float) -> float:
        """Returns wealth after a reset at the trigger without a floor."""
        lever: float = self.law.leverage
        equity: float = 1.0 + lever * (self.law.start - 1.0)
        return equity * (1.0 + lever * (price / self.law.start - 1.0))

    def baseline(self) -> float:
        """Returns the cost that depends on the terminal law alone."""
        return sum(
            mass * max(0.0, -self.immediate(price))
            for price, mass in zip(
                self.law.prices, self.law.masses, strict=True
            )
        )

    def limit(self) -> float:
        """Returns the upper bound for frequent observation."""
        level, weight = self.nodes()
        scale: float = self.law.leverage * (self.law.leverage - 1.0)
        value: records.Vector = (1.0 - 1.0 / level) * self.probability(level)
        return self.baseline() + scale * float(np.sum(weight * value))

    def constant(self) -> float:
        """Returns the limit of the number of dates times the gap."""
        level, weight = self.nodes()
        return 0.5 * float(np.sum(weight * self.density(level))) ** 2

    def plan_cost(self, dates: int) -> float:
        """Returns the cost of the levels that split the integral equally."""
        fine: records.Vector = np.linspace(
            self.law.start, self.law.barrier, 200_001
        )
        middle: records.Vector = 0.5 * (fine[1:] + fine[:-1])
        step: float = fine[1] - fine[0]
        total: records.Vector = np.concatenate(
            ([0.0], np.cumsum(self.density(middle)) * step)
        )
        levels: records.Vector = np.interp(
            np.linspace(0.0, total[-1], dates + 1), total, fine
        )
        if np.any(self.lows[self.cell(levels[1:])] >= levels[:-1]):
            raise ValueError("Use more dates for this law.")

        target: records.Vector = levels[
            np.clip(np.searchsorted(levels, middle), 1, dates)
        ]
        chance: records.Vector = self.probability(target)
        value: records.Vector = (1.0 - 1.0 / middle) * chance
        value -= (target - middle) * chance / middle**2
        scale: float = self.law.leverage * (self.law.leverage - 1.0)
        return self.baseline() + scale * float(np.sum(value)) * step


def continuous_tail(law: records.Law, level: float, quote: float) -> float:
    """Bounds a touch at a lower level for continuous paths and a quote."""
    if not law.start < level <= law.barrier:
        raise ValueError("Use a level above the start up to the barrier.")

    best: float = touch_tail(law, level)[0]
    # The bound is monotone between atoms, so atoms and zero suffice.
    for strike in (0.0, *law.prices):
        if strike < level:
            excess: float = sum(
                mass * max(price - strike, 0.0)
                for price, mass in zip(law.prices, law.masses, strict=True)
                if price < law.barrier
            )
            value: float = excess + (law.barrier - strike) * quote
            best = min(best, value / (level - strike))

    return best


def continuous_upper(law: records.Law, quote: float) -> float:
    """Bounds the cost for continuous paths under continuous observation."""
    scale: float = law.leverage * (law.leverage - 1.0)

    def missing(level: float) -> float:
        gap: float = touch_tail(law, level)[0]
        gap -= continuous_tail(law, level, quote)
        return scale * (1.0 - 1.0 / level) * gap

    loss, _ = integrate.quad(
        missing, law.start, law.barrier, limit=400, epsabs=1e-10
    )
    return limit_upper(law) - loss


def continuous_program(law: records.Law, quote: float, steps: int) -> float:
    """Returns a cost that continuous paths can reach at a given quote.

    A variable is the mass that reaches one of the equally spaced levels but
    not the next one and ends at one terminal price.
    """
    levels: records.Vector = np.linspace(law.start, law.barrier, steps + 1)
    prices: records.Vector = np.array(law.prices)
    allowed: npt.NDArray[np.bool_] = prices[None, :] <= levels[:, None]
    allowed[-1] = True
    rows, columns = np.nonzero(allowed)
    ends: records.Vector = prices[columns]

    totals: records.Vector = (columns == np.arange(len(prices))[:, None]) * 1.0
    means: records.Vector = np.where(
        rows >= np.arange(steps + 1)[:, None], ends - levels[:, None], 0.0
    )
    hit: records.Vector = (rows == steps)[None, :] * 1.0
    costs: list[float] = [
        law.cost(float(level), float(end))
        for level, end in zip(levels[rows], ends, strict=True)
    ]
    result = optimize.linprog(
        -np.array(costs),
        A_eq=np.concatenate([totals, means, hit]),
        b_eq=np.array([*law.masses, *[0.0] * (steps + 1), quote]),
        method="highs",
    )
    if not result.success or result.fun is None:
        raise RuntimeError(result.message)

    return -float(result.fun)
