"""Finite-support martingale bounds for a single peak reset.

The clock is free between the initial trigger and the last observation.
All amounts are fractions of initial wealth. No random numbers are used.
"""

import dataclasses
import itertools
import math
from typing import NamedTuple

import numpy as np
from numpy import typing as npt
from scipy import optimize

type Levels = tuple[float, ...]
type History = tuple[int, ...]
type Node = tuple[int, float]
type Vector = npt.NDArray[np.float64]
type Row = dict[int, float]


class Range(NamedTuple):
    """Two endpoint values and the number of primal variables."""

    lower: float
    upper: float
    variables: int


@dataclasses.dataclass(frozen=True)
class Law:
    """Ordered terminal levels, probabilities, trigger and leverage."""

    prices: Levels = (1.0, 1.1, 1.4)
    masses: Levels = (0.425, 0.1, 0.475)
    start: float = 1.2
    leverage: float = -3.0

    def __post_init__(self) -> None:
        if len(self.prices) != len(self.masses) or not self.prices:
            raise ValueError("Check the number of terminal atoms.")
        if (
            self.prices != tuple(sorted(set(self.prices)))
            or self.prices[0] <= 0
        ):
            raise ValueError("Use increasing, positive terminal prices.")
        if min(self.masses) <= 0 or not math.isclose(sum(self.masses), 1.0):
            raise ValueError("Use positive probabilities summing to one.")
        if self.leverage >= 0.0 or not 1.0 < self.start < self.barrier:
            raise ValueError("Require inverse leverage and a solvent trigger.")
        mean: float = float(np.dot(self.prices, self.masses))
        if not math.isclose(mean, self.start, rel_tol=1e-12):
            raise ValueError("The terminal mean must equal the trigger.")

    @property
    def barrier(self) -> float:
        """First record level at which the peak rule pays zero."""
        return 1.0 - 1.0 / self.leverage

    def wealth(self, record: float, end: float) -> float:
        """Returns the floored value of the two-factor payoff."""
        equity: float = 1.0 + self.leverage * (record - 1.0)
        return max(0.0, equity * (1.0 + self.leverage * (end / record - 1.0)))

    def cost(self, level: float, end: float) -> float:
        """Includes the final price in the monitored maximum."""
        base: float = self.wealth(self.start, end)
        return base - self.wealth(max(level, end), end)


def tail_minimum(law: Law, quote: float) -> float:
    """Returns the unrestricted minimum or rejects an infeasible quote."""
    remaining: float = quote
    moment: float = 0.0
    cost: float = 0.0

    for price, mass in zip(law.prices[::-1], law.masses[::-1], strict=True):
        assigned: float = min(remaining, mass)
        if price >= law.barrier and assigned < mass - 1e-12:
            raise ValueError("A terminal hit cannot be avoided.")

        moment += assigned * price
        cost += mass * law.cost(law.start, price)
        cost += assigned * law.wealth(max(law.start, price), price)
        remaining -= assigned

    if not 0 <= quote < 1 or moment < law.barrier * quote - 1e-12:
        raise ValueError("Quote violates the upper tail bound.")

    return cost


def dense_matrix(rows: list[Row], columns: int) -> Vector:
    """Builds the small verification matrices used by HiGHS."""
    if len(rows) * columns > 12_000_000:
        raise ValueError("Use a smaller validation grid or sparse solver.")

    matrix: Vector = np.zeros((len(rows), columns))
    for index, row in enumerate(rows):
        for column, value in row.items():
            matrix[index, column] = value

    return matrix


@dataclasses.dataclass
class Program:
    """A nonnegative linear program with terminal and quote constraints."""

    law: Law
    quote: float
    equalities: list[Row] = dataclasses.field(init=False)
    targets: list[float] = dataclasses.field(init=False)
    inequalities: list[Row] = dataclasses.field(default_factory=list)
    objective: list[float] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        self.targets = [self.quote, *self.law.masses]
        self.equalities = [{} for _ in self.targets]

    def equation(self, target: float = 0.0) -> Row:
        """Adds an equality and returns its coefficient dictionary."""
        self.targets.append(target)
        self.equalities.append({})
        return self.equalities[-1]

    def variable(self, value: float) -> int:
        """Adds a nonnegative variable with the specified objective value."""
        self.objective.append(value)
        return len(self.objective) - 1

    def exit_mass(self, level: float, end: float) -> int:
        """Adds a terminal mass, including a possible terminal hit."""
        index: int = self.variable(self.law.cost(level, end))
        self.equalities[1 + self.law.prices.index(end)][index] = 1.0
        if max(level, end) >= self.law.barrier:
            self.equalities[0][index] = 1.0
        return index

    def solve(self, sign: int, values: list[float]) -> float:
        """Optimises a signed objective and verifies primal feasibility."""
        matrix: Vector = dense_matrix(self.equalities, len(values))
        target: Vector = np.array(self.targets)
        limits: Vector = dense_matrix(self.inequalities, len(values))
        result = optimize.linprog(
            sign * np.array(values),
            A_eq=matrix,
            b_eq=target,
            A_ub=limits,
            b_ub=np.zeros(len(limits)),
            method="highs",
        )
        if not result.success or result.x is None or result.fun is None:
            raise RuntimeError(result.message)

        np.testing.assert_allclose(matrix @ result.x, target, atol=1e-8, rtol=0)
        if np.any(limits @ result.x > 1e-8) or np.any(result.x < -1e-8):
            raise ArithmeticError("The solver returned an infeasible point.")

        return sign * float(result.fun)

    def bounds(self) -> Range:
        """Returns the minimum and maximum on a finite price set."""
        return Range(
            self.solve(1, self.objective),
            self.solve(-1, self.objective),
            len(self.objective),
        )


def check_set(law: Law, levels: Levels, dates: int) -> None:
    """Enforces the hypotheses of the record reduction."""
    if dates < 1 or tuple(sorted(set(levels))) != levels:
        raise ValueError("Use positive dates and sorted unique prices.")
    if not set((*law.prices, law.start)).issubset(levels):
        raise ValueError("The grid must include terminal prices and the start.")


def path_bounds(law: Law, levels: Levels, dates: int, quote: float) -> Range:
    """Uses the full price history to impose every martingale equation."""
    check_set(law, levels, dates)
    if len(levels) ** dates * len(law.prices) > 20_000:
        raise ValueError("Use the record program for large path counts.")
    program: Program = Program(law, quote)
    rows: dict[Levels, Row] = {}

    for history in itertools.product(levels, repeat=dates):
        for end in law.prices:
            path: Levels = (law.start, *history, end)
            index: int = program.exit_mass(max(path[:-1]), end)

            for step in range(1, len(path)):
                prefix: Levels = path[:step]
                if prefix not in rows:
                    rows[prefix] = program.equation()
                rows[prefix][index] = path[step] - path[step - 1]

    return program.bounds()


def record_bounds(law: Law, levels: Levels, dates: int, quote: float) -> Range:
    """Solves the exact program on a finite price set from Theorem 4.5."""
    check_set(law, levels, dates)
    program: Program = Program(law, quote)
    sources: dict[Node, Row] = {(0, law.start): program.equation(1.0)}

    for count in range(dates + 1):
        layer: list[Node] = [node for node in sources if node[0] == count]
        for node in layer:
            level: float = node[1]
            flow: Row = sources[node]
            mean: Row = program.equation()

            for end in law.prices:
                index: int = program.exit_mass(level, end)
                flow[index] = 1.0
                mean[index] = end - level

            if count == dates or level >= law.barrier:
                continue
            for price in levels:
                if price <= level:
                    continue
                child: Node = (count + 1, price)
                if child not in sources:
                    sources[child] = program.equation()
                edge: int = program.variable(0.0)
                sources[child][edge] = -1.0
                flow[edge] = 1.0
                mean[edge] = price - level

    return program.bounds()


def bin_histories(size: int, dates: int) -> list[History]:
    """Enumerates strictly increasing lists, including the empty root."""
    if size < 1 or dates < 1:
        raise ValueError("Use at least one bin and one date.")

    depth: int = min(size, dates)
    count: int = sum(math.comb(size, k) for k in range(depth + 1))
    if count > 3000:
        raise ValueError("Reduce the number of bins for the dense solver.")

    return [
        labels
        for k in range(depth + 1)
        for labels in itertools.combinations(range(1, size + 1), k)
    ]


def bin_bounds(law: Law, dates: int, quote: float, size: int) -> Range:
    """Encloses only the unrestricted supremum, using Theorem 4.6."""
    program: Program = Program(law, quote)
    edges: Vector = np.linspace(law.start, law.barrier, size + 1)
    histories: list[History] = bin_histories(size, dates)
    lower: dict[History, Row] = {s: {} for s in histories if s}
    upper: dict[History, Row] = {s: {} for s in lower if s[-1] < size}
    optimistic: list[float] = []

    for history in histories:
        label: int = history[-1] if history else 0
        for end in law.prices:
            index: int = program.exit_mass(float(edges[label]), end)
            right: float = float(edges[min(label + 1, size)])
            optimistic.append(law.cost(right, end))

            for length in range(1, len(history) + 1):
                prefix: History = history[:length]
                last: int = prefix[-1]
                lower[prefix][index] = float(edges[last]) - end
                if last < size:
                    upper[prefix][index] = end - float(edges[last + 1])

    program.inequalities = [*lower.values(), *upper.values()]
    return Range(
        program.solve(-1, program.objective),
        program.solve(-1, optimistic),
        len(optimistic),
    )


def resource_ratio(end: float, level: float) -> float:
    """Returns units of high mass per unit of lower mass in Theorem 4.3."""
    return (level - end) / (1.4 - level)


def marginal_value(end: float, level: float) -> float:
    """Returns the marginal extra payoff per unit of upper mass."""
    slope: float = 12.0 * (1.0 - end / level**2)
    return slope * (1.4 - level) ** 2 / (1.4 - end)


def split_level(end: float, rate: float | None = None) -> float:
    """Solves the first or second monotone equation for the fixed example."""
    law: Law = Law()
    left: float = law.start
    right: float = law.barrier

    for _ in range(60):
        mid: float = 0.5 * (left + right)
        slope: float = marginal_value(end, mid)
        if rate is None:
            residual: float = slope * resource_ratio(end, mid) - law.cost(
                mid, end
            )
        else:
            residual = slope - rate

        if residual > 0.0:
            left = mid
        else:
            right = mid

    return 0.5 * (left + right)


def upper_example(quote: float) -> float:
    """Evaluates only the three-state, one-date upper formula of Theorem 4.3."""
    if not 0.475 <= quote <= 0.6:
        raise ValueError("The quote is infeasible for this example.")

    law: Law = Law()
    rate: float = marginal_value(1.0, split_level(1.0))
    second: float = split_level(1.1, rate)
    bonus: float = law.cost(second, 1.1) - rate * resource_ratio(1.1, second)

    middle: float = min(0.1, quote - 0.475)
    low: float = quote - 0.475 - middle
    base: float = 0.095 + 0.475 * rate + 0.1 * bonus

    return base + middle * (0.5 - 3.5 * rate - bonus) + low * (0.6 - 5.0 * rate)


def family_law(mass: float) -> Law:
    """Varies middle mass while preserving the trigger and support."""
    if not 0.0 < mass < 2.0 / 3.0:
        raise ValueError("The middle mass must lie between 0 and 2/3.")

    return Law(masses=(0.5 - 0.75 * mass, mass, 0.5 - 0.25 * mass))


def family_limit(mass: float) -> float:
    """Returns the largest feasible hit probability for the family."""
    high: float = family_law(mass).masses[-1]
    return min(0.6, high * 9.0 / 7.0)


def residual_value(high: float, middle: float) -> float:
    """Prices the unused upper mass by the three branches of Theorem 4.4."""
    rate: float = marginal_value(1.0, split_level(1.0))
    left: float = split_level(1.1)
    right: float = split_level(1.1, rate)
    law: Law = Law()

    if high <= middle * resource_ratio(1.1, left):
        return high * marginal_value(1.1, left)

    threshold: float = middle * resource_ratio(1.1, right)
    if high >= threshold:
        return middle * law.cost(right, 1.1) + rate * (high - threshold)

    level: float = (1.1 * middle + 1.4 * high) / (middle + high)
    return middle * law.cost(level, 1.1)


def family_upper(mass: float, quote: float) -> float:
    """Evaluates the sharp one-date maximum for any allowed middle mass."""
    high: float = family_law(mass).masses[-1]
    if not high - 1e-14 <= quote <= family_limit(mass) + 1e-14:
        raise ValueError("Infeasible quote for this terminal distribution.")

    hit: float = max(0.0, quote - high)
    middle: float = min(hit, mass)
    low: float = hit - middle
    unused: float = max(0.0, high - 3.5 * middle - 5.0 * low)
    fixed: float = 0.2 * high + 0.5 * middle + 0.6 * low
    return fixed + residual_value(unused, mass - middle)
