"""Tests for general one-date envelopes and the frequent-date limit."""

import unittest

import numpy as np

from etp_reset import envelope
from etp_reset import records


def random_law(generator: np.random.Generator, count: int) -> records.Law:
    """Draws an admissible law with one price above the barrier."""
    leverage: float = -float(generator.uniform(1.0, 5.0))
    barrier: float = 1.0 - 1.0 / leverage
    start: float = 1.0 + float(generator.uniform(0.2, 0.9)) / -leverage
    high: float = barrier + float(generator.uniform(0.05, 0.6)) / -leverage
    lows: list[float] = np.sort(
        generator.uniform(0.4 * start, 0.98 * start, count)
    ).tolist()
    weights: records.Vector = generator.dirichlet(np.ones(count))
    mean: float = float(weights @ np.array(lows))
    top: float = (start - mean) / (high - mean)
    masses: list[float] = ((1.0 - top) * weights).tolist()
    return records.Law((*lows, high), (*masses, top), start, leverage)


def last_quote(law: records.Law) -> float:
    """Finds the largest feasible quote by bisection."""
    left: float = law.masses[-1]
    right: float = 1.0
    for _ in range(50):
        middle: float = 0.5 * (left + right)
        try:
            records.tail_minimum(law, middle)
            left = middle
        except ValueError:
            right = middle
    return left


def watched_cost(law: records.Law, levels: list[float]) -> float:
    """Costs the extremal martingale when only these levels are watched."""
    cost: float = 0.0
    ends: list[float] = [
        1.0 - envelope.touch_tail(law, level)[0] for level in levels[1:]
    ]
    ends = [0.0, *ends, 1.0]
    sums: list[float] = [0.0, *np.cumsum(law.masses).tolist()]
    for level, left, right in zip(levels, ends[:-1], ends[1:], strict=True):
        for index, price in enumerate(law.prices):
            mass: float = min(right, sums[index + 1]) - max(left, sums[index])
            cost += max(0.0, mass) * law.cost(max(level, price), price)
    return cost


class EnvelopeTest(unittest.TestCase):
    """Compares formulas with linear programs and earlier special cases."""

    def test_family(self) -> None:
        """Recovers Theorem C.5 and its curvature window."""
        for mass in (0.1, 0.2, 0.35):
            law: records.Law = records.family_law(mass)
            for part in (0.0, 0.3, 0.6, 1.0):
                low: float = law.masses[-1]
                quote: float = low + part * (records.family_limit(mass) - low)
                self.assertAlmostEqual(
                    envelope.one_date_upper(law, quote),
                    records.family_upper(mass, quote),
                    places=11,
                )

        window: envelope.Window | None = envelope.curvature_window(
            (1.0, 1.1), 1.4, 1.2, -3.0
        )
        assert window is not None
        self.assertAlmostEqual(window.left, 2.0 / 15.0)
        self.assertAlmostEqual(window.right, 0.27584, places=5)

    def test_random_laws(self) -> None:
        """No grid program exceeds the formula and fine grids approach it."""
        generator: np.random.Generator = np.random.default_rng(20261227)
        for count in (1, 2, 3, 4):
            law: records.Law = random_law(generator, count)
            levels: list[float] = np.linspace(
                law.start, law.barrier, 81
            ).tolist()
            grid: records.Levels = tuple(
                sorted({*law.prices, *levels[:-1], law.barrier - 1e-8})
            )
            grid = (*grid[:-1], law.barrier, grid[-1])
            end: float = last_quote(law)
            for part in (0.1, 0.5, 0.9):
                low: float = law.masses[-1]
                quote: float = low + part * (end - low)
                value: float = envelope.one_date_upper(law, quote)
                found: float = records.record_bounds(law, grid, 1, quote).upper
                self.assertLessEqual(found, value + 1e-9)
                self.assertLess(value - found, 1e-3)

    def test_limit(self) -> None:
        """Checks the uniform error bound and a flat envelope at three dates."""
        law: records.Law = records.family_law(0.2)
        limit: float = envelope.limit_upper(law)
        levels: list[float] = np.linspace(law.start, law.barrier, 25).tolist()
        grid: records.Levels = tuple(
            sorted({*law.prices, *levels[:-1], law.barrier - 1e-8, law.barrier})
        )
        for dates in (1, 2, 3, 4):
            values: list[float] = [
                records.record_bounds(law, grid, dates, quote).upper
                for quote in (0.45, 0.51, 0.5785)
            ]
            self.assertLessEqual(max(values), limit + 1e-9)
            self.assertGreater(
                min(values) + 0.002,
                limit - envelope.limit_error(law, dates),
            )
            if dates >= 3:
                self.assertLess(max(values) - min(values), 1e-6)

    def test_limit_constant(self) -> None:
        """An explicit sequence of record levels attains the constant."""
        law: records.Law = records.family_law(0.2)
        constant: float = envelope.limit_constant(law)
        self.assertAlmostEqual(constant, 0.11973, places=5)
        limit: float = envelope.limit_upper(law)
        fine: records.Vector = np.linspace(law.start, law.barrier, 4001)
        density: records.Vector = np.array(
            [envelope.date_density(law, float(x)) for x in fine]
        )
        total: records.Vector = np.concatenate(
            [[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))]
        )

        for dates in (64, 256):
            steps: records.Vector = np.linspace(0.0, total[-1], dates + 1)
            levels: list[float] = np.interp(steps, total, fine).tolist()
            levels[-1] = law.barrier
            value: float = watched_cost(law, levels)
            self.assertAlmostEqual(
                dates * (limit - value), constant, delta=0.06 / dates
            )

    def test_many_prices(self) -> None:
        """The vectorised tail agrees with the scalar functions."""
        generator: np.random.Generator = np.random.default_rng(3)
        for count in (1, 3, 8, 20):
            law: records.Law = random_law(generator, count)
            tail: envelope.Tail = envelope.Tail.build(law)
            for level in generator.uniform(law.start, law.barrier, 20):
                chance, _ = envelope.touch_tail(law, float(level))
                found: records.Vector = tail.probability(np.array([level]))
                self.assertAlmostEqual(float(found[0]), chance, places=10)
            limit: float = envelope.limit_upper(law)
            constant: float = envelope.limit_constant(law)
            self.assertAlmostEqual(tail.limit(), limit, places=9)
            self.assertAlmostEqual(tail.constant(), constant, places=9)
            gap: float = 512 * (limit - tail.plan_cost(512))
            self.assertAlmostEqual(gap / constant, 1.0, delta=0.02)

    def test_continuous_paths(self) -> None:
        """The quote binds for continuous paths, except at its maximum."""
        law: records.Law = records.family_law(0.2)
        limit: float = envelope.limit_upper(law)
        top: float = records.family_limit(0.2)
        # Lowest quote: the high atom balances mass at the lowest price.
        bottom: float = law.masses[-1] * 1.2
        values: list[float] = [
            envelope.continuous_upper(law, quote)
            for quote in np.linspace(bottom, top, 5).tolist()
        ]
        self.assertAlmostEqual(values[-1], limit, places=7)
        self.assertTrue(np.all(np.diff(values) > 0.0))
        self.assertLess(values[0], limit - 0.005)

    def test_continuous_program(self) -> None:
        """Feasible costs approach the bound for continuous paths from below."""
        law: records.Law = records.family_law(0.2)
        for quote in (0.54, 0.56, 0.578):
            bound: float = envelope.continuous_upper(law, quote)
            gaps: list[float] = [
                bound - envelope.continuous_program(law, quote, steps)
                for steps in (30, 60)
            ]
            self.assertGreater(gaps[1], 0.0)
            self.assertLess(gaps[1], 0.0021)
            self.assertAlmostEqual(gaps[0] / gaps[1], 2.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
