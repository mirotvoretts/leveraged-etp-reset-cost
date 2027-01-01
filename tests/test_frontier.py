"""Independent checks for the binary calibration problem."""

import unittest

import numpy as np

from etp_reset import frontier as model


class FrontierTest(unittest.TestCase):
    """Exercises finite levels and the continuous price-set limit."""

    def test_strict_regime(self) -> None:
        """Checks the two endpoint objectives below the critical high."""
        market: model.Market = model.Market(1.4)
        self.assertAlmostEqual(model.threshold(market), 104.0 / 69.0)
        self.assertAlmostEqual(model.best_level(market), 1.28993204)
        result: model.Bounds = model.one_date(market, 0.5)
        self.assertAlmostEqual(result.lower, 0.13)
        self.assertAlmostEqual(result.upper, 0.16625502864512)

    def test_fixed_quote_constructions(self) -> None:
        """Checks two models directly from their three-point transitions."""
        market: model.Market = model.Market(1.4)
        for level, target in ((1.2, 0.13), (1.28993204, 0.166255028645)):
            cost: float = 0.0
            hit: float = 0.0
            high: float = 0.0

            for state in (level, market.barrier):
                survive: float = 0.2 / (state - 1.0)
                final_up: float = (state - 1.0) / 0.4
                high += 0.5 * survive * final_up
                hit += (
                    0.5
                    * survive
                    * (1.0 if state >= market.barrier else final_up)
                )
                loss: float = 0.6 - model.payoff(market, state, 1.0)
                cost += 0.5 * survive * (final_up * 0.2 + (1 - final_up) * loss)

            self.assertAlmostEqual(high, 0.5)
            self.assertAlmostEqual(hit, 0.55)
            self.assertAlmostEqual(cost, target)

    def test_reversal(self) -> None:
        """Checks the flat envelope and rising finite-set maximum."""
        market: model.Market = model.Market(1.6)
        levels: model.Levels = model.price_set(market)
        self.assertEqual(model.best_level(market), market.barrier)
        for mix in (0.0, 0.5, 1.0):
            self.assertAlmostEqual(model.one_date(market, mix).upper, 0.16)

        start: float = model.grid_bounds(market, levels, 1, 0.0).upper
        self.assertAlmostEqual(start, 0.153275594048)
        self.assertLess(start, model.grid_bounds(market, levels, 1, 1.0).upper)

    def test_unattained_limit(self) -> None:
        """Checks monotone convergence from below along finer grids."""
        market: model.Market = model.Market(1.6)
        previous: float = 0.0
        for size in (2, 4, 16, 64, 256):
            levels: model.Levels = model.price_set(market, size)
            result: model.Bounds = model.grid_bounds(market, levels, 1, 0.0)
            self.assertGreater(result.upper, previous)
            self.assertLess(result.upper, 0.16)
            previous = result.upper

    def test_endpoint_level(self) -> None:
        """Without a level near the barrier the grid error is first order."""
        market: model.Market = model.Market(1.6)
        best: float = model.one_date(market, 0.0).upper
        for count in (32, 128):
            step: float = (market.barrier - market.start) / count
            grid: list[float] = [
                market.start + index * step for index in range(count)
            ]
            ends: list[float] = [1.0, market.barrier, 1.6]
            plain: model.Levels = tuple(sorted({*grid, *ends}))
            near: float = market.barrier - step**2
            finer: model.Levels = tuple(sorted({*grid, near, *ends}))
            error: float = best - model.grid_bounds(market, plain, 1, 0.0).upper
            self.assertAlmostEqual(error / step, 0.32, delta=0.7 / count)
            error = best - model.grid_bounds(market, finer, 1, 0.0).upper
            self.assertLess(error, 12.0 * step**2)

    def test_irregular_levels(self) -> None:
        """Checks the formulas outside the oil example and on uneven grids."""
        market: model.Market = model.Market(1.8, 0.85, 1.1, -2.0)
        levels: model.Levels = (0.85, 0.99, 1.1, 1.13, 1.35, 1.5, 1.53, 1.8)
        for count in (1, 2, 3):
            direct: model.Bounds = model.path_bounds(
                market, levels, count, market.hit(0.37)
            )
            formula: model.Bounds = model.grid_bounds(
                market, levels, count, 0.37
            )
            np.testing.assert_allclose(direct, formula, atol=1e-9, rtol=0.0)

    def test_invalid_probability(self) -> None:
        """Rejects a quote above the maximal touch probability."""
        market: model.Market = model.Market(1.4)
        with self.assertRaises(RuntimeError):
            model.path_bounds(market, model.price_set(market), 1, 0.8)

    def test_invalid_support(self) -> None:
        """Rejects an upper state that cannot exhaust the product."""
        with self.assertRaises(ValueError):
            model.Market(1.29)


if __name__ == "__main__":
    unittest.main()
