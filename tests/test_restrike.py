"""Regression and boundary checks for the one-reset benchmark."""

import math
import unittest

import numpy as np
import pandas as pd

from etp_reset import restrike as model

CONTRACT: model.Contract = model.Contract()


class PayoffTest(unittest.TestCase):
    """Checks the distinction between window and close horizons."""

    def test_disclosures(self) -> None:
        """Matches both issuer returns within their reporting precision."""
        table: pd.DataFrame = model.event_table(model.EVENTS)
        np.testing.assert_allclose(
            table["reconstructed_pct"],
            table["reported_pct"],
            atol=0.005,
            rtol=0.0,
        )

    def test_later_close_reverses_sign(self) -> None:
        """Checks a later close outside the theorem's assumptions."""
        self.assertAlmostEqual(model.wealth(CONTRACT, 1.2, 1.52), 0.08)
        self.assertAlmostEqual(model.wealth(CONTRACT, 1.25, 1.52), 0.088)

    def test_missing_endpoint(self) -> None:
        """Rejects a maximum that omits a higher final observation."""
        with self.assertRaises(ValueError):
            model.path_cost_pp(CONTRACT, np.array([1.25]), np.array([1.52]))

    def test_floor_bound_and_factorization(self) -> None:
        """Tests positive and exhausted capital on both sides of the floor."""
        for peak in (1.2, 1.25, 1.35, 1.6, 2.0):
            for end in (0.8, 1.2, peak):
                immediate: float = model.wealth(CONTRACT, 1.2, end)
                adverse: float = model.wealth(CONTRACT, peak, end)
                cost: float = immediate - adverse
                floored: float = max(immediate, 0.0) - max(adverse, 0.0)
                bound: float = CONTRACT.factor * max(peak - CONTRACT.wipeout, 0)
                factored: model.FloatArray = model.path_cost_pp(
                    CONTRACT, np.array([peak]), np.array([end])
                )

                self.assertAlmostEqual(factored[0], 100.0 * cost)
                self.assertGreaterEqual(floored, 0.0)
                self.assertLessEqual(floored, cost + 1e-12)
                self.assertLessEqual(cost - floored, bound + 1e-12)

    def test_invalid_contract(self) -> None:
        """Rejects a barrier beyond the original zero-equity level."""
        with self.assertRaises(ValueError):
            model.Contract(barrier=1.4)


class BenchmarkTest(unittest.TestCase):
    """Checks exact formulas independently of the large simulation."""

    def test_tree_martingale(self) -> None:
        """Verifies that two self-financing means coincide on the tree."""
        table: pd.DataFrame = model.tree_table(CONTRACT)
        np.testing.assert_allclose(table["linear_per100"], 40.0)
        np.testing.assert_allclose(table["immediate_per100"], 40.0)
        self.assertTrue((table["cost_pp"] >= -1e-10).all())

    def test_wipeout_tree(self) -> None:
        """Rejects paths outside the bounded-tree benchmark."""
        with self.assertRaises(ValueError):
            model.tree_wealth(CONTRACT, 0.02, 15)

    def test_zero_volatility(self) -> None:
        """Checks the degenerate constant-index limit."""
        self.assertEqual(model.continuous_cost_pp(CONTRACT, 0.0), 0.0)
        self.assertEqual(model.grid_cost_pp(CONTRACT, 0.0, 15), 0.0)

    def test_reflection_integrals(self) -> None:
        """Checks the two Brownian tails by independent quadrature."""
        nodes, weights = np.polynomial.legendre.leggauss(80)
        points = 7.0 * (nodes + 1.0)

        for scale in (0.001, 0.01, 0.03, 0.1, 0.25):
            high: float = 0.0
            low: float = 0.0
            for point, weight in zip(points, weights, strict=True):
                left: float = model.NORMAL.cdf(-point - scale / 2.0)
                right: float = model.NORMAL.cdf(-point + scale / 2.0)
                factor: float = math.exp(scale * point)
                high += weight * (factor * left + right)
                low += weight * (right / factor + left)

            value: float = 7.0 * scale * (CONTRACT.barrier * high - low)
            expected: float = 100.0 * CONTRACT.factor * value
            self.assertAlmostEqual(
                expected, model.continuous_cost_pp(CONTRACT, scale), places=9
            )

    def test_one_interval(self) -> None:
        """Compares the recursion with the folded normal expression."""
        for scale in (0.001, 0.02, 0.25):
            expected: float = 240.0 * math.erf(scale / math.sqrt(8.0))
            self.assertAlmostEqual(
                model.grid_cost_pp(CONTRACT, scale, 1), expected
            )

    def test_reference_values(self) -> None:
        """Locks the original experiment to the analytical benchmarks."""
        scale: float = 0.005 * math.sqrt(15)
        self.assertAlmostEqual(
            model.continuous_cost_pp(CONTRACT, scale), 3.9557902803
        )
        self.assertAlmostEqual(
            model.grid_cost_pp(CONTRACT, scale, 15), 3.2172988971
        )

    def test_small_scale_limit(self) -> None:
        """Tests the same leading fraction for different contract terms."""
        self.assertEqual(model.limiting_fraction(1), 0.5)

        for contract in (CONTRACT, model.Contract(-2.0, 1.1)):
            for count in (1, 3, 15, 60):
                ratio: float = model.grid_cost_pp(contract, 1e-5, count)
                ratio /= model.continuous_cost_pp(contract, 1e-5)
                self.assertAlmostEqual(
                    ratio, model.limiting_fraction(count), delta=5e-5
                )

    def test_non_nested_grids(self) -> None:
        """Rejects grids that might reverse the sampling order."""
        with self.assertRaises(ValueError):
            model.Experiment(steps=(5, 3, 1))

    def test_seed_and_pathwise_order(self) -> None:
        """Replays the same seed and compares every adjacent grid."""
        config: model.Experiment = model.Experiment(paths=2000)
        first: dict[str, model.FloatArray] = model.sample_costs(
            CONTRACT, config
        )
        second: dict[str, model.FloatArray] = model.sample_costs(
            CONTRACT, config
        )
        previous: model.FloatArray = np.zeros(config.paths)

        for label, costs in first.items():
            np.testing.assert_array_equal(costs, second[label])
            self.assertTrue(np.all(costs >= previous - 1e-12))
            previous = costs


if __name__ == "__main__":
    unittest.main()
