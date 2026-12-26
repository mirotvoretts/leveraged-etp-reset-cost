"""Tests for general laws and exact arithmetic certificates."""

from fractions import Fraction as Q
import unittest

import numpy as np

from etp_reset import certificate
from etp_reset import records

LAW: records.Law = records.Law()
GRID: records.Levels = (1.0, 1.1, 1.2, 1.25, 1.29, 1.3, 4 / 3, 1.4)


class GeneralLawTest(unittest.TestCase):
    """Validates formulas and independent numerical representations."""

    def test_midpoint(self) -> None:
        """Checks exact terminal totals, row means and cost."""
        self.assertEqual(certificate.witness(), (Q(43, 80), Q(185369, 1118000)))
        self.assertGreater(certificate.strict_gap(), 0)

    def test_slopes(self) -> None:
        """Checks both slopes, the kink and the forced upper endpoint."""
        self.assertAlmostEqual(records.upper_example(0.475), 0.1702829364874)
        self.assertAlmostEqual(records.upper_example(0.575), 0.16312751432256)
        self.assertAlmostEqual(records.upper_example(0.6), 0.16)
        self.assertGreater(
            records.upper_example(0.5375), float(certificate.witness()[1])
        )

    def test_primal_splits(self) -> None:
        """Reconstructs the optimal branches independently of the dual sum."""
        first: float = records.split_level(1.0)
        rate: float = records.marginal_value(1.0, first)
        second: float = records.split_level(1.1, rate)

        for quote in (0.475, 0.5375, 0.575, 0.6):
            middle: float = min(quote - 0.475, 0.1)
            low: float = quote - 0.475 - middle
            high: float = 0.475 - 3.5 * middle - 5.0 * low
            high -= (0.1 - middle) * records.resource_ratio(1.1, second)
            split: float = high / records.resource_ratio(1.0, first)
            self.assertTrue(-1e-12 <= split <= 0.425 - low)
            value: float = 0.095 + 0.5 * middle + 0.6 * low
            value += split * LAW.cost(first, 1.0)
            value += (0.1 - middle) * LAW.cost(second, 1.1)
            self.assertAlmostEqual(value, records.upper_example(quote))

    def test_family_special_case(self) -> None:
        """Recovers the earlier formula for the original masses."""
        for quote in np.linspace(0.475, 0.6, 51):
            self.assertAlmostEqual(
                records.family_upper(0.1, quote), records.upper_example(quote)
            )

    def test_curvature(self) -> None:
        """Detects strict concavity and two affine outer regions."""

        def gap(quote: float) -> float:
            """Returns twice the deviation from a local chord."""
            return (
                2.0 * records.family_upper(0.2, quote)
                - records.family_upper(0.2, quote - 0.005)
                - records.family_upper(0.2, quote + 0.005)
            )

        self.assertAlmostEqual(gap(0.47), 0.0)
        self.assertAlmostEqual(gap(0.54), 0.0)
        self.assertGreater(gap(0.505), 1e-5)

    def test_family_endpoints(self) -> None:
        """At maximum hit mass the two cost bounds coincide."""
        for mass in (0.01, 2 / 15, 0.2, 0.26, 0.4, 0.66):
            law: records.Law = records.family_law(mass)
            limit: float = records.family_limit(mass)
            self.assertAlmostEqual(
                records.family_upper(mass, limit),
                records.tail_minimum(law, limit),
            )
            with self.assertRaises(ValueError):
                records.family_upper(mass, limit + 0.001)

    def test_lower_break(self) -> None:
        """Distinguishes the two slopes at the split atom."""
        for quote, expected in ((0.475, 0.095), (0.575, 0.145), (0.6, 0.16)):
            self.assertAlmostEqual(records.tail_minimum(LAW, quote), expected)

    def test_infeasible(self) -> None:
        """Rejects quotes outside both ends of the interval."""
        for quote in (0.46, 0.61):
            with self.assertRaises(ValueError):
                records.tail_minimum(LAW, quote)

    def test_degenerate(self) -> None:
        """Allows zero probability when the asset stays constant."""
        constant: records.Law = records.Law((1.2,), (1.0,))
        self.assertEqual(records.tail_minimum(constant, 0.0), 0.0)

    def test_bad_grid(self) -> None:
        """Requires terminal prices for the early revelation argument."""
        with self.assertRaises(ValueError):
            records.record_bounds(LAW, GRID[1:], 2, 0.55)

    def test_flow(self) -> None:
        """Compares the compressed program and a full path program."""
        for dates in (1, 2, 3):
            direct: records.Range = records.path_bounds(
                LAW, GRID, dates, 0.5375
            )
            compressed: records.Range = records.record_bounds(
                LAW, GRID, dates, 0.5375
            )
            np.testing.assert_allclose(direct[:2], compressed[:2], atol=1e-10)

    def test_binary_enclosure(self) -> None:
        """Recovers the known one-date binary result inside the enclosure."""
        law: records.Law = records.Law((1.0, 1.4), (0.5, 0.5))
        result: records.Range = records.bin_bounds(law, 1, 0.55, 64)

        self.assertLessEqual(result.lower, 0.16625502864512)
        self.assertGreaterEqual(result.upper, 0.16625502864512)

    def test_barrier_atom(self) -> None:
        """Includes a terminal atom exactly at the barrier."""
        law: records.Law = records.Law((1.0, 4 / 3), (0.4, 0.6))
        expected: float = records.tail_minimum(law, 0.6)
        result: records.Range = records.bin_bounds(law, 2, 0.6, 8)
        self.assertAlmostEqual(expected, 0.16)
        # A move to 1.25 or 1.0 adds 0.04 on the lower terminal branch.
        self.assertGreaterEqual(result.lower, expected + 0.04 - 1e-10)
        self.assertGreaterEqual(result.upper, result.lower)

    def test_unattained(self) -> None:
        """Checks the last bin when the sharp upper value is only a limit."""
        law: records.Law = records.Law((1.0, 1.6), (2 / 3, 1 / 3))
        result: records.Range = records.bin_bounds(law, 1, 1 / 3, 64)
        self.assertLess(result.lower, 0.16)
        self.assertGreaterEqual(result.upper, 0.16 - 1e-10)


if __name__ == "__main__":
    unittest.main()
