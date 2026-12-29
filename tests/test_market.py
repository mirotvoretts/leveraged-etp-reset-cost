"""Tests for trigger events on synthetic candles without network access."""

import unittest
from typing import Any
from unittest import mock

import pandas as pd

from etp_reset import market


def candle(opening: int, price: float) -> list[Any]:
    """Builds a candle whose four prices are equal."""
    return [opening, *(str(price),) * 4, "0", 0, "20000000"]


class MarketTest(unittest.TestCase):
    """Checks event detection, normalisation and the empirical law."""

    def test_candidates(self) -> None:
        """A trigger needs adjacent days, turnover and a large rise."""
        day: int = market.stamp(market.FIRST)
        rows: list[Any] = [
            candle(day, 1.0),
            candle(day + market.DAY, 1.2),
            candle(day + 2 * market.DAY, 1.3),
            candle(day + 4 * market.DAY, 2.0),
        ]
        with mock.patch.object(market, "candles", return_value=rows):
            found: list[market.Candidate] = market.candidates("X")
        self.assertEqual([item.day for item in found], [day + market.DAY])

    def test_event(self) -> None:
        """Peaks and terminal prices are measured from the trigger second."""
        start: int = 30_000
        prices: dict[int, float] = {0: 126.0, 60: 130.2, 61: 134.4}
        minutes: list[Any] = [candle(0, 126.0)]
        seconds: list[Any] = [
            candle(0, 110.0),
            *(
                candle(start + 1000 * second, price)
                for second, price in prices.items()
            ),
            candle(start + 900_000, 117.6),
            candle(start + 901_000, 500.0),
        ]
        item: market.Candidate = market.Candidate("X", 0, 100.0, 2e7)
        with mock.patch.object(
            market, "candles", side_effect=[minutes, seconds]
        ):
            row: dict[str, Any] | None = market.event(item)
        assert row is not None
        self.assertEqual(row["overshoot"], 1.05)
        self.assertEqual(row["seconds_seen"], 4)
        self.assertAlmostEqual(row["peak_seconds"], 1.28)
        # The later minutes carry the last seen price forward.
        self.assertAlmostEqual(row["peak_minutes"], 1.28)
        self.assertAlmostEqual(row["terminal"], 1.12)

    def test_empirical_law(self) -> None:
        """The law keeps the mean at the trigger and pools equal prices."""
        law = market.empirical_law(pd.Series([1.0, 1.0, 1.2, 1.5]))
        self.assertEqual(len(law.prices), 3)
        self.assertAlmostEqual(law.masses[0], 0.5)


if __name__ == "__main__":
    unittest.main()
