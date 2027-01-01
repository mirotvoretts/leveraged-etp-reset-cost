"""Exact rational checks for both inequalities in Proposition C.3."""

from fractions import Fraction as Q
from typing import Final

START: Final[Q] = Q(6, 5)
BARRIER: Final[Q] = Q(4, 3)
HIGH: Final[Q] = Q(7, 5)
ENDS: Final[tuple[Q, ...]] = (Q(1), Q(11, 10), HIGH)
MASSES: Final[tuple[Q, ...]] = (Q(17, 40), Q(1, 10), Q(19, 40))
ROWS: Final[dict[Q, tuple[int, ...]]] = {
    Q(1): (57, 0, 0),
    Q(129, 100): (11, 0, 29),
    Q(13, 10): (0, 6, 12),
    BARRIER: (0, 10, 35),
}


def exact_wealth(price: Q, end: Q) -> Q:
    """Computes floored wealth with exact arithmetic."""
    return max(Q(0), (4 - 3 * price) * (4 - 3 * end / price))


def witness() -> tuple[Q, Q]:
    """Validates the joint law and returns its touch mass and cost."""
    hit: Q = Q(0)
    cost: Q = Q(0)
    totals: list[Q] = [Q(0) for _ in ENDS]

    for price, counts in ROWS.items():
        drift: Q = Q(0)
        for index, end in enumerate(ENDS):
            mass: Q = Q(counts[index], 160)
            totals[index] += mass
            drift += mass * (end - price)

            peak: Q = max(START, price, end)
            if peak >= BARRIER:
                hit += mass
            cost += mass * (exact_wealth(START, end) - exact_wealth(peak, end))

        if drift != 0:
            raise ArithmeticError("The row violates the martingale equation.")

    if tuple(totals) != MASSES or sum(totals) != 1:
        raise ArithmeticError("Terminal masses do not match.")

    return hit, cost


def cubic_margin(end: Q, offset: Q, center: Q) -> Q:
    """Bounds the dual residual polynomial below via strong convexity."""
    # P(x) = a*x**3 + b*x**2 + c*x + e.
    rate: Q = Q(73, 500)
    a: Q = Q(12)
    b: Q = rate - offset - 12 * (HIGH + START + end / START)
    c: Q = (
        offset * HIGH - rate * end + 12 * (HIGH * (START + end / START) + end)
    )
    e: Q = -12 * HIGH * end

    value: Q = ((a * center + b) * center + c) * center + e
    derivative: Q = (3 * a * center + 2 * b) * center + c
    curvature: Q = 6 * a * START + 2 * b

    if curvature <= 0:
        raise ArithmeticError("A positive lower curvature bound is required.")

    return value - derivative**2 / (2 * curvature)


def strict_gap() -> Q:
    """Certifies a strict midpoint gap, without numerical optimisation."""
    margins: tuple[Q, Q] = (
        cubic_margin(Q(1), Q(0), Q(129, 100)),
        cubic_margin(Q(11, 10), Q(63, 1000), Q(1297, 1000)),
    )

    if min(margins) <= 0:
        raise ArithmeticError("The cubic certificate failed.")

    hit, cost = witness()
    left: Q = Q(19, 200) + Q(73, 500) * MASSES[2] + Q(63, 1000) * MASSES[1]
    right: Q = Q(4, 25)

    if hit != (MASSES[2] + Q(3, 5)) / 2:
        raise ArithmeticError("The witness misses the midpoint quote.")

    return cost - (left + right) / 2
