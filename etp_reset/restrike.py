"""One-reset inverse products and their monitoring costs.

Prices are relative to the prior close. Time is in minutes. Costs ending
in _pp are percentage points of initial wealth.
"""

import collections
import dataclasses
import math
import pathlib
import statistics
from typing import Final, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from numpy import typing as npt
import pandas as pd

RANDOM_SEED: Final[int] = 20261225
PATH_COUNT: Final[int] = 240_000
NORMAL: Final[statistics.NormalDist] = statistics.NormalDist()
type FloatArray = npt.NDArray[np.float64]
type State = tuple[int, int]
type Distribution = dict[State, float]


@dataclasses.dataclass(frozen=True)
class Contract:
    """Inverse exposure with positive equity at the upper barrier."""

    leverage: float = -3.0
    barrier: float = 1.20

    def __post_init__(self) -> None:
        if not math.isfinite(self.leverage) or self.leverage >= 0.0:
            raise ValueError("Leverage must be finite and negative.")
        if not 1.0 < self.barrier < self.wipeout:
            raise ValueError("Trigger must precede the loss of all equity.")

    @property
    def wipeout(self) -> float:
        """Index level at which the initial linear claim vanishes."""
        return 1.0 - 1.0 / self.leverage

    @property
    def factor(self) -> float:
        """Positive coefficient in the payoff difference."""
        return self.leverage * (self.leverage - 1.0)


def wealth(contract: Contract, reference: float, terminal: float) -> float:
    """Returns algebraic wealth after one reset per initial dollar."""
    capital: float = 1.0 + contract.leverage * (reference - 1.0)
    recovery: float = 1.0 + contract.leverage * (terminal / reference - 1.0)

    return capital * recovery


def path_cost_pp(
    contract: Contract, maximum: FloatArray, terminal: FloatArray
) -> FloatArray:
    """Returns the factored cost on each path, including the endpoint."""
    if np.any(terminal > maximum) or np.any(maximum < contract.barrier):
        raise ValueError("The maximum must include both endpoints.")

    excess: FloatArray = maximum - contract.barrier
    weight: FloatArray = 1.0 - terminal / (contract.barrier * maximum)

    return 100.0 * contract.factor * excess * weight


class Event(NamedTuple):
    """Transcribed 3OIS levels and the disclosed daily product return."""

    date: str
    prior: float
    reference: float
    close: float
    reported_pct: float


EVENTS: Final[tuple[Event, ...]] = (
    Event("2020-03-19", 116.56, 143.58759481517, 144.98, -70.45),
    Event("2020-04-02", 113.65, 148.83, 140.20, -91.62),
)


def event_table(inputs: tuple[Event, ...]) -> pd.DataFrame:
    """Reconstructs daily returns for the historical 3OIS terms only."""
    contract: Contract = Contract()
    rows: list[dict[str, str | float]] = []

    for event in inputs:
        prior: float = event.prior
        reference: float = event.reference / prior
        close: float = event.close / prior

        linear: float = 100.0 * contract.leverage * (close - 1.0)
        instant: float = 100.0 * (wealth(contract, contract.barrier, close) - 1)
        actual: float = 100.0 * (wealth(contract, reference, close) - 1)

        rows.append(
            dict(
                date=str(event.date),
                linear_pct=linear,
                instant_pct=instant,
                reconstructed_pct=actual,
                reported_pct=event.reported_pct,
                vs_linear_pp=actual - linear,
                vs_instant_pp=actual - instant,
            )
        )

    return pd.DataFrame(rows)


def advance_tree(states: Distribution, up_probability: float) -> Distribution:
    """Advances the current node and the highest node by one minute."""
    updated: collections.defaultdict[State, float] = collections.defaultdict(
        float
    )

    for (node, peak), mass in states.items():
        updated[node + 1, max(node + 1, peak)] += mass * up_probability
        updated[node - 1, peak] += mass * (1.0 - up_probability)

    return dict(updated)


def tree_wealth(contract: Contract, step: float, minutes: int) -> FloatArray:
    """Returns three mean wealths per 100 on a bounded martingale tree."""
    if minutes < 0 or step <= 0.0:
        raise ValueError("Use a positive step and nonnegative time.")
    if step * minutes >= math.log(contract.wipeout / contract.barrier):
        raise ValueError("The tree must stay below the wipeout level.")

    probability: float = 1.0 / (1.0 + math.exp(step))
    states: Distribution = {(0, 0): 1.0}

    for _ in range(minutes):
        states = advance_tree(states, probability)

    mean: FloatArray = np.zeros(3)
    for (node, peak), mass in states.items():
        close: float = contract.barrier * math.exp(step * node)
        high: float = contract.barrier * math.exp(step * peak)
        levels: tuple[float, ...] = (1.0, contract.barrier, high)

        mean += mass * np.array([wealth(contract, x, close) for x in levels])

    return 100.0 * mean


def tree_table(contract: Contract) -> pd.DataFrame:
    """Compares the linear, immediate and peak rules on the tree."""
    rows: list[list[float]] = []

    for step in (0.0025, 0.005):
        for minutes in (0, 1, 5, 10, 15):
            values: FloatArray = tree_wealth(contract, step, minutes)
            rows.append([step, minutes, *values, values[1] - values[2]])

    return pd.DataFrame(
        rows,
        columns=[
            "log_step",
            "minutes",
            "linear_per100",
            "immediate_per100",
            "maximum_per100",
            "cost_pp",
        ],
    )


def continuous_cost_pp(contract: Contract, scale: float) -> float:
    """Evaluates the continuous cost at volatility times square root time."""
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("The volatility scale must be finite and nonnegative.")

    half: float = scale / 2.0
    # Compute g(v) - 1 directly to avoid subtracting nearly equal numbers.
    excess: float = math.erf(half / math.sqrt(2.0))
    excess += 0.5 * scale**2 * NORMAL.cdf(half) + scale * NORMAL.pdf(half)

    cost: float = (contract.barrier - 1.0) * excess + 0.5 * scale**2
    return 100.0 * contract.factor * cost


def spitzer_moment(weights: FloatArray) -> float:
    """Returns the last exponential moment of the sampled extremum."""
    moments: FloatArray = np.ones(len(weights) + 1)

    for end in range(1, len(moments)):
        past: FloatArray = moments[:end][::-1]
        moments[end] = np.dot(weights[:end], past) / end

    return float(moments[-1])


def grid_cost_pp(contract: Contract, scale: float, intervals: int) -> float:
    """Computes the exact equal-grid mean via two Spitzer recursions."""
    if intervals < 1 or scale < 0.0 or not math.isfinite(scale):
        raise ValueError("Check the interval count and volatility scale.")

    weights: FloatArray = np.array(
        [
            2.0 * NORMAL.cdf(0.5 * scale * math.sqrt(k / intervals))
            for k in range(1, intervals + 1)
        ]
    )

    high: float = spitzer_moment(weights)
    low: float = spitzer_moment(2.0 - weights)
    cost: float = contract.barrier * (high - 1.0) + (low - 1.0)

    return 100.0 * contract.factor * cost


def limiting_fraction(intervals: int) -> float:
    """Returns the fraction captured as the volatility scale tends to zero."""
    if intervals < 1:
        raise ValueError("At least one interval is required.")

    total: float = math.fsum(
        1.0 / math.sqrt(k) for k in range(1, intervals + 1)
    )
    return total / (2.0 * math.sqrt(intervals))


def convergence_table(contract: Contract) -> pd.DataFrame:
    """Evaluates the fixed-grid limit at decreasing volatility scales."""
    rows: list[list[float]] = []

    for count in (1, 3, 15, 60):
        limit: float = limiting_fraction(count)

        for scale in (0.1, 0.01, 0.001, 0.0001, 0.00001):
            exact: float = continuous_cost_pp(contract, scale)
            ratio: float = grid_cost_pp(contract, scale, count) / exact
            rows.append([count, scale, ratio, limit, abs(ratio - limit)])

    return pd.DataFrame(
        rows, columns=["intervals", "scale", "ratio", "limit", "abs_error"]
    )


@dataclasses.dataclass(frozen=True)
class Experiment:
    """Simulation settings shared by every grid on the same paths."""

    minutes: int = 15
    sigma: float = 0.005
    paths: int = PATH_COUNT
    seed: int = RANDOM_SEED
    steps: tuple[int, ...] = (15, 5, 1)

    def __post_init__(self) -> None:
        if self.minutes <= 0 or self.paths < 2:
            raise ValueError("Use positive time and at least two paths.")
        if not math.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError("Use positive finite volatility.")
        if not self.steps or any(s < 1 or self.minutes % s for s in self.steps):
            raise ValueError("All grid steps must divide the window.")
        if any(a % b for a, b in zip(self.steps, self.steps[1:], strict=False)):
            raise ValueError("Grids must be nested, from coarse to fine.")

    @property
    def scale(self) -> float:
        """Volatility over the whole observation window."""
        return self.sigma * math.sqrt(self.minutes)


def sample_logs(
    config: Experiment, generator: np.random.Generator
) -> FloatArray:
    """Simulates one-minute log changes relative to the trigger."""
    shocks: FloatArray = generator.standard_normal(
        (config.paths, config.minutes)
    )
    changes: FloatArray = config.sigma * shocks - 0.5 * config.sigma**2

    return np.column_stack((np.zeros(config.paths), changes.cumsum(axis=1)))


def bridge_peaks(
    logs: FloatArray, sigma: float, generator: np.random.Generator
) -> FloatArray:
    """Samples continuous log maxima conditional on the minute endpoints."""
    left: FloatArray = logs[:, :-1]
    right: FloatArray = logs[:, 1:]
    draws: FloatArray = generator.exponential(size=left.shape)

    distance: FloatArray = np.sqrt((left - right) ** 2 + 2.0 * sigma**2 * draws)
    peaks: FloatArray = 0.5 * (left + right + distance)

    return np.asarray(peaks.max(axis=1), dtype=np.float64)


def sample_costs(
    contract: Contract, config: Experiment
) -> dict[str, FloatArray]:
    """Uses the same paths for all grids and a fresh local random stream."""
    generator: np.random.Generator = np.random.default_rng(config.seed)
    logs: FloatArray = sample_logs(config, generator)
    terminal: FloatArray = contract.barrier * np.exp(logs[:, -1])
    costs: dict[str, FloatArray] = {}

    for step in config.steps:
        high: FloatArray = contract.barrier * np.exp(
            logs[:, ::step].max(axis=1)
        )
        costs[f"{step} min"] = path_cost_pp(contract, high, terminal)

    peak: FloatArray = bridge_peaks(logs, config.sigma, generator)
    continuous: FloatArray = contract.barrier * np.exp(peak)
    costs["Continuous"] = path_cost_pp(contract, continuous, terminal)

    return costs


def standard_error(values: FloatArray) -> float:
    """Returns the Monte Carlo standard error of a sample mean."""
    return float(values.std(ddof=1)) / math.sqrt(len(values))


def monitoring_table(costs: dict[str, FloatArray]) -> pd.DataFrame:
    """Estimates marginal means and paired gaps in percentage points."""
    rows: list[dict[str, str | float]] = []

    for label, values in costs.items():
        missed: FloatArray = costs["Continuous"] - values
        mean: float = float(values.mean())
        error: float = standard_error(values)

        rows.append(
            dict(
                monitoring=label,
                cost_pp=mean,
                mcse_pp=error,
                low95=mean - 1.96 * error,
                high95=mean + 1.96 * error,
                missed_vs_continuous_pp=float(missed.mean()),
                paired_mcse_pp=standard_error(missed),
            )
        )

    return pd.DataFrame(rows)


def benchmark_table(
    contract: Contract, config: Experiment, estimates: pd.DataFrame
) -> pd.DataFrame:
    """Joins simulation estimates to matching analytical grid costs."""
    exact: dict[str, float] = {
        f"{step} min": grid_cost_pp(
            contract, config.scale, config.minutes // step
        )
        for step in config.steps
    }
    exact["Continuous"] = continuous_cost_pp(contract, config.scale)

    result: pd.DataFrame = estimates[
        ["monitoring", "cost_pp", "mcse_pp"]
    ].copy()
    result["exact_pp"] = result["monitoring"].map(exact)
    residual: pd.Series[float] = result["cost_pp"] - result["exact_pp"]
    result["error_in_se"] = residual / result["mcse_pp"]
    result["exact_gap_pp"] = exact["Continuous"] - result["exact_pp"]

    return result


def plot_monitoring(table: pd.DataFrame, destination: pathlib.Path) -> None:
    """Saves analytical means and 95 percent Monte Carlo intervals."""
    figure, axes = plt.subplots(figsize=(8, 3.6), layout="constrained")
    positions: FloatArray = np.arange(len(table), dtype=np.float64)

    axes.barh(positions, table["exact_pp"], height=0.36, color="#b4d7d3")
    axes.errorbar(
        table["cost_pp"],
        positions,
        xerr=1.96 * table["mcse_pp"],
        fmt="o",
        markersize=4,
        capsize=4,
        color="#193451",
    )

    for row, value in enumerate(table["exact_pp"]):
        axes.text(value + 0.09, row, f"{value:.3f}", va="center")

    axes.set_yticks(positions, labels=table["monitoring"])
    axes.invert_yaxis()
    axes.set_xlim(0, 1.2 * table["exact_pp"].max())
    axes.set_xlabel("Cost relative to immediate reset (percentage points)")
    axes.set_title("Analytical costs and simulated 95% intervals", loc="left")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(length=0, pad=6)

    figure.savefig(destination, dpi=160)
    plt.close(figure)
