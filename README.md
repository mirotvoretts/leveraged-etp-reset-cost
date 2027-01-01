# Sharp Asymptotics for Discretely Monitored Martingale Maxima

**With applications to leveraged products**

[[`Paper`](reports/paper/main.tex)] [[`Notebooks`](notebooks)] [[`Figures`](reports/figures)] [[`Tables`](reports/tables)] [[`BibTeX`](#citing-this-work)]

![Scaled gap between the cost of the explicit observation levels and its limit](reports/figures/date_constant.png?raw=true)

How much can the observed maximum of a martingale cost when only its terminal law is known and prices are seen at k dates? The question comes from leveraged products that reset during the trading day at the worst price of an observation window. This project compares that rule with an immediate reset at the trigger. For every terminal law with mass above the wipeout level, the largest expected cost lies below its limit by Gamma^2 / (2k) to first order, where Gamma is an explicit integral, and the probability of a total loss does not change this constant. The plot shows the scaled gap for the explicit observation levels and the constant as a dashed line.

With a single interior date the probability of a total loss does matter. The figures below show the bounds for two and three terminal prices.

<p float="left">
  <img src="reports/figures/frontier.png?raw=true" width="49%" />
  <img src="reports/figures/record_gap.png?raw=true" width="49%" />
</p>

## Installation

The code requires `python==3.12.*`. Clone the repository locally and install from its root with

```
python -m pip install -r requirements.txt
```

This installs the `etp_reset` package, the pinned numerical libraries and JupyterLab. The following optional dependencies are necessary for formatting, lint and type checks.

```
python -m pip install -r requirements-dev.txt
```

## Getting Started

The bounds can be evaluated in a few lines. Costs are fractions of initial wealth, so multiply by 100 for percentage points:

```python
from etp_reset import records

law = records.family_law(0.2)
lower = records.tail_minimum(law, 0.5)
upper = records.family_upper(0.2, 0.5)
print(f"{100 * lower:.2f} to {100 * upper:.2f} pp")
```

```
11.50 to 16.44 pp
```

This is the cost range at a 50 percent hit probability when the middle price has mass 0.2. The upper end applies to one interior observation.

The diffusion benchmark shows how the cost grows with the monitoring frequency. Here for a 15-minute window with 1-minute observations, and in the continuous limit:

```python
import math

from etp_reset import restrike

contract = restrike.Contract()
scale = 0.005 * math.sqrt(15)
print(f"{restrike.grid_cost_pp(contract, scale, 15):.3f} pp")
print(f"{restrike.continuous_cost_pp(contract, scale):.3f} pp")
```

```
3.217 pp
3.956 pp
```

<p align="center">
  <img src="reports/figures/monitoring.png?raw=true" width="70%" />
</p>

See the notebooks on [the diffusion benchmark](notebooks/01-monitoring-cost-ipanov-27_12_2026.ipynb), [two terminal prices](notebooks/02-binary-bounds-ipanov-27_12_2026.ipynb), [general terminal laws](notebooks/03-terminal-laws-ipanov-27_12_2026.ipynb) [frequent observation](notebooks/04-date-limit-ipanov-27_12_2026.ipynb) and [observed windows](notebooks/05-market-windows-ipanov-29_12_2026.ipynb) for more details.

## Main Results

- **Theorem 3.2:** for every terminal law with mass above the wipeout level, the largest expected cost with k observation dates is below its limit by Gamma^2 / (2k) to first order. Gamma is an explicit integral. The convergence is uniform over all feasible wipeout probabilities, and explicit observation levels attain the constant.
- **Theorem 3.1:** bounds of order 1/k for the gap at every k. If only the prices at the dates are observed, the limit does not depend on the wipeout probability.
- **Proposition 4.1:** if a continuous path is observed at all times, the wipeout probability still lowers the upper bound.
- **Theorem 2.3 and Proposition 2.4:** a sharp minimum under any integrable terminal law, and the cost as a strip of one-touch probabilities minus an overshoot term.
- **Theorem 5.2 and Corollary 5.3:** the upper bound for one interior date, any inverse leverage and any number of terminal prices below the trigger, with one price above the barrier. An exact criterion for strict concavity.
- **Theorem 5.4 and Corollary 5.5:** the error of a fixed price grid for one date is of order N^-2, and this order is optimal. A grid of observed prices needs one extra level just below the barrier.
- **Section 6.2:** in 8515 windows of coin prices the mean cost of a hypothetical product with these terms is between 61 and 68 percent of the worst case at one observation per minute.
- **Appendices:** a diffusion benchmark (A), two terminal prices (B), proofs and a rational counterexample for three prices (C), linear programs on record flows (D) and the data (E).

All inputs except those of Section 6.2 and Table 1 are synthetic. Section 6.2 uses public spot prices from Binance. The results are conditional bounds under a single reset with a terminal floor. They do not measure option prices or issuer costs.

## Reproducing the Results

Run the tests and open the notebooks:

```
python -m unittest discover -s tests
jupyter lab notebooks
```

Restart and run all cells. Each notebook rewrites its files in `reports/tables` and `reports/figures`. No downloads are needed after installation. To rebuild the event table of Section 6.2 from public prices, delete `data/raw` and run `python -m etp_reset.market`, which takes about 20 minutes. The other notebooks are deterministic. The simulation in Appendix A and the bootstrap of Section 6.2 use `RANDOM_SEED = 20261225`.

| Notebook | Paper | Module |
|---|---|---|
| [`01-monitoring-cost`](notebooks/01-monitoring-cost-ipanov-27_12_2026.ipynb) | Section 1, Appendix A | `restrike.py` |
| [`02-binary-bounds`](notebooks/02-binary-bounds-ipanov-27_12_2026.ipynb) | Appendix B | `frontier.py` |
| [`03-terminal-laws`](notebooks/03-terminal-laws-ipanov-27_12_2026.ipynb) | Section 2.3, Appendices C and D | `records.py`, `certificate.py` |
| [`04-date-limit`](notebooks/04-date-limit-ipanov-27_12_2026.ipynb) | Sections 3, 4 and 6.1 | `envelope.py` |
| [`05-market-windows`](notebooks/05-market-windows-ipanov-29_12_2026.ipynb) | Section 6.2 | `market.py`, `envelope.py` |

### Outputs for the three-price example

| File | Interpretation |
|---|---|
| `tail_minimum.csv`, `sharp_three.csv` | Exact formulas evaluated numerically for middle mass 0.1. |
| `record_gap.png` | Chord comparison and a rational witness for Proposition C.3. |
| `family_audit.csv` | 77 one-date full path checks with quote-dependent split levels. |
| `curvature.csv`, `curvature.png` | Exact formula evaluated at 401 quotes for middle mass 0.2. The plotted slope uses finite differences. |
| `record_audit.csv` | 45 fixed-grid checks of both extrema using two constraint systems and one solver. |
| `record_bins.csv` | Lower and upper scores for the unrestricted supremum at several resolutions. |
| `bracket_check.csv` | One-date comparison to Theorem C.4. |

The suffix `_pp` means percentage points. Other costs use fractions of initial wealth. The full path and bin programs use dense matrices for small validation cases. The bin error bound is independent of the number of dates, but the history count can grow combinatorially. Solver tolerances apply. The rational witness uses no linear programming.

## License

The code is licensed under the [MIT license](LICENSE). The paper in `reports/paper` is not covered by that license: copyright Ilya Panov, all rights reserved.

## Citing This Work

If you use this work in your research, please use the following BibTeX entry.

```
@unpublished{panov2027sharp,
  title={Sharp Asymptotics for Discretely Monitored Martingale Maxima with Applications to Leveraged Products},
  author={Panov, Ilya},
  note={Working draft},
  year={2027}
}
```
