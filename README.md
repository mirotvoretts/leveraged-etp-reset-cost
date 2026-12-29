# The Cost of the Worst Price

**Intraday resets in leveraged exchange-traded products**

[[`Paper`](reports/paper/main.tex)] [[`Notebooks`](notebooks)] [[`Figures`](reports/figures)] [[`Tables`](reports/tables)] [[`BibTeX`](#citing-this-work)]

![Sharp upper cost bound and its slope](reports/figures/curvature.png?raw=true)

A leveraged product that resets during the trading day can set its new reference at the **worst price** of an observation window. This project measures what that rule costs the holder compared with an immediate reset at the trigger. It gives sharp bounds on the expected cost when only the terminal price distribution and the probability of a total loss are known. Prices in between only have to form a martingale. The plot shows the upper bound for one three-price family: the shaded interval is where it is strictly concave.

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

- **Theorem 4.1:** a sharp minimum under any positive integrable terminal law of the specified mean, with at least one interior observation.
- **Proposition 4.2 and Theorem 4.3:** linear interpolation fails for both bounds. An exact upper formula is given for the same example.
- **Theorem 4.4:** a classification of when the one-date upper bound contains a strictly concave segment. With middle mass 0.2 this occurs between approximately 49.03 and 52.10 percent hit probability.
- **Theorem 4.5:** a reduction of the finite grid problem to record flows. No fixed finite grid can reproduce every quote on a strictly concave segment.
- **Theorem 4.6:** a bracket for the unrestricted maximum or supremum that preserves the hit probability in the mathematical program.

- **Theorem 5.4 and Corollary 5.5:** the one-date upper bound for any inverse leverage and any number of terminal prices below the trigger, with one price above the barrier. A criterion for strict concavity, and an explicit window for three prices.
- **Theorem 5.6:** a fixed price grid for one date has error of order N^-2, and this order is optimal.
- **Proposition 6.1:** the expected cost equals a strip of one-touch probabilities minus an overshoot term.
- **Theorem 6.3:** the gap between the upper bound with k dates and its limit has exact order 1/k. If prices may jump between observations, the limit does not depend on the hit probability, so the curvature above matters only when observation is sparse.
- **Proposition 6.4:** for continuous paths the hit probability still lowers the upper bound.
- **Theorem 6.5:** the sharp constant of that rate for every terminal law with mass above the wipeout level, with record levels that attain it.

- **Section 7:** in 8515 windows of coin prices the mean cost of a hypothetical product with these terms is between 61 and 68 percent of the worst case at one observation per minute.

All inputs of Sections 4 to 6 are synthetic. Section 7 uses public spot prices from Binance. The results are conditional bounds under a single reset with a terminal floor. They do not measure option prices or issuer costs.

## Reproducing the Results

Run the tests and open the notebooks:

```
python -m unittest discover -s tests
jupyter lab notebooks
```

Restart and run all cells. Each notebook rewrites its files in `reports/tables` and `reports/figures`. No downloads are needed after installation. To rebuild the event table of Section 7 from public prices, delete `data/raw` and run `python -m etp_reset.market`, which takes about 20 minutes. Sections 3 to 6 are deterministic. The simulations for Sections 1 and 2 and the bootstrap of Section 7 use `RANDOM_SEED = 20261225`.

| Notebook | Paper | Module |
|---|---|---|
| [`01-monitoring-cost`](notebooks/01-monitoring-cost-ipanov-27_12_2026.ipynb) | Sections 1 and 2 | `restrike.py` |
| [`02-binary-bounds`](notebooks/02-binary-bounds-ipanov-27_12_2026.ipynb) | Section 3 | `frontier.py` |
| [`03-terminal-laws`](notebooks/03-terminal-laws-ipanov-27_12_2026.ipynb) | Section 4 | `records.py`, `certificate.py` |
| [`04-date-limit`](notebooks/04-date-limit-ipanov-27_12_2026.ipynb) | Section 6 | `envelope.py` |
| [`05-market-windows`](notebooks/05-market-windows-ipanov-29_12_2026.ipynb) | Section 7 | `market.py`, `envelope.py` |

### Section 4 outputs

| File | Interpretation |
|---|---|
| `tail_minimum.csv`, `sharp_three.csv` | Exact formulas evaluated numerically for middle mass 0.1. |
| `record_gap.png` | Chord comparison and a rational witness for Proposition 4.2. |
| `family_audit.csv` | 77 one-date full path checks with quote-dependent split levels. |
| `curvature.csv`, `curvature.png` | Exact formula evaluated at 401 quotes for middle mass 0.2. The plotted slope uses finite differences. |
| `record_audit.csv` | 45 fixed-grid checks of both extrema using two constraint systems and one solver. |
| `record_bins.csv` | Lower and upper scores for the unrestricted supremum at several resolutions. |
| `bracket_check.csv` | One-date comparison to Theorem 4.3. |

The suffix `_pp` means percentage points. Other costs use fractions of initial wealth. The full path and bin programs use dense matrices for small validation cases. The bin error bound is independent of the number of dates, but the history count can grow combinatorially. Solver tolerances apply. The rational witness uses no linear programming.

## License

The code is licensed under the [MIT license](LICENSE). The paper in `reports/paper` is not covered by that license: copyright Ilya Panov, all rights reserved.

## Citing This Work

If you use this work in your research, please use the following BibTeX entry.

```
@unpublished{panov2026worstprice,
  title={The Cost of the Worst Price: Intraday Resets in Leveraged Exchange-Traded Products},
  author={Panov, Ilya},
  note={Working draft},
  year={2026}
}
```
