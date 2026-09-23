# qq-plot-from-scratch

A quantile-quantile plot, built from the algorithm up.

Nothing here calls `scipy.stats.probplot`. Quantile estimation, the QQ point
construction, both reference-line fits and the deviation readout are all
implemented directly, so every step of the plot is inspectable. NumPy is used
for array arithmetic only, and the quantile estimator is checked against
`numpy.quantile` in the test suite.

## Why QQ plots matter

Summary statistics hide shape. Two samples can share a mean and a standard
deviation and still be entirely different distributions. A QQ plot compares
them the honest way: percentile by percentile.

Take the 10th percentile of each sample, and plot one against the other. Then
the 20th, the 30th, and so on. If the two distributions have the same shape
(up to a shift and a scale) every one of those pairs falls on a straight line.
Where the points bend away from the line, the percentiles disagree — and the
*direction* of the bend tells you how. A curve rising above the line at the
right end means the y-sample's upper tail is heavier; an S-shape means the
tails differ in both directions; a bow means skew.

The special case that gets used most often replaces the second sample with the
quantiles of a theoretical distribution. Plotting your data against the normal
quantiles is the standard visual normality check — the one worth doing before
any method that assumes normal residuals.

## The algorithm

1. **Choose a percentile grid.** For example the deciles `0.1, 0.2, ..., 0.9`,
   or a much finer grid. More levels means a more faithful plot.
2. **Take matching quantiles.** At each level `p`, compute the `p`-quantile of
   the x-sample and the `p`-quantile of the y-sample. Picture a vertical line
   at the first and a horizontal line at the second: their intersection is one
   QQ point.
3. **Add a reference line.** Two are implemented:
   - the **quartile line**, through the QQ points at the 25th and 75th
     percentile levels — robust, because it only looks at the middle of both
     distributions and ignores the tails where outliers live;
   - the **OLS line**, a least-squares fit to the whole scatter — convenient,
     but every point pulls on it, so a single extreme observation can tilt it
     and hide the very departure the plot exists to show.
4. **Read the deviation.** Points hugging the line mean the percentiles line
   up. The `deviation` metric turns that into a number: the root-mean-square
   vertical distance from the line, divided by the spread of the y quantiles so
   that it can be compared across datasets of different scales.
5. **Theoretical variant.** Replace the x-sample with the inverse CDF of a
   reference law (normal by default; uniform and exponential also provided).

Quantiles themselves use the standard **type-7** definition: sort the sample,
map `p` onto the fractional index `h = (n - 1) * p`, and linearly interpolate
between the two neighbouring order statistics.

## Code map

```
qq-plot-from-scratch/
├── qqplot/
│   ├── __init__.py          Public API re-exports; lazily loads the plotting
│   │                        layer so importing the maths never pulls in
│   │                        matplotlib.
│   ├── quantiles.py         The foundation. Order statistics, the type-7
│   │                        quantile estimator, and percentile-grid builders.
│   │                        Depends on nothing else in the package.
│   ├── qqplot.py            The construction. Turns two samples (or one sample
│   │                        plus a reference law) into a QQPoints record of
│   │                        matched quantile pairs. Also holds the inverse
│   │                        CDFs for the theoretical distributions.
│   ├── reference_line.py    The interpretation. Fits the quartile line and the
│   │                        OLS line, exposes the identity line y = x, and
│   │                        computes the deviation of a scatter from any line.
│   └── plotting.py          The presentation. Matplotlib rendering: single
│                            plots, multi-panel grids, and an illustration of
│                            how one QQ point is built from crossing lines.
├── tests/
│   ├── conftest.py          Puts the project root on sys.path.
│   ├── test_quantiles.py    Estimator agrees with numpy.quantile across sizes
│   │                        and edge cases; known interpolated values.
│   ├── test_qqplot.py       Identical laws hug y = x; linear transforms stay
│   │                        straight; normality check passes for normal data
│   │                        and fails for skewed data.
│   ├── test_reference_line.py
│   │                        Quartile line holds under an injected outlier
│   │                        while OLS shifts materially; deviation is larger
│   │                        for mismatched distributions than matched ones.
│   └── test_plotting.py     Headless smoke tests for the rendering layer.
├── demo.py                  Six illustrative studies; writes PNGs to output/
│                            and prints a numeric summary.
├── requirements.txt         numpy, matplotlib, pytest.
├── .gitignore
└── README.md
```

How the pieces fit: `quantiles.py` is the only module that touches raw data.
`qqplot.py` calls it twice per percentile level to produce paired coordinates.
`reference_line.py` consumes those coordinates and produces a line plus a
number. `plotting.py` consumes all three and produces a figure. Each layer
depends only on the ones below it, so the point set can be computed and tested
without ever creating a figure.

| File | Responsibility |
| --- | --- |
| `qqplot/quantiles.py` | Type-7 quantile estimation from order statistics; percentile grids |
| `qqplot/qqplot.py` | `QQPoints` record; sample-vs-sample and sample-vs-theoretical construction; reference inverse CDFs |
| `qqplot/reference_line.py` | Quartile line, OLS line, identity line, deviation metric |
| `qqplot/plotting.py` | Matplotlib rendering and multi-panel layout |
| `qqplot/__init__.py` | Public API surface, lazy plotting import |
| `demo.py` | End-to-end demonstrations, figure output, stdout summary |
| `tests/*` | pytest suite covering each layer |

## Data flow

```mermaid
flowchart TD
    D1["Sample D1<br/>(y-axis)"] --> GRID
    D2["Sample D2<br/>(x-axis)"] --> GRID
    THEO["or: reference law<br/>inverse CDF (normal by default)"] --> GRID
    GRID["Percentile grid<br/>p = 0.1, 0.2, ... 0.9 (or finer)<br/>quantiles.percentile_grid"] --> QEST
    QEST["Type-7 quantile estimator<br/>sort -> h = (n-1)p -> interpolate<br/>quantiles.quantiles"] --> PAIRS
    PAIRS["Quantile pairs<br/>(Q_D2(p), Q_D1(p))<br/>qqplot.QQPoints"] --> SCATTER
    SCATTER["QQ scatter"] --> QLINE
    SCATTER --> OLINE
    QLINE["Quartile line<br/>through the 25th/75th pair<br/>robust to outliers"] --> DEV
    OLINE["OLS line<br/>least squares on all points<br/>sensitive to outliers"] --> DEV
    DEV["Deviation readout<br/>normalised RMS distance<br/>reference_line.deviation"] --> OUT
    SCATTER --> FIG
    QLINE --> FIG
    OLINE --> FIG
    FIG["Figure<br/>plotting.plot_qq"] --> OUT
    OUT["Verdict: do the<br/>percentiles line up?"]
```

## Quick start

```bash
python3 -m pip install -r requirements.txt

python3 demo.py                 # writes output/*.png and prints a summary
python3 -m pytest tests/ -q     # run the test suite
```

### Library usage

```python
import numpy as np
from qqplot import qq_points, quartile_line, ols_line, deviation, theoretical_qq_points

rng = np.random.default_rng(0)
sample = rng.lognormal(0.0, 0.6, 2000)
baseline = rng.normal(0.0, 1.0, 2000)

# Sample against sample.
pts = qq_points(sample, baseline, n_levels=49)
robust = quartile_line(sample, baseline)   # preferred reference line
fragile = ols_line(pts)                    # same idea, outlier sensitive
print(robust, deviation(pts, robust))

# Normality check: sample against the theoretical normal quantiles.
check = theoretical_qq_points(sample, dist="normal", n_levels=49, standardize=False)
print(deviation(check, quartile_line(check)))
```

### What the demo produces

| Figure | Shows |
| --- | --- |
| `output/01_sample_vs_sample.png` | Normal vs normal, shifted/scaled normal, lognormal (skew), Student-t (heavy tails) |
| `output/02_normality_check.png` | Theoretical normal QQ plots for near-normal, mildly skewed and heavily skewed data |
| `output/03_outlier_robustness.png` | One outlier drags the OLS line while the quartile line barely moves |
| `output/04_resolution.png` | The same comparison at 4, 9, 24 and 199 percentile levels |
| `output/05_construction.png` | The crossing quantile lines that define individual QQ points |

## Reading a QQ plot

| Pattern | Interpretation |
| --- | --- |
| Points on the line | The distributions match percentile for percentile |
| Straight line, slope ≠ 1 | Same shape, different spread |
| Straight line, intercept ≠ 0 | Same shape, shifted location |
| Upward bow | The y-sample is right-skewed relative to the x-sample |
| S-shape | The y-sample has heavier tails on both sides |
| Ends peeling away, middle straight | Tail behaviour differs; the bulk agrees |

A closing caution: with few percentile levels the plot is coarse and can look
tidier than the data really is. Refine the grid before drawing conclusions —
and prefer the quartile line, since the OLS line is fitted using the very tail
points whose behaviour you are trying to judge.
