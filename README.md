# Binomial Option Pricer (CRR)

Python implementation of the Cox-Ross-Rubinstein binomial model for pricing
European and American options, benchmarked against Black-Scholes.

## Features

- Vectorized CRR tree (NumPy, no nested loops over nodes)
- European and American calls and puts, optional continuous dividend yield
- Black-Scholes analytic benchmark
- Put-call parity and early-exercise sanity checks
- Convergence study: price vs N, odd/even oscillation, log-log error plot
- Leisen-Reimer tree (smooth O(1/N²) convergence), compared with CRR
- Drawing of small trees to PNG or SVG
- American options benchmarked against two independent methods: a Crank-Nicolson PDE solver with early-exercise projection and Longstaff-Schwartz Monte Carlo
- Early-exercise premium, exercise boundary, and the effect of dividends on American calls
- Tree-based Greeks: delta, gamma, theta read from the first nodes of the tree; vega and rho by bumping, all checked against analytic Black-Scholes Greeks
- Unit tests with `pytest`

## Model

At each step the stock moves up by `u = exp(sigma * sqrt(dt))` or down by
`d = 1/u`, with risk-neutral up probability
`p = (exp((r - q) * dt) - d) / (u - d)`. The price is the discounted
risk-neutral expectation, computed by backward induction. For American options
each node takes `max(continuation value, intrinsic value)`.

## Results

Parameters: S = 100, K = 100, T = 1, r = 5%, sigma = 20%, N = 1000.

| | Black-Scholes | CRR tree |
|---|---|---|
| European call | 10.4506 | 10.4486 |
| European put | 5.5735 | 5.5715 |
| American put | n/a | 6.0896 |

- Put-call parity holds to about 1e-12.
- The American call on a non-dividend stock equals the European call.
- The American put carries an early-exercise premium of about 0.52.
- The fitted log-log slope of the error is -1.00, i.e. O(1/N) convergence.

![Convergence](convergence.png)

### CRR vs Leisen-Reimer (European call, error vs Black-Scholes)

| N | CRR | Leisen-Reimer |
|---|---|---|
| 31 | +0.0567 | -0.0004 |
| 101 | +0.0174 | -0.00003 |
| 501 | +0.0035 | -0.000001 |

The Leisen-Reimer tree centres the strike among the terminal nodes and sets
the probabilities with the Peizer-Pratt inversion of d1 and d2. Its error
decays like 1/N² (fitted log-log slope -1.98) instead of 1/N. It needs an odd N.

![CRR vs LR](convergence_lr.png)

![Leisen-Reimer tree, N=5](tree_lr.png)

### American put: four independent methods

| Method | Price | vs reference |
|---|---|---|
| CRR tree, N = 5000 (reference) | 6.0902 | |
| CRR tree, N = 500 | 6.0888 | -0.0014 |
| Leisen-Reimer, N = 501 | 6.0898 | -0.0004 |
| Crank-Nicolson PDE (800 x 800 grid) | 6.0888 | -0.0014 |
| Longstaff-Schwartz MC (50 dates, 100k paths) | 6.0631 ± 0.0134 | -0.0272 |
| European put (Black-Scholes) | 5.5735 | |

Early-exercise premium: about 0.517. Longstaff-Schwartz is biased low by
construction: it only allows exercise on 50 dates (a Bermudan option) and its
regression-based exercise rule is slightly suboptimal.

### Dividends and the American call

| q | European | American | premium |
|---|---|---|---|
| 0% | 10.4496 | 10.4496 | 0.0000 |
| 2% | 9.2260 | 9.2260 | 0.0000 |
| 5% | 7.5761 | 7.6618 | 0.0857 |
| 8% | 6.1421 | 6.5416 | 0.3996 |

Without dividends, early exercise of a call is never optimal. Once the
dividend yield is large enough relative to r, it can be optimal to exercise
early and collect the dividends.

![American put](american.png)

### Greeks (European call, N = 1000)

| | Black-Scholes | CRR tree |
|---|---|---|
| Delta | 0.636831 | 0.636799 |
| Gamma | 0.018762 | 0.018778 |
| Theta (per year) | -6.4140 | -6.4171 |
| Vega (per 1.00 of sigma) | 37.5240 | 37.5146 |
| Rho (per 1.00 of r) | 53.2325 | 53.2313 |

Delta and gamma come from the nodes at steps 1 and 2, theta from the middle
node at step 2 (which equals S in a CRR tree), vega and rho from central
finite differences.

## Usage

```bash
pip install -r requirements.txt
python binomial_pricer.py     # runs the checks and saves convergence.png
pytest                        # runs the tests
```

```python
from binomial_pricer import crr_price, bs_price

crr_price(S=100, K=100, T=1, r=0.05, sigma=0.2, N=500, option="put", american=True)
```

## Notes

The tree error oscillates with the parity of N and with the position of the
strike relative to the terminal nodes, so small N (for example 30) is only a
rough approximation. Black-Scholes is exact for European options; the tree
matters for American options and features with no closed form.
The Greeks function is for the CRR tree (it relies on the ud node equal to S).

## Possible extensions

Richardson extrapolation, discrete dividends, implied volatility solver, trinomial tree.
