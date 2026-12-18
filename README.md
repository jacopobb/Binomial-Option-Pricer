# Binomial Option Pricer (CRR)

Python implementation of the Cox-Ross-Rubinstein binomial model for pricing
European and American options, benchmarked against Black-Scholes.

## Features

- Vectorized CRR tree (NumPy, no nested loops over nodes)
- European and American calls and puts, optional continuous dividend yield
- Black-Scholes analytic benchmark
- Put-call parity and early-exercise sanity checks
- Convergence study: price vs N, odd/even oscillation, log-log error plot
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

## Possible extensions

Leisen-Reimer tree, Richardson extrapolation, tree-based Greeks, discrete
dividends, implied volatility solver, trinomial tree.
