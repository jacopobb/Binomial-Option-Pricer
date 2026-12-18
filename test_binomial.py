import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from binomial_pricer import bs_price, crr_price

PARAMS = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20)


@pytest.mark.parametrize("option", ["call", "put"])
def test_converges_to_black_scholes(option):
    bs = bs_price(**PARAMS, option=option)
    tree = crr_price(**PARAMS, N=2000, option=option)
    assert abs(tree - bs) < 5e-3


def test_error_decreases_with_N():
    bs = bs_price(**PARAMS, option="call")
    err_small = abs(crr_price(**PARAMS, N=100, option="call") - bs)
    err_large = abs(crr_price(**PARAMS, N=2000, option="call") - bs)
    assert err_large < err_small


def test_put_call_parity():
    C = crr_price(**PARAMS, N=500, option="call")
    P = crr_price(**PARAMS, N=500, option="put")
    S, K, T, r = (PARAMS[k] for k in ("S", "K", "T", "r"))
    assert (C - P) == pytest.approx(S - K * np.exp(-r * T), abs=1e-8)


def test_american_call_equals_european_without_dividends():
    eu = crr_price(**PARAMS, N=500, option="call", american=False)
    am = crr_price(**PARAMS, N=500, option="call", american=True)
    assert am == pytest.approx(eu, abs=1e-10)


def test_american_put_has_early_exercise_premium():
    eu = crr_price(**PARAMS, N=500, option="put", american=False)
    am = crr_price(**PARAMS, N=500, option="put", american=True)
    assert am > eu + 0.1


def test_american_at_least_intrinsic():
    p = dict(PARAMS, S=60.0)  # deep ITM put
    am = crr_price(**p, N=300, option="put", american=True)
    assert am >= p["K"] - p["S"] - 1e-12


def test_invalid_inputs():
    with pytest.raises(ValueError):
        crr_price(**PARAMS, N=0)
    with pytest.raises(ValueError):
        crr_price(**PARAMS, option="straddle")
