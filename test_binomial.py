import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from binomial_pricer import (bs_greeks, bs_price, crr_greeks, crr_price,
                             exercise_boundary, lr_price, lsm_price, pde_price,
                             plot_tree)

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


@pytest.mark.parametrize("option", ["call", "put"])
def test_tree_greeks_match_black_scholes(option):
    tree = crr_greeks(**PARAMS, N=1000, option=option)
    exact = bs_greeks(**PARAMS, option=option)
    assert tree["delta"] == pytest.approx(exact["delta"], abs=1e-3)
    assert tree["gamma"] == pytest.approx(exact["gamma"], abs=1e-3)
    assert tree["theta"] == pytest.approx(exact["theta"], abs=2e-2)
    assert tree["vega"] == pytest.approx(exact["vega"], abs=5e-2)
    assert tree["rho"] == pytest.approx(exact["rho"], abs=5e-2)


def test_put_call_delta_relation():
    c = crr_greeks(**PARAMS, N=500, option="call")["delta"]
    p = crr_greeks(**PARAMS, N=500, option="put")["delta"]
    assert c - p == pytest.approx(1.0, abs=1e-6)   # q = 0


def test_greeks_need_two_steps():
    with pytest.raises(ValueError):
        crr_greeks(**PARAMS, N=1)


@pytest.mark.parametrize("option", ["call", "put"])
def test_lr_matches_black_scholes(option):
    bs = bs_price(**PARAMS, option=option)
    assert lr_price(**PARAMS, N=101, option=option) == pytest.approx(bs, abs=1e-3)


def test_lr_beats_crr_at_same_N():
    bs = bs_price(**PARAMS, option="call")
    err_lr = abs(lr_price(**PARAMS, N=101, option="call") - bs)
    err_crr = abs(crr_price(**PARAMS, N=101, option="call") - bs)
    assert err_lr < err_crr / 10


def test_lr_requires_odd_N():
    with pytest.raises(ValueError):
        lr_price(**PARAMS, N=100)


def test_lr_put_call_parity():
    C = lr_price(**PARAMS, N=201, option="call")
    P = lr_price(**PARAMS, N=201, option="put")
    S, K, T, r = (PARAMS[k] for k in ("S", "K", "T", "r"))
    assert (C - P) == pytest.approx(S - K * np.exp(-r * T), abs=1e-8)


def test_lr_american_put_close_to_crr_american():
    am_lr = lr_price(**PARAMS, N=501, option="put", american=True)
    am_crr = crr_price(**PARAMS, N=2000, option="put", american=True)
    assert am_lr == pytest.approx(am_crr, abs=5e-3)


def test_plot_tree_writes_png_and_svg(tmp_path):
    for ext in ("png", "svg"):
        f = tmp_path / f"tree.{ext}"
        plot_tree(**PARAMS, N=5, option="call", model="lr", filename=str(f))
        assert f.exists() and f.stat().st_size > 0


# --- American options: independent benchmarks -----------------------------
AM_REF = crr_price(**PARAMS, N=5000, option="put", american=True)


@pytest.mark.parametrize("option", ["call", "put"])
def test_pde_european_matches_black_scholes(option):
    pde = pde_price(**PARAMS, option=option, american=False, M=400, n_t=400)
    assert pde == pytest.approx(bs_price(**PARAMS, option=option), abs=5e-3)


def test_pde_american_put_matches_tree():
    pde = pde_price(**PARAMS, option="put", american=True, M=400, n_t=400)
    assert pde == pytest.approx(AM_REF, abs=1e-2)


def test_lsm_american_put_within_mc_error():
    price, se = lsm_price(**PARAMS, option="put", n_paths=50_000, n_steps=50)
    # LSM is biased low (Bermudan dates + suboptimal rule): allow 4 std errors
    assert abs(price - AM_REF) < 4 * se + 0.02
    assert price > bs_price(**PARAMS, option="put")    # above the European


def test_american_call_with_dividends_has_premium():
    q = 0.08
    eu = crr_price(**PARAMS, N=1000, option="call", american=False, q=q)
    am = crr_price(**PARAMS, N=1000, option="call", american=True, q=q)
    assert am > eu + 0.1


def test_exercise_boundary_below_strike_and_rising():
    times, bnd = exercise_boundary(**PARAMS, N=1000)
    even = bnd[::2]
    even = even[~np.isnan(even)]
    assert np.all(even <= PARAMS["K"] + 1e-9)
    assert even[-1] >= even[0]                        # rises towards maturity
