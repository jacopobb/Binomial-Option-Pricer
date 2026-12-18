"""
Binomial (Cox-Ross-Rubinstein) option pricing project.

Contents
--------
1. Black-Scholes analytic price (benchmark)
2. CRR binomial pricer, European and American, calls and puts
3. Sanity checks: put-call parity, American vs European
4. Convergence study: error vs N, log-log plot, odd/even oscillation

Run:  python binomial_pricer.py
Needs: numpy, scipy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


# ---------------------------------------------------------------------------
# 1. Black-Scholes benchmark
# ---------------------------------------------------------------------------
def bs_price(S, K, T, r, sigma, option="call", q=0.0):
    """Black-Scholes price of a European option (continuous dividend yield q)."""
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    if option == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'")


# ---------------------------------------------------------------------------
# 2. CRR binomial pricer
# ---------------------------------------------------------------------------
def crr_price(S, K, T, r, sigma, N=500, option="call", american=False, q=0.0):
    """
    Price an option on a Cox-Ross-Rubinstein recombining tree.

    Parameters
    ----------
    S, K   : spot and strike
    T      : maturity in years
    r      : continuously compounded risk-free rate
    sigma  : volatility
    N      : number of time steps
    option : 'call' or 'put'
    american : if True, allow early exercise at every node
    q      : continuous dividend yield
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if N < 1:
        raise ValueError("N must be >= 1")

    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)   # risk-neutral up probability
    if not 0.0 < p < 1.0:
        raise ValueError(f"p = {p:.4f} outside (0,1): increase N or check inputs")
    disc = np.exp(-r * dt)

    sign = 1.0 if option == "call" else -1.0

    # Terminal nodes: j = number of up moves
    j = np.arange(N + 1)
    ST = S * u**j * d ** (N - j)
    V = np.maximum(sign * (ST - K), 0.0)

    # Backward induction (vectorized over nodes at each time step)
    for i in range(N - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if american:
            j = np.arange(i + 1)
            Si = S * u**j * d ** (i - j)
            V = np.maximum(V, sign * (Si - K))   # early exercise check
    return float(V[0])


# ---------------------------------------------------------------------------
# 3. Sanity checks
# ---------------------------------------------------------------------------
def run_checks(S, K, T, r, sigma, N=1000):
    print("=" * 60)
    print(f"Parameters: S={S}, K={K}, T={T}, r={r}, sigma={sigma}, N={N}")
    print("=" * 60)

    # Binomial vs Black-Scholes
    for opt in ("call", "put"):
        bs = bs_price(S, K, T, r, sigma, opt)
        tree = crr_price(S, K, T, r, sigma, N, opt)
        print(f"European {opt:4s} | BS = {bs:.6f} | CRR = {tree:.6f} | "
              f"error = {tree - bs:+.6f}")

    # Put-call parity: C - P = S - K e^{-rT}
    C = crr_price(S, K, T, r, sigma, N, "call")
    P = crr_price(S, K, T, r, sigma, N, "put")
    parity_gap = (C - P) - (S - K * np.exp(-r * T))
    print(f"\nPut-call parity gap (tree): {parity_gap:+.2e}")

    # American vs European
    print()
    for opt in ("call", "put"):
        eu = crr_price(S, K, T, r, sigma, N, opt, american=False)
        am = crr_price(S, K, T, r, sigma, N, opt, american=True)
        print(f"{opt:4s} | European = {eu:.6f} | American = {am:.6f} | "
              f"early-exercise premium = {am - eu:.6f}")
    print("\n(American call on a non-dividend stock should equal the European call.)")


# ---------------------------------------------------------------------------
# 4. Convergence study
# ---------------------------------------------------------------------------
def convergence_study(S, K, T, r, sigma, option="call", n_max=1000, save=True):
    Ns = np.arange(5, n_max + 1)
    bs = bs_price(S, K, T, r, sigma, option)
    errors = np.array([crr_price(S, K, T, r, sigma, int(n), option) - bs for n in Ns])

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    # (a) price vs N, with BS line
    prices = errors + bs
    axes[0].plot(Ns, prices, lw=0.8, label="CRR tree")
    axes[0].axhline(bs, color="red", ls="--", label="Black-Scholes")
    axes[0].set_title("Binomial price vs N")
    axes[0].set_xlabel("N (steps)")
    axes[0].set_ylabel("Price")
    axes[0].legend()

    # (b) signed error, zoomed on small N to show odd/even oscillation
    mask = Ns <= 80
    axes[1].plot(Ns[mask], errors[mask], "o-", ms=3, lw=0.8)
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_title("Signed error (zoom): odd/even oscillation")
    axes[1].set_xlabel("N (steps)")
    axes[1].set_ylabel("CRR - BS")

    # (c) log-log absolute error; envelope should decay like 1/N
    axes[2].loglog(Ns, np.abs(errors), lw=0.6, label="|error|")
    axes[2].loglog(Ns, 1.0 / Ns, "r--", label="1/N reference")
    axes[2].set_title("Absolute error (log-log)")
    axes[2].set_xlabel("N (steps)")
    axes[2].set_ylabel("|CRR - BS|")
    axes[2].legend()

    plt.suptitle(f"CRR convergence, European {option} "
                 f"(S={S}, K={K}, T={T}, r={r}, sigma={sigma})")
    plt.tight_layout()
    if save:
        plt.savefig("convergence.png", dpi=150)
        print("Saved convergence.png")
    plt.show()

    # Estimate the empirical convergence order from the log-log envelope
    slope = np.polyfit(np.log(Ns), np.log(np.abs(errors) + 1e-16), 1)[0]
    print(f"Fitted log-log slope of |error| vs N: {slope:.2f} (≈ -1 means O(1/N))")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

    run_checks(S, K, T, r, sigma, N=1000)
    print()
    convergence_study(S, K, T, r, sigma, option="call", n_max=1000)
