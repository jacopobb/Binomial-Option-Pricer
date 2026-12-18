"""
Binomial (Cox-Ross-Rubinstein) option pricing project.

Contents
--------
1. Black-Scholes analytic price (benchmark)
2. CRR binomial pricer, European and American, calls and puts
3. Sanity checks: put-call parity, American vs European
4. Convergence study: error vs N, log-log plot, odd/even oscillation
5. Tree-based Greeks (delta, gamma, theta from the tree; vega, rho by bumping)
   compared with analytic Black-Scholes Greeks
6. Leisen-Reimer tree (smooth, fast convergence), comparison with CRR,
   and PNG/SVG drawing of small trees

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
def _peizer_pratt(z, n):
    """Peizer-Pratt inversion (method 2): maps z to a binomial probability."""
    return 0.5 + np.sign(z) * np.sqrt(
        0.25 - 0.25 * np.exp(-((z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))) ** 2) * (n + 1.0 / 6.0))
    )


def _tree_params(model, S, K, T, r, sigma, N, q):
    """Return (u, d, p) for the chosen tree: 'crr' or 'lr'."""
    dt = T / N
    growth = np.exp((r - q) * dt)
    if model == "crr":
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (growth - d) / (u - d)
    elif model == "lr":
        if N % 2 == 0:
            raise ValueError("Leisen-Reimer needs an odd number of steps N")
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        p = _peizer_pratt(d2, N)          # risk-neutral up probability
        p_bar = _peizer_pratt(d1, N)
        u = growth * p_bar / p
        d = (growth - p * u) / (1.0 - p)
    else:
        raise ValueError("model must be 'crr' or 'lr'")
    if not (0.0 < p < 1.0 and u > d > 0.0):
        raise ValueError(f"invalid tree (p={p:.4f}, u={u:.4f}, d={d:.4f}): check inputs or N")
    return u, d, p


def _backward(S, K, T, r, N, option, american, q, u, d, p):
    """
    Backward induction on a recombining tree with given (u, d, p).
    Returns the option values at the first three time steps (step 0, 1, 2;
    step 2 only if N >= 2) plus u, d, dt.
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if N < 1:
        raise ValueError("N must be >= 1")

    dt = T / N
    disc = np.exp(-r * dt)
    sign = 1.0 if option == "call" else -1.0

    # Terminal nodes: j = number of up moves
    j = np.arange(N + 1)
    ST = S * u**j * d ** (N - j)
    V = np.maximum(sign * (ST - K), 0.0)

    early = {}
    # Backward induction (vectorized over nodes at each time step)
    for i in range(N - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if american:
            j = np.arange(i + 1)
            Si = S * u**j * d ** (i - j)
            V = np.maximum(V, sign * (Si - K))   # early exercise check
        if i <= 2:
            early[i] = V.copy()
    return early, u, d, dt


def _crr_backward(S, K, T, r, sigma, N, option, american, q):
    """CRR tree values at steps 0, 1, 2 (used for price and Greeks)."""
    if N < 1:
        raise ValueError("N must be >= 1")
    u, d, p = _tree_params("crr", S, K, T, r, sigma, N, q)
    return _backward(S, K, T, r, N, option, american, q, u, d, p)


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
    early, _, _, _ = _crr_backward(S, K, T, r, sigma, N, option, american, q)
    return float(early[0][0])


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
# 5. Greeks
# ---------------------------------------------------------------------------
def bs_greeks(S, K, T, r, sigma, option="call", q=0.0):
    """Analytic Black-Scholes Greeks (theta per year, vega per 1.00 of sigma)."""
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    eq, er = np.exp(-q * T), np.exp(-r * T)
    pdf = norm.pdf(d1)
    gamma = eq * pdf / (S * sigma * sqT)
    vega = S * eq * pdf * sqT
    common = -S * eq * pdf * sigma / (2 * sqT)
    if option == "call":
        delta = eq * norm.cdf(d1)
        theta = common - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1)
        rho = K * T * er * norm.cdf(d2)
    else:
        delta = -eq * norm.cdf(-d1)
        theta = common + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1)
        rho = -K * T * er * norm.cdf(-d2)
    return dict(delta=delta, gamma=gamma, theta=theta, vega=vega, rho=rho)


def crr_greeks(S, K, T, r, sigma, N=500, option="call", american=False, q=0.0,
               h_sigma=1e-3, h_r=1e-4):
    """
    Greeks from the CRR tree.

    delta, gamma, theta are read directly from the first nodes of the tree
    (no extra pricing needed). vega and rho use central finite differences
    (bumping sigma and r) with the same N.

    Units: theta per year, vega per 1.00 change in sigma, rho per 1.00 change in r.
    Divide theta by 365 and vega, rho by 100 for the "per day / per 1%" convention.
    """
    if N < 2:
        raise ValueError("N must be >= 2 to read the Greeks from the tree")

    early, u, d, dt = _crr_backward(S, K, T, r, sigma, N, option, american, q)
    V0 = early[0][0]
    Vd, Vu = early[1]                    # step 1: [down, up]
    Vdd, Vud, Vuu = early[2]             # step 2: [dd, ud, uu]

    Su, Sd = S * u, S * d
    Suu, Sud, Sdd = S * u * u, S, S * d * d   # CRR: ud node returns to S

    delta = (Vu - Vd) / (Su - Sd)
    gamma = ((Vuu - Vud) / (Suu - Sud) - (Vud - Vdd) / (Sud - Sdd)) / (0.5 * (Suu - Sdd))
    theta = (Vud - V0) / (2 * dt)

    def price(**kw):
        args = dict(S=S, K=K, T=T, r=r, sigma=sigma, N=N, option=option,
                    american=american, q=q)
        args.update(kw)
        return crr_price(**args)

    vega = (price(sigma=sigma + h_sigma) - price(sigma=sigma - h_sigma)) / (2 * h_sigma)
    rho = (price(r=r + h_r) - price(r=r - h_r)) / (2 * h_r)
    return dict(delta=float(delta), gamma=float(gamma), theta=float(theta),
                vega=float(vega), rho=float(rho))


def greeks_table(S, K, T, r, sigma, N=1000, option="call"):
    """Print tree Greeks next to analytic Black-Scholes Greeks."""
    tree = crr_greeks(S, K, T, r, sigma, N, option)
    exact = bs_greeks(S, K, T, r, sigma, option)
    print(f"European {option} Greeks, N={N}")
    print(f"{'':7s}{'BS':>12s}{'CRR tree':>12s}{'error':>12s}")
    for g in ("delta", "gamma", "theta", "vega", "rho"):
        print(f"{g:7s}{exact[g]:12.6f}{tree[g]:12.6f}{tree[g] - exact[g]:+12.6f}")


# ---------------------------------------------------------------------------
# 6. Leisen-Reimer tree
# ---------------------------------------------------------------------------
def lr_price(S, K, T, r, sigma, N=501, option="call", american=False, q=0.0):
    """
    Price an option on a Leisen-Reimer tree.

    The tree is built so that the strike sits at the centre of the terminal
    nodes and the probabilities come from the Peizer-Pratt inversion of
    d1 and d2. This removes the odd/even oscillation of CRR and gives much
    faster, smoother convergence for European options. N must be odd.
    (For American options it still converges, but it was designed for
    European payoffs.)
    """
    u, d, p = _tree_params("lr", S, K, T, r, sigma, N, q)
    early, _, _, _ = _backward(S, K, T, r, N, option, american, q, u, d, p)
    return float(early[0][0])


def compare_convergence(S, K, T, r, sigma, option="call", n_max=1001, save=True):
    """CRR vs Leisen-Reimer: absolute error against Black-Scholes (odd N only)."""
    Ns = np.arange(5, n_max + 1, 2)
    bs = bs_price(S, K, T, r, sigma, option)
    err_crr = np.array([crr_price(S, K, T, r, sigma, int(n), option) - bs for n in Ns])
    err_lr = np.array([lr_price(S, K, T, r, sigma, int(n), option) - bs for n in Ns])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].loglog(Ns, np.abs(err_crr) + 1e-16, lw=0.8, label="CRR")
    axes[0].loglog(Ns, np.abs(err_lr) + 1e-16, lw=0.8, label="Leisen-Reimer")
    axes[0].loglog(Ns, 1.0 / Ns, "k--", lw=0.8, label="1/N reference")
    axes[0].loglog(Ns, 1.0 / Ns**2, "k:", lw=0.8, label="1/N² reference")
    axes[0].set_title("Absolute error vs N (log-log)")
    axes[0].set_xlabel("N (odd)")
    axes[0].set_ylabel("|tree - BS|")
    axes[0].legend()

    mask = Ns <= 101
    axes[1].plot(Ns[mask], err_crr[mask], "o-", ms=3, lw=0.8, label="CRR")
    axes[1].plot(Ns[mask], err_lr[mask], "o-", ms=3, lw=0.8, label="Leisen-Reimer")
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_title("Signed error, small N")
    axes[1].set_xlabel("N (odd)")
    axes[1].set_ylabel("tree - BS")
    axes[1].legend()

    plt.suptitle(f"CRR vs Leisen-Reimer, European {option} "
                 f"(S={S}, K={K}, T={T}, r={r}, sigma={sigma})")
    plt.tight_layout()
    if save:
        plt.savefig("convergence_lr.png", dpi=150)
        print("Saved convergence_lr.png")
    plt.show()

    slope = np.polyfit(np.log(Ns), np.log(np.abs(err_lr) + 1e-16), 1)[0]
    print(f"Leisen-Reimer fitted log-log slope: {slope:.2f}")


def tree_nodes(S, K, T, r, sigma, N, option="call", american=False, q=0.0, model="crr"):
    """Full node arrays (stock prices, option values) for small trees."""
    u, d, p = _tree_params(model, S, K, T, r, sigma, N, q)
    disc = np.exp(-r * T / N)
    sign = 1.0 if option == "call" else -1.0
    stock = [S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1)) for i in range(N + 1)]
    values = [None] * (N + 1)
    values[N] = np.maximum(sign * (stock[N] - K), 0.0)
    for i in range(N - 1, -1, -1):
        v = disc * (p * values[i + 1][1:] + (1 - p) * values[i + 1][:-1])
        if american:
            v = np.maximum(v, sign * (stock[i] - K))
        values[i] = v
    return stock, values, (u, d, p)


def plot_tree(S, K, T, r, sigma, N=5, option="call", american=False, q=0.0,
              model="lr", filename="tree_lr.png"):
    """
    Draw a small tree: each node shows the stock price (top) and option value
    (bottom). Use a .png filename for raster or .svg / .pdf for vector output.
    Only readable for small N (about 8 or less).
    """
    stock, values, (u, d, p) = tree_nodes(S, K, T, r, sigma, N, option, american, q, model)

    fig, ax = plt.subplots(figsize=(2.0 * N + 2, 1.1 * N + 3))
    for i in range(N + 1):
        for j in range(i + 1):
            x, y = i, 2 * j - i
            if i < N:
                ax.plot([x, x + 1], [y, y + 1], color="0.7", lw=0.8, zorder=1)
                ax.plot([x, x + 1], [y, y - 1], color="0.7", lw=0.8, zorder=1)
            ax.text(x, y, f"{stock[i][j]:.2f}\n{values[i][j]:.2f}", ha="center",
                    va="center", fontsize=8, zorder=2,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.4", lw=0.6))
    name = "Leisen-Reimer" if model == "lr" else "CRR"
    kind = "American" if american else "European"
    ax.set_title(f"{name} tree, {kind} {option}, N={N}   "
                 f"(u={u:.4f}, d={d:.4f}, p={p:.4f})\nnode: stock price / option value")
    ax.set_xlabel("time step")
    ax.set_yticks([])
    ax.set_xticks(range(N + 1))
    ax.set_xlim(-0.6, N + 0.6)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"Saved {filename}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

    run_checks(S, K, T, r, sigma, N=1000)
    print()
    convergence_study(S, K, T, r, sigma, option="call", n_max=1000)

    print()
    greeks_table(S, K, T, r, sigma, N=1000, option="call")
    print()
    greeks_table(S, K, T, r, sigma, N=1000, option="put")

    am = crr_greeks(S, K, T, r, sigma, N=1000, option="put", american=True)
    print("\nAmerican put Greeks (tree only):",
          {k: round(v, 4) for k, v in am.items()})

    print("\nLeisen-Reimer vs CRR (European call, error vs BS):")
    bs = bs_price(S, K, T, r, sigma, "call")
    for n in (31, 101, 501):
        e_crr = crr_price(S, K, T, r, sigma, n, "call") - bs
        e_lr = lr_price(S, K, T, r, sigma, n, "call") - bs
        print(f"N={n:4d} | CRR error = {e_crr:+.6f} | LR error = {e_lr:+.6f}")
    compare_convergence(S, K, T, r, sigma, option="call", n_max=1001)
    plot_tree(S, K, T, r, sigma, N=5, option="call", model="lr", filename="tree_lr.png")
    plot_tree(S, K, T, r, sigma, N=5, option="call", model="crr", filename="tree_crr.png")
