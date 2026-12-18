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
7. American options: independent benchmarks (Crank-Nicolson PDE with
   early-exercise projection, Longstaff-Schwartz Monte Carlo), early-exercise
   premium, exercise boundary, effect of dividends on the American call

Run:  python binomial_pricer.py
Needs: numpy, scipy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.linalg import solve_banded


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
# 7. American options: benchmarks and early exercise
# ---------------------------------------------------------------------------
def pde_price(S, K, T, r, sigma, option="put", american=True, q=0.0,
              M=800, n_t=800, s_max_mult=4.0, rannacher_steps=4):
    """
    Finite-difference (Crank-Nicolson) solution of the Black-Scholes PDE.

    American exercise is handled by projection: after each time step the
    solution is floored at the intrinsic value. The first steps are fully
    implicit (Rannacher smoothing) to damp oscillations from the payoff kink.
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    s_max = s_max_mult * max(S, K)
    grid = np.linspace(0.0, s_max, M + 1)
    dt = T / n_t
    sign = 1.0 if option == "call" else -1.0
    payoff = np.maximum(sign * (grid - K), 0.0)
    V = payoff.copy()

    i = np.arange(1, M)                      # interior nodes
    a = 0.5 * (sigma**2 * i**2 - (r - q) * i)
    b = -(sigma**2 * i**2 + r)
    c = 0.5 * (sigma**2 * i**2 + (r - q) * i)

    for n in range(n_t):
        tau = (n + 1) * dt                   # time to maturity after this step
        theta = 1.0 if n < rannacher_steps else 0.5

        # boundary values
        if option == "put":
            lo = K if american else K * np.exp(-r * tau)
            hi = 0.0
        else:
            lo = 0.0
            hi = (s_max - K) if american else s_max * np.exp(-q * tau) - K * np.exp(-r * tau)

        # right-hand side: (I + (1-theta) dt A) V
        rhs = V[1:-1] + (1 - theta) * dt * (a * V[:-2] + b * V[1:-1] + c * V[2:])
        rhs[0] += theta * dt * a[0] * lo
        rhs[-1] += theta * dt * c[-1] * hi

        # left-hand side: (I - theta dt A), tridiagonal in banded form
        ab = np.zeros((3, M - 1))
        ab[0, 1:] = -theta * dt * c[:-1]
        ab[1, :] = 1.0 - theta * dt * b
        ab[2, :-1] = -theta * dt * a[1:]
        V[1:-1] = solve_banded((1, 1), ab, rhs)
        V[0], V[-1] = lo, hi

        if american:
            V = np.maximum(V, payoff)        # early-exercise projection
    return float(np.interp(S, grid, V))


def lsm_price(S, K, T, r, sigma, option="put", q=0.0, n_steps=50,
              n_paths=100_000, degree=3, seed=42):
    """
    Longstaff-Schwartz least-squares Monte Carlo for an American option.

    Exercise is allowed at n_steps dates (so it prices a Bermudan option that
    approaches the American as n_steps grows). The regression of discounted
    future cash flows on a polynomial in S/K, using in-the-money paths only,
    estimates the continuation value. The estimate is biased slightly low
    because the exercise rule is an approximation of the optimal one.

    Returns (price, standard error).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    half = n_paths // 2
    Z = rng.standard_normal((half, n_steps))
    Z = np.vstack([Z, -Z])                   # antithetic variates
    log_inc = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    paths = S * np.exp(np.cumsum(log_inc, axis=1))
    paths = np.hstack([np.full((paths.shape[0], 1), S), paths])

    sign = 1.0 if option == "call" else -1.0
    disc = np.exp(-r * dt)
    cash = np.maximum(sign * (paths[:, -1] - K), 0.0)   # value at maturity

    for t in range(n_steps - 1, 0, -1):
        cash *= disc                                    # discount to time t
        St = paths[:, t]
        intrinsic = np.maximum(sign * (St - K), 0.0)
        itm = intrinsic > 0
        if itm.sum() < degree + 2:
            continue
        x = St[itm] / K
        coef = np.polyfit(x, cash[itm], degree)
        continuation = np.polyval(coef, x)
        exercise = intrinsic[itm] > continuation
        idx = np.where(itm)[0][exercise]
        cash[idx] = intrinsic[idx]
    cash *= disc                                        # back to time 0
    price = cash.mean()
    # standard error on antithetic pairs (pairs are not independent draws)
    pair_means = 0.5 * (cash[:half] + cash[half:])
    se = pair_means.std(ddof=1) / np.sqrt(half)
    return float(price), float(se)


def exercise_boundary(S, K, T, r, sigma, N=1000, q=0.0):
    """
    Early-exercise boundary of an American put from the CRR tree: for each
    time step, the highest stock price at which immediate exercise is optimal.
    Returns (times, boundary); NaN where no node is exercised.
    """
    u, d, p = _tree_params("crr", S, K, T, r, sigma, N, q)
    dt = T / N
    disc = np.exp(-r * dt)
    j = np.arange(N + 1)
    V = np.maximum(K - S * u**j * d ** (N - j), 0.0)
    boundary = np.full(N + 1, np.nan)
    boundary[N] = K
    for i in range(N - 1, -1, -1):
        cont = disc * (p * V[1:] + (1 - p) * V[:-1])
        j = np.arange(i + 1)
        Si = S * u**j * d ** (i - j)
        intrinsic = np.maximum(K - Si, 0.0)
        ex = (intrinsic > cont) & (intrinsic > 0)
        if ex.any():
            boundary[i] = Si[ex].max()
        V = np.maximum(cont, intrinsic)
    return np.linspace(0, T, N + 1), boundary


def american_benchmark(S, K, T, r, sigma, q=0.0):
    """Price an American put with four independent methods and compare."""
    ref = crr_price(S, K, T, r, sigma, N=5000, option="put", american=True, q=q)
    rows = [
        ("CRR tree, N=5000 (reference)", ref, None),
        ("CRR tree, N=500", crr_price(S, K, T, r, sigma, 500, "put", True, q), None),
        ("Leisen-Reimer, N=501", lr_price(S, K, T, r, sigma, 501, "put", True, q), None),
        ("Crank-Nicolson PDE", pde_price(S, K, T, r, sigma, "put", True, q), None),
    ]
    lsm, se = lsm_price(S, K, T, r, sigma, "put", q)
    rows.append(("Longstaff-Schwartz MC (50 dates)", lsm, se))

    eu = bs_price(S, K, T, r, sigma, "put", q)
    print(f"American put benchmark (S={S}, K={K}, T={T}, r={r}, sigma={sigma}, q={q})")
    print(f"{'method':34s}{'price':>11s}{'vs ref':>11s}{'std err':>10s}")
    for name, v, s in rows:
        se_txt = f"{s:10.4f}" if s is not None else f"{'':10s}"
        print(f"{name:34s}{v:11.5f}{v - ref:+11.5f}{se_txt}")
    print(f"{'European put (Black-Scholes)':34s}{eu:11.5f}")
    print(f"Early-exercise premium: {ref - eu:.5f}")


def dividend_call_check(S, K, T, r, sigma, q_values=(0.0, 0.02, 0.05, 0.08)):
    """American vs European call as the dividend yield grows."""
    print("\nAmerican vs European call with a dividend yield q (CRR, N=2000):")
    print(f"{'q':>6s}{'European':>12s}{'American':>12s}{'premium':>12s}")
    for q in q_values:
        # same tree for both, so discretization error cancels in the premium
        eu = crr_price(S, K, T, r, sigma, 2000, "call", False, q)
        am = crr_price(S, K, T, r, sigma, 2000, "call", True, q)
        print(f"{q:6.2%}{eu:12.5f}{am:12.5f}{am - eu:12.5f}")


def plot_american(S, K, T, r, sigma, q=0.0, save=True):
    """Premium across spot prices and the exercise boundary over time."""
    spots = np.linspace(0.6 * K, 1.4 * K, 81)
    am = np.array([crr_price(s, K, T, r, sigma, 500, "put", True, q) for s in spots])
    eu = np.array([bs_price(s, K, T, r, sigma, "put", q) for s in spots])
    intrinsic = np.maximum(K - spots, 0.0)
    times, bnd = exercise_boundary(S, K, T, r, sigma, N=1000, q=q)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    axes[0].plot(spots, am, label="American put (tree)")
    axes[0].plot(spots, eu, label="European put (BS)")
    axes[0].plot(spots, intrinsic, "k--", lw=0.8, label="intrinsic value")
    axes[0].set_title("American vs European put")
    axes[0].set_xlabel("spot S")
    axes[0].set_ylabel("price")
    axes[0].legend()

    axes[1].plot(spots, am - eu)
    axes[1].set_title("Early-exercise premium")
    axes[1].set_xlabel("spot S")
    axes[1].set_ylabel("American - European")

    # odd and even steps sit on different node grids, so plot even steps only
    even = slice(0, None, 2)
    axes[2].plot(times[even], bnd[even], lw=1.2)
    axes[2].axhline(K, color="k", ls="--", lw=0.8, label="strike")
    axes[2].set_title("Exercise boundary S*(t) (CRR, N=1000)")
    axes[2].set_xlabel("time t (years)")
    axes[2].set_ylabel("exercise if S below")
    axes[2].legend()

    plt.suptitle(f"American put (K={K}, T={T}, r={r}, sigma={sigma}, q={q})")
    plt.tight_layout()
    if save:
        plt.savefig("american.png", dpi=150)
        print("Saved american.png")
    plt.show()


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

    print()
    american_benchmark(S, K, T, r, sigma)
    dividend_call_check(S, K, T, r, sigma)
    plot_american(S, K, T, r, sigma)
