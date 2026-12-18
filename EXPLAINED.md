# Binomial Option Pricer — Full Explanation

A walkthrough of `binomial_pricer.py`, in the order the file runs, with the
reasoning behind each piece. Formulas use the same variable names as the code.

---

## 0. How the file is organized

| Section | Functions | What it does |
|---|---|---|
| 1 | `bs_price` | Analytic benchmark |
| 2 | `_tree_params`, `_backward`, `crr_price` | The tree engine |
| 3 | `run_checks` | Put-call parity, American vs European |
| 4 | `convergence_study` | Error against N |
| 5 | `bs_greeks`, `crr_greeks` | Greeks |
| 6 | `lr_price`, `compare_convergence`, `plot_tree` | Leisen-Reimer |
| 7 | `pde_price`, `lsm_price`, `exercise_boundary`, ... | Independent American benchmarks |

The core design decision: a recombining tree is fully described by three
numbers, **u**, **d** and **p**. `_tree_params` computes them (for CRR or LR),
and `_backward` prices with any (u, d, p). Both trees share the same engine and
differ only in their parameters.

---

## 1. Black-Scholes (`bs_price`)

```
d1 = [ln(S/K) + (r − q + σ²/2)T] / (σ√T)
d2 = d1 − σ√T
Call = S e^(−qT) N(d1) − K e^(−rT) N(d2)
Put  = K e^(−rT) N(−d2) − S e^(−qT) N(−d1)
```

- **N(d2)** is the risk-neutral probability that the option finishes in the money.
- **S e^(−qT) N(d1)** is the present value of receiving the stock if it finishes
  in the money. N(d1) is that probability under the "stock measure", where the
  stock itself is the numéraire.
- **q** is a continuous dividend yield. It lowers the forward price of the
  stock, which is why S always appears as S·e^(−qT).

In this project BS is the exact answer the European tree prices should
converge to.

---

## 2. The CRR tree

### 2.1 Parameters (`_tree_params`, model "crr")

```
dt = T/N
u = e^(σ√dt),   d = 1/u
p = (e^((r−q)dt) − d) / (u − d)
```

**Where p comes from.** Under the risk-neutral measure the stock (with
dividends reinvested) must grow at the risk-free rate on average:

```
p·u + (1−p)·d = e^((r−q)dt)
```

Solving for p gives the formula. It is not a real-world probability: it is the
unique probability that rules out arbitrage, because any option can be
replicated with stock and cash over one step.

**Why the code checks `0 < p < 1`.** A valid probability needs
d < e^((r−q)dt) < u. Otherwise one of stock or cash dominates the other on every
path, which is an arbitrage. With CRR it fails only when dt is large (σ√dt
smaller than |(r−q)dt|); the fix is to increase N.

**Why u = e^(σ√dt).** Each step's log-return is ±σ√dt, so its variance is about
σ²dt. Over N steps the variances add up to σ²T, matching Black-Scholes. By the
central limit theorem the sum of N steps tends to a normal distribution, so the
terminal stock price tends to a lognormal.

### 2.2 Terminal nodes

```python
j = np.arange(N + 1)
ST = S * u**j * d**(N - j)
```

After N steps, the node with j up moves (N−j down moves) has price
S·u^j·d^(N−j). Because the tree recombines, the order of the moves does not
matter, so there are only N+1 terminal nodes instead of 2^N. Index j=0 is the
lowest price, j=N the highest.

### 2.3 Payoff with the sign trick

```python
sign = 1.0 if call else -1.0
V = np.maximum(sign * (ST - K), 0.0)
```

A call pays max(S−K, 0); a put pays max(K−S, 0) = max(−(S−K), 0). Multiplying
by ±1 handles both with one line.

### 2.4 Backward induction (the core of the model)

```python
V = disc * (p * V[1:] + (1 - p) * V[:-1])
```

At step i, node j has two children at step i+1: node j (down move) and node j+1
(up move). Its value is the discounted risk-neutral expectation:

```
V(i, j) = e^(−r·dt) · [ p·V(i+1, j+1) + (1−p)·V(i+1, j) ]
```

**The vectorization.** If `V` holds the values at step i+1 (length i+2), then
`V[1:]` lists the up child of every node at step i and `V[:-1]` lists the down
child. One NumPy line computes all i+1 nodes; the array shrinks by one each
step. After N steps one value is left: the price at time 0.

### 2.5 Early exercise

```python
if american:
    Si = S * u**j * d**(i - j)
    V = np.maximum(V, sign * (Si - K))
```

At each node the holder of an American option picks the better of:
- **continuing**, worth the discounted expectation just computed, or
- **exercising now**, worth the intrinsic value.

This is the dynamic programming principle: solve from the end, with every
decision assuming optimal behaviour afterwards. It is why trees handle American
options naturally while BS has no closed form.

### 2.6 The `early` dictionary

```python
if i <= 2:
    early[i] = V.copy()
```

The engine saves the option values at steps 0, 1 and 2. `crr_price` uses only
step 0 (the price). `crr_greeks` uses steps 1 and 2 to get delta, gamma and
theta without repricing.

---

## 3. Sanity checks (`run_checks`)

### Put-call parity

```
C − P = S·e^(−qT) − K·e^(−rT)
```

Long call + short put pays S_T − K in every state: a forward contract, whose
value is fixed by no-arbitrage.

**Why the tree gets it to 1e-12, not 1e-3.** Parity holds exactly *inside* the
tree, not just in the limit. Pricing is linear, and p is built so the discounted
stock is a martingale on the tree, so the tree prices S_T − K exactly. The
remaining gap is floating-point rounding. The tree's discretization error is
identical for the call and the put and cancels in C − P. Parity therefore tests
the code's correctness, not its convergence.

### American call = European call (no dividends)

For a call with no dividends:

```
C ≥ S − K·e^(−rT) > S − K
```

The option is always worth more alive than exercised. Exercising early throws
away time value and pays K sooner, which costs interest. So early exercise is
never optimal, and the tree confirms it exactly.

### American put > European put

For a deep in-the-money put, exercising gives you K today, which earns
interest, while the most you can gain by waiting is capped (the stock cannot go
below 0). At some point the interest beats the remaining optionality and early
exercise becomes optimal. Here the early-exercise premium is about 0.52.

---

## 4. Convergence study (`convergence_study`)

**The O(1/N) error.** The tree approximates a continuous distribution with a
discrete one; the leading error term is proportional to dt = T/N. On a log-log
plot, error = C/N is a line with slope −1. The fitted slope is −1.00.

**The odd/even oscillation.** The payoff has a kink at K. As N changes, the
strike falls at a different position between two terminal nodes: sometimes
near a node, sometimes halfway between two. That changes how well the kink is
approximated, so the error zigzags instead of falling smoothly. With S = K, odd
and even N alternate between the two cases.

**What it means for N ≥ 30.** At N=31 the CRR error is about 0.057 on a price
of 10.45, roughly 0.5%. Fine for an exam, not for trading.

---

## 5. Greeks

### Analytic BS Greeks (`bs_greeks`)

Standard formulas, used as the reference. Call delta = e^(−qT)N(d1); gamma and
vega involve the normal density φ(d1); theta has three terms (decay of
optionality, interest on the strike, dividends).

### Tree Greeks (`crr_greeks`)

**Delta**, from the two nodes at step 1:

```
Δ = (V_u − V_d) / (S·u − S·d)
```

The same Δ as in the one-step replication argument: the number of shares that
hedges the option over the next step.

**Gamma**, from the three nodes at step 2:

```
Δ_up   = (V_uu − V_ud) / (S_uu − S_ud)
Δ_down = (V_ud − V_dd) / (S_ud − S_dd)
Γ = (Δ_up − Δ_down) / [½ (S_uu − S_dd)]
```

The change in delta divided by the change in stock price between the centres
of the two halves.

**Theta:**

```
Θ = (V_ud − V_0) / (2·dt)
```

In CRR u·d = 1, so S_ud = S: the middle node at step 2 has the same stock price
as the root, and only 2·dt of time has passed. The difference in value is
purely the effect of time. Step 1 cannot be used because neither node there has
price S.

This is also why `crr_greeks` is CRR-only: in Leisen-Reimer u·d ≠ 1 and the
argument breaks.

**Vega and rho**, by central differences:

```
vega ≈ [V(σ + h) − V(σ − h)] / (2h)
```

No node in the tree has a different σ or r, so you bump and reprice. Central
differences have error O(h²); one-sided ones O(h).

The bump size is a trade-off. Too large, and the curvature of the price creates
error. Too small, and the tree's own discretization noise is divided by a tiny h
and blows up. The code uses h_σ = 0.001 and h_r = 0.0001.

**Units.** Theta is per year; vega and rho are per 1.00 (100%) change. Divide
theta by 365 for "per day", vega and rho by 100 for "per 1%".

---

## 6. Leisen-Reimer

### The idea

CRR fixes u and d and lets the strike fall wherever it falls, which causes the
oscillation. Leisen-Reimer reverses this: it chooses the tree so that the
binomial probability of finishing in the money matches the BS probability N(d2)
almost exactly, at any N.

### The Peizer-Pratt inversion (`_peizer_pratt`)

```
h(z) = ½ + sign(z) · √( ¼ − ¼·exp( −(z / (n + ⅓ + 0.1/(n+1)))² · (n + ⅙) ) )
```

An accurate approximation for: find p such that a binomial(n, p) distribution
has probability N(z) of exceeding its midpoint. In other words, it inverts the
normal approximation to the binomial.

### The parameters

```
p     = h(d2)     # risk-neutral up probability
p_bar = h(d1)     # up probability under the stock measure
u = e^((r−q)dt) · p_bar / p
d = (e^((r−q)dt) − p·u) / (1 − p)
```

- **p = h(d2)** reproduces N(d2), the risk-neutral probability of finishing in
  the money.
- **p_bar = h(d1)** reproduces N(d1), the same probability under the stock
  measure.
- **u** comes from the change of measure: the stock measure weights paths by
  S_T/S, which for one up move gives p_bar = p·u / e^((r−q)dt). Solve for u.
- **d** comes from the martingale condition p·u + (1−p)·d = e^((r−q)dt), as in
  CRR.

### Why N must be odd

The construction centres the strike in the tree, with K exactly between the two
middle terminal nodes. With N odd there are N+1 (even) terminal nodes, so the
centre lies between two nodes, as required. With N even the centre is a node,
and the construction no longer matches.

### The result

No oscillation, and the error decays like 1/N² (fitted slope −1.98). At N=101
the LR error is about 0.00003, against 0.017 for CRR.

LR still prices American options correctly (within 0.0004 of the reference),
but it was designed around the European payoff, so its advantage is smaller
there.

### `plot_tree`

The node at step i with j up moves is drawn at x = i, y = 2j − i (up moves minus
down moves), so recombining nodes line up and the lines form a lattice. Save
with a `.png` filename for raster, `.svg` or `.pdf` for vector. Readable only up
to about N = 8.

---

## 7. American options: independent benchmarks

There is no closed formula to check an American tree against, so the option is
priced with methods that share no code with the tree, and the results are
compared.

### 7.1 The PDE solver (`pde_price`)

**The equation.** In time to maturity τ = T − t, the BS PDE is:

```
∂V/∂τ = ½σ²S² ∂²V/∂S² + (r − q)S ∂V/∂S − rV
```

**Discretization.** The stock axis is a grid S_i = i·ΔS, i = 0…M, up to
S_max = 4·max(S, K). Central differences at node i give:

```
∂V/∂τ ≈ a_i·V_(i−1) + b_i·V_i + c_i·V_(i+1)
a_i = ½(σ²i² − (r−q)i)
b_i = −(σ²i² + r)
c_i = ½(σ²i² + (r−q)i)
```

ΔS cancels because S_i = i·ΔS, so the coefficients depend only on i.

**Time stepping (θ-scheme):**

```
(I − θ·dt·A)·V_new = (I + (1−θ)·dt·A)·V_old
```

- θ = 1: fully implicit. Very stable, first-order accurate in time.
- θ = ½: Crank-Nicolson, second-order accurate.
- **Rannacher smoothing:** the payoff kink at K makes Crank-Nicolson produce
  spurious oscillations. The first 4 steps use θ = 1 to smooth the kink; the
  rest use Crank-Nicolson.

**The linear system.** (I − θ·dt·A) is tridiagonal (each node links only to its
neighbours). `solve_banded` solves it in O(M) operations instead of O(M³). The
`ab` array holds the three diagonals in scipy's format: superdiagonal,
diagonal, subdiagonal.

**Boundary conditions:**
- Put at S = 0: the stock stays at 0, so the put is worth K (American, exercise
  now) or K·e^(−rτ) (European).
- Put at S_max: worthless.
- Call at S_max: about S − K, discounted appropriately for the European case.

They enter the right-hand side through `rhs[0]` and `rhs[-1]`.

**Early exercise by projection:**

```python
V = np.maximum(V, payoff)
```

After each time step, any value below intrinsic is floored at intrinsic.
Strictly, the American problem is a linear complementarity problem; exact
solvers are PSOR or a penalty method. Projection is a simpler approximation
with a small extra time-discretization error. Mentioning this distinction is a
good interview answer.

`np.interp` then reads the price at S, which usually falls between grid nodes.

**The check.** The European PDE price matches BS to about 0.0006, which
validates the solver before trusting it on the American option.

### 7.2 Longstaff-Schwartz Monte Carlo (`lsm_price`)

**Simulating paths.** Under the risk-neutral measure GBM is simulated exactly in
log space:

```
ln S(t+dt) = ln S(t) + (r − q − σ²/2)dt + σ√dt·Z
```

No discretization error in the paths. The −σ²/2 term is the Itô correction, so
that E[S_t] grows at r − q.

**Antithetic variates.** For each Z, −Z is also used. The two paths are
negatively correlated, so their average has lower variance.

**The algorithm, backward in time:**

1. At maturity, each path's cash flow is the payoff.
2. At each earlier exercise date t:
   - Discount every path's future cash flow back one step to t.
   - Keep only in-the-money paths. Out-of-the-money paths would never
     exercise and would only add noise to the regression.
   - Regress the discounted future cash flows on a cubic polynomial in S_t/K.
     The fitted value estimates the continuation value E[future cash flow | S_t].
   - Where intrinsic > fitted continuation, exercise: the path's cash flow
     becomes the intrinsic value at t, replacing its future cash flow.
3. Discount to time 0 and average.

**The key subtlety.** The regression is used only to *decide* whether to
exercise. The value assigned to each path is the *realized* cash flow, not the
fitted value. This makes LSM robust: the regression only needs to get the
decision right.

**Why it is biased low:**
- Exercise is allowed only on 50 dates, so it prices a Bermudan option, worth
  slightly less than the American.
- The regression gives an approximate exercise rule. Any sub-optimal rule gives
  a lower value, since the true value is the maximum over all rules.

There is also a small upward bias, because the same paths fit the regression
and value the option. An independent set of valuation paths removes it; it is
usually smaller than the downward bias.

**Standard error** is computed on the pair averages, because a path and its
antithetic partner are not independent. Treating them as independent would
understate the error.

Result: 6.063 ± 0.013, 0.027 below the reference, consistent with the low bias
plus noise.

### 7.3 The exercise boundary (`exercise_boundary`)

At each time step: the highest stock price at which exercising is optimal
(intrinsic > continuation). Below that level S*(t), you exercise.

- **Shape:** rises to K at maturity (with no time left, any in-the-money put is
  exercised); lower further from maturity, where there is more optionality to
  give up.
- **Plotting:** odd and even steps sit on different node grids (S·u^(2k) vs
  S·u^(2k+1)). Plotting both makes the curve zigzag, so only even steps are
  plotted. The remaining staircase comes from the discrete node grid.

### 7.4 Dividends and the American call (`dividend_call_check`)

Holding the stock pays dividends; holding the call does not. When q is large
relative to r, the dividends given up can outweigh the call's time value, so
early exercise can become optimal. The premium is 0 at q = 0% and 2%, 0.086 at
5%, and 0.40 at 8%.

Both prices come from the same tree so their discretization errors cancel.
Comparing with analytic BS gave a misleading premium of −0.001.

---

## 8. Tests

| Test group | What it guards against |
|---|---|
| Convergence to BS, error decreasing with N | A broken tree or wrong p |
| Put-call parity (CRR and LR) | Errors in discounting or payoff |
| American call = European call; American put > European put; value ≥ intrinsic | A broken early-exercise check |
| Invalid inputs (N=0, unknown option type, even N for LR) | Silent wrong answers |
| Greeks vs analytic; call delta − put delta = 1 | Wrong finite differences |
| LR more accurate than CRR | A regression in the LR code |
| PDE vs BS and vs the tree; LSM within its error | The independent benchmarks drifting |
| Exercise boundary below K and rising | The boundary logic |
| Tree drawing produces PNG and SVG | The plotting function |

---

## Interview questions to practise

1. Why is p called a "risk-neutral" probability, and why must d < e^(r·dt) < u?
2. Why does put-call parity hold almost exactly on the tree, even for small N?
3. Where does the odd/even oscillation in CRR come from?
4. Why can theta be read from step 2 but not from step 1?
5. Why does Leisen-Reimer need an odd N?
6. Why is an American call on a stock with no dividends never exercised early?
7. Why do Crank-Nicolson solvers need Rannacher smoothing for options?
8. Why is Longstaff-Schwartz biased low, and why does it regress only on
   in-the-money paths?
9. What does projection approximate, and what would be the exact method?
