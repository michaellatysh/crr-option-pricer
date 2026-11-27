# %% [markdown]
## Project 3. Binomial trees in practice: CRR with discrete dividends, Bermudan exercise and market conventions
# Motivation
# The Cox–Ross–Rubinstein (CRR) tree is a discrete replication argument that converges to BSM,
# and it handles early exercise naturally through the discrete Snell envelope. Real contracts, however,
# are not specified by a maturity T and a constant yield q: they are specified by calendar dates
# (valuation, spot, expiry, settlement, ex-dividend and payment dates), by cash dividends, by an
# exercise schedule, and by a day-count convention that turns dates into year fractions. This project
# builds a production-style CRR pricer in which every relevant date sits exactly on the tree.

# %% [markdown]
# Test case: CRR prices of calls and puts, K ∈ {90, 100, 110}, European / Bermudan / American.
# Market conventions: ACT/365F zero curve, T+2 premium and exercise settlement, calendar-time variance.

# %%
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from objects.conventions import tau
from objects.option import CallOption, PutOption
from objects.pricer import Pricer
from objects.tree import BinomialTree

t0 = date(2026, 11, 10)                                    # valuation date
T = date(2027, 6, 18)                                      # expiry, τ(t0, T) = 220/365
bermudan = (date(2026, 12, 18), date(2027, 1, 15), date(2027, 2, 19), date(2027, 3, 19),
            date(2027, 4, 16), date(2027, 5, 21), T)       # third Fridays, Dec-2026 to Jun-2027
curve = {date(2026, 12, 10): 0.0200, date(2027, 2, 10): 0.0205,
         date(2027, 5, 10): 0.0210, date(2027, 11, 10): 0.0220}  # zero rates at 1M, 3M, 6M, 1Y from t0
dividends = ((date(2027, 1, 29), date(2027, 2, 2), 1.20),
             (date(2027, 5, 4), date(2027, 5, 6), 1.80))  # (t_j^ex, t_j^pay, D_j)
S0, sigma = 100, 0.25
strikes = (90, 100, 110)
N = 220                                                    # Δt = 1 day, so every date sits exactly on a node

pricer = Pricer(S0, sigma, curve, t0, dividends)

# %% [markdown]
## The price converges to the BSM benchmark as N increases, for K = 100 (European, no dividends).
no_dividends = Pricer(S0, sigma, curve, t0)                # BSM benchmark without dividends
Ns = np.arange(10, 501)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for a, option in zip(ax, (CallOption(100, T), PutOption(100, T))):
    a.plot(Ns, [no_dividends.price(option, n) for n in Ns], lw=0.8, label="CRR V_N")
    a.axhline(no_dividends.black_scholes(option), color="k", ls="--", label=f"BSM {no_dividends.black_scholes(option):.4f}")
    a.set(title=type(option).__name__[:-6], xlabel="number of time steps N", ylabel="price")
    a.legend()
plt.show()

# %% [markdown]
## Snapping error decreases as N increases.

Ns = np.arange(10, 1001)
option = CallOption(100, T, "Bermudan", bermudan)
error = [max(map(abs, BinomialTree(option, S0, n, sigma, t0, dividends).snapping_error().values())) for n in Ns]
fig, ax = plt.subplots(figsize=(9, 5))
ax.loglog(Ns, error, ".", ms=3, label="max |node time − true time| over ex-dates and Bermudan dates")
ax.loglog(Ns, 365 * tau(t0, T) / (2 * Ns), "k--", label="bound 365 Δt / 2 = 110 / N")
for k in (1, 2, 3, 4):
    ax.axvline(220 * k, color="C3", lw=0.8, label="N = 220 k: Δt = 1/k day, error = 0" if k == 1 else None)
ax.set(xlabel="number of time steps N", ylabel="snapping error [days]", ylim=(1e-2, 20))
ax.legend()
plt.show()

# %% [markdown]
## The European call prices of each dividend model compared to the BSM benchmark, for N = 220.
models = ("escrowed", "continuous", "exact-drop", "proportional")
V_BSM = [pricer.black_scholes(CallOption(K, T)) for K in strikes]  # BSM on the escrowed spot S0 - PV(D), volatility σ
fig, ax = plt.subplots(figsize=(9, 5))
for m, model in enumerate(models):
    ax.bar(np.arange(3) + 0.2 * (m - 1.5), [pricer.price(CallOption(K, T), N, model) - V for K, V in zip(strikes, V_BSM)],
           0.2, label=model)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(3), [f"K = {K}\nBSM {V:.4f}" for K, V in zip(strikes, V_BSM)])
ax.set(ylabel="V_model − V_BSM")
ax.legend()
plt.show()

tree = BinomialTree(CallOption(100, T), S0, N, sigma, t0, dividends)
k, D = tree.ex_nodes[0], dividends[0][2]
print(f"(S0 u − D1) d = {(S0 * tree.u - D) * tree.d:.4f} ≠ (S0 d − D1) u = {(S0 * tree.d - D) * tree.u:.4f}"
      f"  →  cash-drop tree recombines: {tree.recombines()}")
print("proportional S → S (1 − δ_j) tree recombines:",
      BinomialTree(CallOption(100, T), S0, N, sigma, t0, [(e, p, D / S0) for e, p, D in dividends], True).recombines())
print(f"S < D_j never occurs here: lowest node at the first ex-date S_(k,0) = {tree.S(k)[0]:.2f} > D1 = {D}")

# %% [markdown]
## European, Bermudan, and American put prices (no dividends), for K = 100 and N = 220.
V_eur, V_am = (pricer.price(PutOption(100, T, style), N) for style in ("European", "American"))
Ms = np.arange(1, 221)                                     # M Bermudan dates t0 + round(220 k / M) days, k = 1, ..., M
V_ber = [pricer.price(PutOption(100, T, "Bermudan", [t0 + timedelta(round(220 * k / M)) for k in range(1, M + 1)]), N)
         for M in Ms]
fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogx(Ms, V_ber, ".-", ms=4, label="Bermudan, M equally spaced dates")
ax.axhline(V_eur, color="C2", ls="--", label=f"European {V_eur:.4f}")
ax.axhline(V_am, color="C3", ls="--", label=f"American {V_am:.4f}")
ax.set(xlabel="number of Bermudan dates M", ylabel="put price")
ax.legend()
plt.show()

print("V_eur ≤ V_ber(M) ≤ V_am for every M:", all(V_eur <= V <= V_am for V in V_ber))
for K in strikes:
    V = [pricer.price(PutOption(K, T, style, bermudan), N) for style in ("European", "Bermudan", "American")]
    print(f"K = {K}: V_eur = {V[0]:.4f} ≤ V_ber = {V[1]:.4f} (third Fridays) ≤ V_am = {V[2]:.4f}: {V[0] <= V[1] <= V[2]}")

# %% [markdown]
## Early exercise (K = 100, exact-drop dividends, no settlement lags): American calls only just before ex-dates, Merton's condition, and the American put boundary S*(t).
# Exercising at $t_j^{ex-}$ pays $S - K$; holding until $t_{j+1}^{ex-}$ is worth at least $S - D_j - K\,P(t_j^{ex}, t_{j+1}^{ex})$
# ($t_{n+1}^{ex} = T$). Hence early exercise just before $t_j^{ex}$ is never optimal if $D_j \le K\,\big(1 - P(t_j^{ex}, t_{j+1}^{ex})\big)$;
# with $D = 0$ the call is never exercised early.

pricer0 = Pricer(S0, sigma, curve, t0, dividends, lags=(0, 0))  # exercise pays S - K immediately
call, put = CallOption(100, T, "American"), PutOption(100, T, "American")
day = lambda i: t0 + timedelta(int(i))                     # node i = day i (Δt = 1 day)
fig, ax = plt.subplots(1, 3, figsize=(16, 5))

tree = pricer0.rollback(call, N, "exact-drop")             # (a) call exercise region
ax[0].scatter([day(i) for i, S in tree.exercised.items() for _ in S], np.concatenate(list(tree.exercised.values())), s=4)
for t_ex, _, _ in dividends:
    ax[0].axvline(t_ex, color="k", ls=":", lw=0.8)
ax[0].set(title="call: nodes where exercise is optimal", ylabel="S", xlim=(t0, T), ylim=(50, 300))

t_ex = [t for t, _, _ in dividends] + [T]                  # (b) Merton: S* just before t_j^ex vs D_j
for j in range(2):
    bound = 100 * (1 - pricer0.P(tau(t0, t_ex[j + 1])) / pricer0.P(tau(t0, t_ex[j])))  # K (1 - P(t_j^ex, t_{j+1}^ex))
    Ds = np.linspace(0, 2 * bound, 50)
    S_star = []
    for D_j in Ds:
        divs = [(e, p, D_j if l == j else D) for l, (e, p, D) in enumerate(dividends)]
        S_ex = Pricer(S0, sigma, curve, t0, divs, lags=(0, 0)).rollback(call, N, "exact-drop").exercised[tree.ex_nodes[j] - 1]
        S_star.append(S_ex.min() if len(S_ex) else np.nan)  # lowest S exercised at t_j^ex - 1 day
    ax[1].plot(Ds, S_star, ".-", color=f"C{j}", label=f"j = {j + 1}")
    ax[1].axvline(bound, color=f"C{j}", ls="--", label=f"K (1 − P) = {bound:.3f}")
ax[1].set(title="call: exercise boundary just before t_j^ex", xlabel="D_j", ylabel="S*", xlim=(0, None))
ax[1].legend()

for model in ("ignore", "exact-drop"):                     # (c) put exercise boundary S*(t)
    exercised = {i: S for i, S in pricer0.rollback(put, N, model).exercised.items() if len(S) and i % 2 == 0}  # even layers: no odd/even zigzag
    ax[2].plot([day(i) for i in exercised], [S.max() for S in exercised.values()], label=model)
for t_ex_j, _, _ in dividends:
    ax[2].axvline(t_ex_j, color="k", ls=":", lw=0.8)
ax[2].set(title="put: exercise boundary S*(t)", ylabel="S*", xlim=(t0, T))
ax[2].legend()
fig.autofmt_xdate()
plt.show()

print("call, no dividends: exercised nodes =", sum(map(len, pricer0.rollback(call, N, "ignore").exercised.values())))
cum = [t - timedelta(1) for t in t_ex[:-1]]
print(f"call: V_am = {pricer0.price(call, N, 'exact-drop'):.4f} = V_ber(t_j^ex - 1 day, T) = "
      f"{pricer0.price(CallOption(100, T, 'Bermudan', cum + [T]), N, 'exact-drop'):.4f} > V_eur = "
      f"{pricer0.price(CallOption(100, T), N, 'exact-drop'):.4f}")
for model in ("ignore", "exact-drop"):
    print(f"put early-exercise premium V_am − V_eur ({model}):",
          ", ".join(f"K = {K}: {pricer0.price(PutOption(K, T, 'American'), N, model) - pricer0.price(PutOption(K, T), N, model):.4f}"
                    for K in strikes))

# %% [markdown]
## Impact of conventions, in bp of premium 10⁴ (V_alt − V) / V, for K = 100, exact-drop dividends and N = 220.
# Base: ACT/365F zero curve, T+2 spot and exercise settlement, dividends discounted from the payment date, every date on a node, calendar-time variance. Each row changes one convention.

r_T = -np.log(pricer.P(tau(t0, T))) / tau(t0, T)          # flat rate repricing P(t0, T)
snap = lambda d: t0 + timedelta(5 * round((d - t0).days / 5))  # node of a Δt = 5-day grid (N = 44) nearest to d
scenarios = {"ACT/360 (vs ACT/365F)":                  (Pricer(S0, sigma, curve, t0, dividends, "ACT/360"), bermudan),
             "30/360 (vs ACT/365F)":                   (Pricer(S0, sigma, curve, t0, dividends, "30/360"), bermudan),
             "flat rate r(T) (vs zero curve)":         (Pricer(S0, sigma, {date.max: r_T}, t0, dividends), bermudan),
             "no settlement lags (vs T+2)":            (Pricer(S0, sigma, curve, t0, dividends, lags=(0, 0)), bermudan),
             "dividends discounted to ex (vs pay)":    (Pricer(S0, sigma, curve, t0, [(e, e, D) for e, _, D in dividends]), bermudan),
             "dates snapped to Δt = 5 days (vs exact)": (Pricer(S0, sigma, curve, t0, [(snap(e), p, D) for e, p, D in dividends]),
                                                        [snap(e) for e in bermudan]),
             "trading time / 252 (vs calendar / 365)": (Pricer(S0, sigma, curve, t0, dividends, variance_time="trading"), bermudan)}
options = [(Option, style) for Option in (CallOption, PutOption) for style in ("European", "Bermudan", "American")]
prices = lambda p, dates: np.array([p.price(Option(100, T, style, dates), N, "exact-drop") for Option, style in options])
V = prices(pricer, bermudan)
table = pd.DataFrame([V] + [1e4 * (prices(p, dates) / V - 1) for p, dates in scenarios.values()],
                     index=["base premium"] + list(scenarios),
                     columns=pd.MultiIndex.from_tuples([(Option.__name__[:-6], style) for Option, style in options]))
table.apply(lambda row: row.map("{:.4f}".format if row.name == "base premium" else "{:+.1f}".format), axis=1)

# %% [markdown]
## Convergence (K = 100 put, escrowed dividends): the CRR error oscillates with the parity of N; averaging consecutive N and a strike-centred tree remove the oscillation.
# Terminal nodes $\tilde S_0 u^{2j-N}$ interleave for odd and even $N$, so the distance from $K$ to the nearest node, and with it the payoff error, alternates with $N$.
# Benchmarks: BSM on the escrowed spot with $\tilde\sigma$ (European); Richardson $2V_{2M} - V_M$ on strike-centred trees, $M = 1760$ (American).

centred = Pricer(S0, sigma, curve, t0, dividends, centred=True)
sigma_tilde = sigma * S0 / (S0 - sum(pricer.PV))           # σ~ = σ S0 / (S0 - PV(D)), as in the escrowed tree
Ns = np.arange(20, 401)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for k, style in enumerate(("European", "American")):
    put = PutOption(100, T, style)
    V_ref = (Pricer(S0, sigma_tilde, curve, t0, dividends).black_scholes(put) if style == "European" else
             2 * centred.price(put, 3520, "escrowed") - centred.price(put, 1760, "escrowed"))
    V = np.array([pricer.price(put, n, "escrowed") for n in np.append(Ns, Ns[-1] + 1)])
    ax[k].plot(Ns, V[:-1] - V_ref, lw=0.8, label="CRR")
    ax[k].plot(Ns, (V[:-1] + V[1:]) / 2 - V_ref, label="(V_N + V_{N+1}) / 2")
    ax[k].plot(Ns, [centred.price(put, n, "escrowed") - V_ref for n in Ns], label="strike-centred")
    ax[k].axhline(0, color="k", lw=0.8)
    ax[k].set(title=f"{style} put, benchmark {V_ref:.4f}", xlabel="N", ylabel="V_N − benchmark", xscale="log")
    ax[k].legend()
plt.show()

# %% [markdown]
## Δ, Γ and Θ from the tree nodes vs BSM (K = 100, escrowed tree with σ̃ and BSM on the escrowed spot with σ̃, N = 220, Θ per calendar day).

bsm = Pricer(S0, sigma_tilde, curve, t0, dividends)
options = (CallOption(100, T), PutOption(100, T))
pd.DataFrame({(type(o).__name__[:-6], source): values
              for o in options for source, values in
              (("tree", [pricer.delta(o, N, "escrowed"), pricer.gamma(o, N, "escrowed"), pricer.theta(o, N, "escrowed") / 365]),
               ("BSM", [bsm.black_scholes_delta(o), bsm.black_scholes_gamma(o), bsm.black_scholes_theta(o) / 365]))},
             index=["Δ", "Γ", "Θ per day"]).round(5)

# %% [markdown]
## Δ and Θ jump across the ex-dates (K = 100 European, exact-drop dividends, S = 100 held fixed, valuation date t moved day by day, Δt = 1 day).

days = [t0 + timedelta(n) for n in range(0, 218)]
pricers = [Pricer(S0, sigma, {T_k: r for T_k, r in curve.items() if T_k > t}, t,
                  [div for div in dividends if div[0] > t]) for t in days]  # same zero rates to the remaining pillars
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for o in (CallOption(100, T), PutOption(100, T)):
    ax[0].plot(days, [p.delta(o, (T - t).days, "exact-drop") for p, t in zip(pricers, days)], label=type(o).__name__[:-6])
    ax[1].plot(days, [p.theta(o, (T - t).days, "exact-drop") / 365 for p, t in zip(pricers, days)], label=type(o).__name__[:-6])
for a, title in zip(ax, ("Δ(t)", "Θ(t) per calendar day")):
    for t_ex, _, _ in dividends:
        a.axvline(t_ex, color="k", ls=":", lw=0.8)
    a.set(title=title, xlabel="valuation date t")
    a.legend()
fig.autofmt_xdate()
plt.show()

# %% [markdown]
## Conclusions
# **Why is there no closed formula for the American put?** Its price $\sup_{\tau} \mathbb{E}\big[P(t_0, \tau)\,(K - S_\tau)^+\big]$ is a free-boundary problem:
# the exercise boundary $S^*(t)$ is unknown and must be found together with $V$ (value matching and smooth pasting at $S^*$).
# For $r > 0$ early exercise has value (interest on $K$), so $V^{am} > V^{eur}$, and $S^*(t)$ solves a nonlinear integral equation with no closed form.
# Only the perpetual put (no $t$-dependence) and the American call without dividends ($= V^{eur}$) are explicit.
#
# **Why is the Snell-envelope exercise rule optimal?** $U_i = \max\big(Z_i,\ e^{-f_i \Delta t}\,\mathbb{E}[U_{i+1}]\big)$ is the smallest supermartingale dominating the payoff $Z$.
# Being a supermartingale, $U_0 \ge \mathbb{E}[Z_\tau]$ for every stopping time $\tau$; stopped at $\tau^* = \min\{i : U_i = Z_i\}$ it is a martingale, so $U_0 = \mathbb{E}[Z_{\tau^*}]$.
# Exercising as soon as payoff = continuation value therefore attains the supremum, and $U_0$ is the super-replication price.
#
# **Which dividend model is consistent with no-arbitrage and positive prices?** The exact cash drop $S \mapsto \max(S - D_j, 0)$ with limited liability:
# the share falls by exactly the dividend paid (otherwise buy cum, sell ex), and capping the dividend at $S$ keeps $S \ge 0$ (absorbing at 0).
# Escrowed and proportional models are positive too, but they replace the dynamics: escrowed bounds $S$ below by $PV(D)$ and its $\tilde\sigma$ depends on the option's horizon;
# proportional and continuous yield turn the cash dividend into a random or smeared amount.
#
# **Why do desks quote the volatility of the escrowed process?** The escrowed part $\tilde S = S - PV(D)$ is the random part of the share, and the forward $F = \tilde S / P(t_0, T)$ it implies is
# exactly what a European payoff depends on: Black's formula on $F$ with one $\tilde\sigma$ prices it in closed form.
# The known dividends sit in the forward, so the quoted volatility does not jump at ex-dates and is comparable across strikes, maturities and dividend dates,
# whereas the spot volatility $\approx \tilde\sigma\,\tilde S / S$ changes every time a dividend is paid.

# %%
