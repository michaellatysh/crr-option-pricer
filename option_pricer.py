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

# %%
