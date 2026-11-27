# %%
# Test case: CRR prices of calls and puts, K ∈ {90, 100, 110}, European / Bermudan / American.
# Market conventions: ACT/365F zero curve, T+2 premium and exercise settlement, calendar-time variance.

from datetime import date, timedelta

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