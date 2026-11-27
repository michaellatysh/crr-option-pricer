# A CRR binomial tree on a uniform ACT/365F grid t_i = i Δt, i = 0, ..., N, with Δt = τ(t0, T) / N.
# t0 and T are nodes by construction; every ex-date and exercise date is snapped to its nearest node.

import numpy as np

from objects.conventions import tau


class BinomialTree:
    def __init__(self, option, spot, N, sigma, t0, dividends=(), proportional=False):
        self.option, self.S0, self.N, self.sigma, self.t0 = option, spot, N, sigma, t0
        self.dividends = dividends                    # tuples (t_ex, t_pay, D) with cash D, or δ if proportional
        self.proportional = proportional
        self.dt = tau(t0, option.expiry) / N          # Δt
        self.t = self.dt * np.arange(N + 1)           # t_i = i Δt
        self.u, self.d = self.up_down()
        self.layers = {}                              # {i: (S_i, V_i)} for i = 0, 1, 2, filled by the backward induction
        self.ex_nodes = [self.node(t_ex) for t_ex, _, _ in dividends]
        self.exercise_nodes = {"European": [N],
                               "Bermudan": [self.node(e) for e in option.exercise_dates],
                               "American": list(range(N + 1))}[option.exercise_style]  # every node ≈ every business day

    def node(self, date):
        return round(tau(self.t0, date) / self.dt)    # index i of the node nearest to date

    def up_down(self):
        u = np.exp(self.sigma * np.sqrt(self.dt))     # u = e^{σ √Δt}
        return u, 1 / u                               # d = 1/u

    def S(self, i):
        return self.S0 * self.u ** (2 * np.arange(i + 1) - i)  # S_{i,j} = S0 u^j d^{i-j}, j = 0, ..., i

    def recombines(self):
        # explicit forward build with the drops S -> S(1 - δ_j) or S -> S - D_j at the ex-nodes;
        # recombining iff the up-move from node j meets the down-move from node j + 1: S_{i,j} u = S_{i,j+1} d
        drop = lambda S, D: S * (1 - D) if self.proportional else S - D
        drops = {k: D for k, (_, _, D) in zip(self.ex_nodes, self.dividends)}
        S = np.array([self.S0])
        for i in range(1, self.N + 1):
            up, down = S * self.u, S * self.d
            if i in drops:
                up, down = drop(up, drops[i]), drop(down, drops[i])
            if not np.allclose(up[:-1], down[1:]):
                return False
            S = np.append(down[0], up)
        return True

    def snapping_error(self):
        # node time minus true time, in days (|error| ≤ 365 Δt / 2)
        dates = [t_ex for t_ex, _, _ in self.dividends] + list(self.option.exercise_dates)
        return {date: 365 * (self.node(date) * self.dt - tau(self.t0, date)) for date in dates}
