# This class represents a pricer for financial options, specifically for European, American, and Bermudan options.
# It includes methods to calculate the option's price using various models and techniques, such as the Black-Scholes model, binomial trees, and Monte Carlo simulations. The pricer can handle both call and put options and allows for customization of parameters like volatility, interest rates, and time to expiration.
# It stores methods to compute the option's price, Greeks, and other relevant metrics,
# providing a comprehensive toolkit for option pricing and analysis.
# It specifically addresses several models of handling dividends, exercise schedules, and market conventions.
#
# Dividend convention: the ex-date node k = node(t_j^ex) carries the ex-dividend price, i.e. the drop happens
# between t_{k-1} and t_k, and exercise at t_k receives the ex-dividend intrinsic value.
#
# Conventions: zero rates are applied with the day count `day_count`; the premium is paid on t0 + lags[0] business days
# and exercise at e settles at e + lags[1] business days; the variance σ² τ runs in calendar (ACT/365F) or trading time.
# centred=True builds strike-centred trees (K on a node at T) instead of CRR trees.


from datetime import timedelta

import numpy as np
from scipy.stats import norm

from objects.conventions import add_business_days, day_counts, discount, tau, trading_time
from objects.option import CallOption
from objects.tree import BinomialTree


class Pricer:
    def __init__(self, spot, sigma, curve, t0, dividends=(), day_count="ACT/365F", variance_time="calendar",
                 lags=(2, 2), holidays=(), centred=False):
        self.S0, self.t0, self.dividends, self.centred = spot, t0, dividends, centred      # dividends: tuples (t_ex, t_pay, D)
        self.P = lambda t: discount(curve, t0, t, day_counts[day_count])                   # P(t0, t), t = τ(t0, ·); curve: {T_k: r(T_k)}
        self.P_settle = lambda d, s: self.P(tau(t0, add_business_days(d, s, holidays)))     # P(t0, d + s business days)
        self.lags = lags                                                                    # (spot lag, exercise settlement lag)
        self.PV = [D * self.P(tau(t0, t_pay)) for _, t_pay, D in dividends]                 # D_j P(t0, t_j^pay)
        self.sigma = lambda T: sigma * np.sqrt(trading_time(t0, T, holidays) / tau(t0, T)
                                               if variance_time == "trading" else 1)        # σ_eff² τ(t0, T) = σ² τ_var(t0, T)

    def rollback(self, option, N, dividend_model):
        # backward induction; returns the tree with (S_i, V_i) at layers i = 0, 1, 2 and the early-exercise nodes
        # each model returns the tree, the stock price S(i) at layer i, a yield q and the ex -> cum maps at ex-nodes
        tree, S, q, cum = {"ignore": self.ignore, "escrowed": self.escrowed, "continuous": self.continuous,
                           "exact-drop": self.exact_drop, "proportional": self.proportional}[dividend_model](option, N)
        u, d, dt = tree.u, tree.d, tree.dt
        f = -np.diff(np.log(self.P(tree.t))) / dt                           # f_i = -ln(P(t0, t_{i+1}) / P(t0, t_i)) / Δt
        p = (np.exp((f - q) * dt) - d) / (u - d)                             # risk-neutral p_i = (e^{(f_i - q) Δt} - d) / (u - d)
        payoff = lambda i: option.intrinsic_value(S(i)) * self.P_settle(self.t0 + timedelta(round(365 * tree.t[i])),
                                                                        self.lags[1]) / self.P(tree.t[i])  # (S - K)^+ P(t_i, t_i + s)
        P_spot = self.P_settle(self.t0, self.lags[0])                       # premium paid on the spot date t0 + s
        V = payoff(N)                                                        # V_N = payoff(S_N)
        for i in range(N - 1, -1, -1):
            if i + 1 in cum:
                V = cum[i + 1](V)                                            # ex-dividend values -> cum-dividend values
            V = np.exp(-f[i] * dt) * (p[i] * V[1:] + (1 - p[i]) * V[:-1])  # V_i = e^{-f_i Δt} (p_i V_{i+1}^u + (1-p_i) V_{i+1}^d)
            if i in tree.exercise_nodes:
                exercise = payoff(i)
                tree.exercised[i] = S(i)[exercise > V]                       # exercise region: payoff > continuation
                V = np.maximum(V, exercise)                                  # Snell envelope: max(continuation, exercise)
            if i <= 2:
                tree.layers[i] = S(i), V / P_spot                            # (S_i, V_i) in premium terms, for the Greeks
        return tree

    def price(self, option, N, dividend_model="ignore"):
        return self.rollback(option, N, dividend_model).layers[0][1][0]     # V_{0,0}

    def delta(self, option, N, dividend_model="ignore"):
        (S1, V1) = self.rollback(option, N, dividend_model).layers[1]
        return (V1[1] - V1[0]) / (S1[1] - S1[0])                            # Δ = (V_{1,1} - V_{1,0}) / (S_{1,1} - S_{1,0})

    def gamma(self, option, N, dividend_model="ignore"):
        (S2, V2) = self.rollback(option, N, dividend_model).layers[2]
        delta = np.diff(V2) / np.diff(S2)                                    # Δ_{2,down}, Δ_{2,up}
        return (delta[1] - delta[0]) / ((S2[2] - S2[0]) / 2)                # Γ = (Δ_{2,up} - Δ_{2,down}) / ((S_{2,2} - S_{2,0}) / 2)

    def theta(self, option, N, dividend_model="ignore"):
        tree = self.rollback(option, N, dividend_model)
        return (tree.layers[2][1][1] - tree.layers[0][1][0]) / (2 * tree.dt)  # Θ = (V_{2,1} - V_{0,0}) / (2 Δt) per year, S_{2,1} = S_{0,0}

    def bsm(self, option):
        # BSM on the escrowed spot S~ = S0 - PV(D): returns ω = ±1 (call/put), a = P(t0, T + s) / (P(t0, t0 + s) P(t0, T))
        # (payoff paid at T + s, premium at t0 + s), S~, K P(t0, T), d1 = [ln(F/K) + σ²T/2] / (σ√T) with F = S~ / P(t0, T), σ√T
        T = tau(self.t0, option.expiry)
        S_tilde, KP, s = self.S0 - sum(self.PV), option.strike * self.P(T), self.sigma(option.expiry) * np.sqrt(T)
        a = self.P_settle(option.expiry, self.lags[1]) / self.P_settle(self.t0, self.lags[0]) / self.P(T)
        return 1 if isinstance(option, CallOption) else -1, a, S_tilde, KP, np.log(S_tilde / KP) / s + s / 2, s

    def black_scholes(self, option):
        w, a, S_tilde, KP, d1, s = self.bsm(option)
        return w * a * (S_tilde * norm.cdf(w * d1) - KP * norm.cdf(w * (d1 - s)))     # V = ω a (S~ N(ω d1) - K P(t0, T) N(ω d2))

    def black_scholes_delta(self, option):
        w, a, S_tilde, KP, d1, s = self.bsm(option)
        return w * a * norm.cdf(w * d1)                                               # Δ = ω a N(ω d1)

    def black_scholes_gamma(self, option):
        w, a, S_tilde, KP, d1, s = self.bsm(option)
        return a * norm.pdf(d1) / (S_tilde * s)                                       # Γ = a φ(d1) / (S~ σ√T)

    def black_scholes_theta(self, option):
        # per year, S~ fixed (as on the escrowed tree); f0 = -ln P(t0, t0 + 1 day) · 365 is the short rate at t0
        w, a, S_tilde, KP, d1, s = self.bsm(option)
        f0, T = -np.log(self.P(1 / 365)) * 365, tau(self.t0, option.expiry)
        return a * (-S_tilde * norm.pdf(d1) * s / (2 * T) - w * f0 * KP * norm.cdf(w * (d1 - s)))  # Θ = a (-S~ φ(d1) σ / (2√T) - ω f0 K P(t0, T) N(ω d2))

    def ignore(self, option, N):
        tree = BinomialTree(option, self.S0, N, self.sigma(option.expiry), self.t0, centred=self.centred)
        return tree, tree.S, 0, {}

    def escrowed(self, option, N):
        # (a) S_t = S~_t + Σ_{t_j^ex > t} D_j P(t, t_j^pay), CRR tree on S~ with S~_0 = S0 - PV(D), σ~ = σ S0 / (S0 - PV(D))
        S_tilde0 = self.S0 - sum(self.PV)
        tree = BinomialTree(option, S_tilde0, N, self.sigma(option.expiry) * self.S0 / S_tilde0, self.t0, centred=self.centred)
        P = self.P(tree.t)
        PV_t = sum(PV_j / P * (np.arange(N + 1) < tree.node(t_ex))                 # D_j P(t_i, t_j^pay) = D_j P(t0, t_j^pay) / P(t0, t_i)
                   for (t_ex, _, _), PV_j in zip(self.dividends, self.PV))          # for t_i < t_j^ex
        return tree, lambda i: tree.S(i) + PV_t[i], 0, {}

    def continuous(self, option, N):
        # (b) equivalent yield matching the forward to expiry: S0 e^{-qT} = S0 - PV(D)
        tree = BinomialTree(option, self.S0, N, self.sigma(option.expiry), self.t0, centred=self.centred)
        return tree, tree.S, -np.log(1 - sum(self.PV) / self.S0) / tree.t[-1], {}

    def exact_drop(self, option, N):
        # (c) exact S -> S - D_j at t_j^ex on the dividend-free lattice (which recombines), Vellekoop–Nieuwenhuis:
        # V_cum(S_{k,j}) = V_ex(S_{k,j} - D_j P(t_j^ex, t_j^pay)), linearly interpolated between the nodes of layer k.
        # Below the lowest node, V_ex is extrapolated linearly from the two lowest nodes (floored at 0).
        # S ≤ D_j: limited liability caps the dividend at S, the share drops to S = 0 and stays there (absorbing),
        # so V_cum = V(0) = max_{e ≥ k} payoff(0) P(t_k, t_e): 0 for a call, K discounted to the earliest exercise date for a put.
        tree = BinomialTree(option, self.S0, N, self.sigma(option.expiry), self.t0, self.dividends, centred=self.centred)
        P = self.P(tree.t)
        def ex_to_cum(k, D_ex):
            S_k, V_zero = tree.S(k), max(option.intrinsic_value(0) * P[e] / P[k] for e in tree.exercise_nodes if e >= k)
            x = S_k - D_ex                                                             # ex-dividend price S - D_j P(t_j^ex, t_j^pay)
            return lambda V: np.where(x <= 0, V_zero, np.where(x < S_k[0], np.maximum(V[0] + (x - S_k[0]) * (V[1] - V[0]) / (S_k[1] - S_k[0]), 0),
                                                               np.interp(x, S_k, V)))
        return tree, tree.S, 0, {k: ex_to_cum(k, PV_j / P[k]) for k, PV_j in zip(tree.ex_nodes, self.PV)}

    def proportional(self, option, N):
        # S -> S (1 - δ_j) at t_j^ex, δ_j matching the forwards: Π_{l ≤ j} (1 - δ_l) = 1 - Σ_{l ≤ j} PV_l / S0
        keep = 1 - np.cumsum(self.PV) / self.S0
        delta = 1 - keep / np.append(1, keep[:-1])
        tree = BinomialTree(option, self.S0, N, self.sigma(option.expiry), self.t0,
                            [(t_ex, t_pay, δ) for (t_ex, t_pay, _), δ in zip(self.dividends, delta)], proportional=True,
                            centred=self.centred)
        return tree, lambda i: tree.S(i) * np.prod([1 - δ for k, δ in zip(tree.ex_nodes, delta) if k <= i]), 0, {}
