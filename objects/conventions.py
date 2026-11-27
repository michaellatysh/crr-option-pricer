# Market conventions: day counts, discounting on a zero curve, business days and variance time.
# A zero curve is a dict {pillar date T_k: continuously compounded zero rate r(T_k)} as of the valuation date t0.

import numpy as np


def tau(t0, t):
    return (t - t0).days / 365  # ACT/365F: τ(t0, t) = #calendar days / 365 (primary: tree grid, calendar variance time)


def act_360(t0, t):
    return (t - t0).days / 360  # ACT/360: #calendar days / 360


def thirty_360(t0, t):
    # 30E/360: [360 (Y2 - Y1) + 30 (M2 - M1) + min(D2, 30) - min(D1, 30)] / 360
    return (360 * (t.year - t0.year) + 30 * (t.month - t0.month) + min(t.day, 30) - min(t0.day, 30)) / 360


day_counts = {"ACT/365F": tau, "ACT/360": act_360, "30/360": thirty_360}


def discount(curve, t0, t, day_count=tau):
    # P(t0, T_k) = exp(-r(T_k) τ_dc(t0, T_k)) at the pillars; ln P linear in calendar time t = τ(t0, ·) in between, 0 at t0
    tau_k = [0] + [tau(t0, T_k) for T_k in curve]
    rtau_k = [0] + [r_k * day_count(t0, T_k) for T_k, r_k in curve.items()]
    return np.exp(-np.interp(t, tau_k, rtau_k))


def add_business_days(d, n, holidays=()):
    return np.busday_offset(d, n, roll="following", holidays=list(holidays)).item()  # roll Following, then n business days


def trading_time(t0, t, holidays=()):
    return np.busday_count(t0, t, holidays=list(holidays)) / 252  # #trading days / 252
