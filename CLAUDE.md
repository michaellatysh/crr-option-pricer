# Project: CRR binomial trees with discrete dividends, Bermudan exercise and market conventions

The Cox–Ross–Rubinstein (CRR) tree is a discrete replication argument that converges to Black–Scholes–Merton,
and it handles early exercise through the discrete Snell envelope. Real contracts are not specified by a
maturity T and a constant yield q, but by calendar dates (valuation, spot, expiry, settlement, ex-dividend and
payment dates), cash dividends, an exercise schedule, and a day-count convention turning dates into year
fractions. The goal is a production-style CRR pricer in which **every relevant date sits exactly on the tree**.

## Market conventions

- **Day count ACT/365 Fixed.** For dates t0 ≤ t: τ(t0, t) = (#calendar days between t0 and t) / 365.
- **Discounting.** Zero rates r(T) are continuously compounded on ACT/365F, so P(t0, T) = exp(−r(T) τ(t0, T)).
  Interpolate linearly in r(T)τ (i.e. in ln P) between pillars. On a grid t0 < t1 < … < tN the step forward
  rate is f_i = −ln(P(t0, t_{i+1}) / P(t0, t_i)) / Δt_i.
- **Settlement lags.** The premium is paid on the spot date t0 + 2 business days. Exercise at e settles at
  e + s business days, so the intrinsic value received is discounted by P(e, e + s).
- **Cash dividends.** Dividend D_j goes ex on t_j^ex (price drop) and is paid on t_j^pay (cash flow).
  Its value at the ex-date is D_j P(t_j^ex, t_j^pay).
- **Exercise schedule.** European: {T}; Bermudan: {e_1, …, e_M}; American: every business day up to T.
- **Business days.** Weekends and the exchange holiday calendar; roll with Following (or Modified Following).

## Code layout

- `objects/option.py`: the option contract (`Option`, `CallOption`, `PutOption`).
- `objects/conventions.py`: market conventions (ACT/365F year fraction `tau`).
- `objects/tree.py`: `BinomialTree`, the uniform ACT/365F grid with key dates snapped to nodes.
- `objects/pricer.py`: the pricer (models, Greeks, dividends, exercise schedules, conventions).
- `M_Latysh_CRR_Option_Pricer.py`: earlier single-file version, kept for reference.

## Coding guidelines

This is a mathematics project, not a computer science project.

- Minimize the number of lines of code and maximize readability.
- Always assume the input is correct: no validation, no raised exceptions, no defensive checks.
- Write only the logic directly needed to compute the output: no extra helpers, properties, labels or convenience methods unless asked.
- Keep the mathematics visible: name variables after the notation above (S, K, T, r, sigma, tau, P, f_i, D_j) or comment the formula a line implements, e.g. `# (S - K)^+`.
