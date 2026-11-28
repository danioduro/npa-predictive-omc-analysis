"""Market-level volume forecasts and rule-based early-warning flags."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .schema import HORIZON


def _design(idx, n_total, months):
    X = np.c_[idx, np.sin(2 * np.pi * months / 12), np.cos(2 * np.pi * months / 12),
              np.sin(4 * np.pi * months / 12), np.cos(4 * np.pi * months / 12)]
    return X


def forecast_market(raw, h=HORIZON, seed=3, n_boot=1000):
    """Log-linear trend + seasonality per product; bootstrap intervals; 3-month holdout MAPE."""
    rng = np.random.default_rng(seed)
    m = raw.groupby("period")[["vol_pms", "vol_ago", "vol_lpg"]].sum().sort_index()
    rows, mapes = [], {}
    names = {"vol_pms": "Petrol (litres)", "vol_ago": "Diesel (litres)", "vol_lpg": "LPG (kg)"}
    for col, label in names.items():
        y = np.log(m[col].clip(lower=1).values)
        n = len(y)
        mon = m.index.month.values
        X = _design(np.arange(n), n, mon)
        # holdout check
        mdl = Ridge(alpha=1e-3).fit(X[:-h], y[:-h])
        pred_h = np.exp(mdl.predict(X[-h:]))
        mapes[label] = float(np.mean(np.abs(pred_h - np.exp(y[-h:])) / np.exp(y[-h:])))
        # final fit + forecast
        mdl = Ridge(alpha=1e-3).fit(X, y)
        res = y - mdl.predict(X)
        fut_idx = np.arange(n, n + h)
        fut_mon = ((m.index[-1].month + np.arange(1, h + 1) - 1) % 12) + 1
        mu = mdl.predict(_design(fut_idx, n, fut_mon))
        sims = np.exp(mu[None, :] + rng.choice(res, (n_boot, h)))
        fut_dates = pd.period_range(m.index[-1].to_period("M") + 1, periods=h, freq="M").to_timestamp()
        for j in range(h):
            rows.append(dict(product=label, period=fut_dates[j], forecast=float(np.exp(mu[j])),
                             p10=float(np.percentile(sims[:, j], 10)), p90=float(np.percentile(sims[:, j], 90))))
    fc = pd.DataFrame(rows)
    mape = pd.Series(mapes, name="holdout_MAPE")
    return fc, mape, m


def early_warnings(panel):
    """Transparent rule-based flags on the latest month (complements the ML risk score)."""
    p = panel.sort_values(["omc", "period"])
    out = []
    for omc, g in p.groupby("omc"):
        g = g.tail(6)
        last = g.iloc[-1]
        flags = []
        sh = g["share"].values
        if len(sh) >= 4 and np.all(np.diff(sh[-4:]) < 0):
            flags.append("Share falling 3 months running")
        if pd.notna(last["outlet_growth3"]) and last["outlet_growth3"] < -0.03:
            flags.append(f"Outlets down {last['outlet_growth3']*100:.1f}% in 3m")
        if pd.notna(last["margin_gap"]) and last["margin_gap"] < -1.0:
            flags.append(f"Margin {abs(last['margin_gap']):.1f}pp below market")
        if pd.notna(last["incident_rate_3m"]) and last["incident_rate_3m"] > p.groupby("period")["incident_rate"].median().iloc[-3:].mean() * 1.8:
            flags.append("Compliance incident rate high vs peers")
        if pd.notna(last["credit_days"]) and last["credit_days"] > p[p["period"] == last["period"]]["credit_days"].quantile(0.85):
            flags.append("Supplier credit days in top 15%")
        out.append(dict(omc=omc, n_flags=len(flags), flags="; ".join(flags)))
    return pd.DataFrame(out).sort_values("n_flags", ascending=False).reset_index(drop=True)
