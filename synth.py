"""Synthetic downstream data generator (FICTIONAL OMCs).

Purpose: lets the whole pipeline run and be tested before real NPA returns are
plugged in. The data-generating process encodes plausible economics:
  * share responds to outlet footprint, price premium and compliance record
  * margin squeezes (worse for OMCs with long supplier credit when FX moves)
    lead to outlet closures and compliance slippage
It is NOT real market data and must never be quoted as such.
"""
import numpy as np
import pandas as pd

from .schema import REGIONS_GH


def make_synthetic(start="2022-01", end="2026-10", n_omcs=14, seed=7):
    rng = np.random.default_rng(seed)
    periods = pd.period_range(start, end, freq="M")
    T = len(periods)
    omcs = [f"OMC-{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_omcs]]
    R = len(REGIONS_GH)

    # ---- latent OMC traits -------------------------------------------------
    strength = np.sort(rng.normal(0, 0.28, n_omcs))[::-1]
    strength = rng.permutation(strength)
    expansion = rng.uniform(0.002, 0.02, n_omcs)
    leverage = rng.uniform(0.0, 1.0, n_omcs)          # drives credit days
    price_prem = rng.normal(0.0, 0.012, n_omcs)       # structural price premium
    quality = rng.uniform(0.3, 1.5, n_omcs)           # compliance risk
    base_margin = rng.normal(8.0, 0.8, n_omcs)
    credit_days = 15 + 55 * leverage + rng.normal(0, 3, n_omcs)

    region_w = np.array([0.22, 0.17, 0.08, 0.04, 0.07, 0.08, 0.05, 0.02,
                         0.05, 0.02, 0.02, 0.03, 0.02, 0.05, 0.04, 0.04])
    region_w = region_w / region_w.sum()
    region_pref = rng.normal(0, 0.35, (n_omcs, R))     # regional strength

    # ---- market drivers ----------------------------------------------------
    brent = np.zeros(T)
    brent[0] = 82
    for t in range(1, T):
        brent[t] = brent[t - 1] + 0.08 * (80 - brent[t - 1]) + rng.normal(0, 3.2)
    fx = np.zeros(T)
    fx[0] = 8.5
    for t in range(1, T):
        shock = rng.normal(0.004, 0.012)
        if rng.random() < 0.05:
            shock += rng.uniform(0.03, 0.07)
        fx[t] = fx[t - 1] * (1 + shock)
    fx = np.clip(fx, 8, 20)
    fx_chg = np.r_[0, np.diff(np.log(fx))]
    ex_ref = 0.0255 * brent * fx / 8.5 * 1.0 + 4.2   # GHS/L toy cost build-up

    # ---- state -------------------------------------------------------------
    outlets = np.zeros((n_omcs, R))
    base_outlets = np.exp(strength)[:, None] * region_w[None, :] * 520
    outlets[:] = np.maximum(1, np.round(base_outlets * rng.uniform(0.8, 1.2, (n_omcs, R))))
    margin = base_margin.copy()
    incidents_lag = np.zeros(n_omcs)

    rows = []
    for t, p in enumerate(periods):
        season = 1 + 0.06 * np.sin(2 * np.pi * (p.month - 2) / 12)
        trend = 1 + 0.004 * t
        macro_demand = trend * season

        # margins: FX shock squeezes leveraged OMCs
        squeeze = -45 * fx_chg[t] * (credit_days / 40.0)
        margin = (0.85 * margin + 0.15 * base_margin + squeeze + rng.normal(0, 0.25, n_omcs))
        margin = np.clip(margin, 1.5, 14)
        pump = ex_ref[t] * (1 + margin / 100) * (1 + price_prem) * (1 + rng.normal(0, 0.003, n_omcs))
        mkt_price = pump.mean()
        prem = pump / mkt_price - 1

        # outlets respond to margin health and ambition
        stress = np.clip(6.0 - margin, 0, None)
        for i in range(n_omcs):
            grow = expansion[i] * (1 + 0.25 * (margin[i] - base_margin[i])) - 0.006 * stress[i]
            delta = rng.poisson(outlets[i] * max(grow, 0.0)) \
                - rng.poisson(outlets[i] * (0.002 + 0.01 * stress[i]))
            outlets[i] = np.maximum(0, outlets[i] + delta)

        # incidents
        lam = outlets.sum(1) * 0.004 * quality * (1 + 0.5 * stress)
        inc = rng.poisson(lam)

        # utility -> regional share
        util = (strength[:, None] + region_pref
                + 0.85 * np.log1p(outlets)
                - 6.0 * prem[:, None]
                - 0.03 * incidents_lag[:, None] / np.maximum(1, outlets.sum(1))[:, None] * 100)
        util = util + rng.normal(0, 0.05, util.shape)
        ex = np.exp(util) * (outlets > 0)
        share_ir = ex / np.maximum(ex.sum(0, keepdims=True), 1e-9)

        price_effect = (1 - 1.1 * (mkt_price / ex_ref[t] / 1.08 - 1))
        for prod, scale, mix_noise in (("vol_pms", 9.5e6, 0.0), ("vol_ago", 7.5e6, 0.02),
                                       ("vol_lpg", 2.6e6, 0.04)):
            dem = region_w * scale * macro_demand * price_effect * (1 + rng.normal(0, 0.02, R))
            pshare = share_ir * np.exp(rng.normal(0, mix_noise + 0.02, share_ir.shape))
            pshare = pshare / pshare.sum(0, keepdims=True)
            vol = pshare * dem[None, :]
            if prod == "vol_pms":
                vol_pms = vol
            elif prod == "vol_ago":
                vol_ago = vol
            else:
                vol_lpg = vol
        for i in range(n_omcs):
            inc_r = rng.multinomial(int(inc[i]), outlets[i] / max(outlets[i].sum(), 1)) \
                if outlets[i].sum() > 0 else np.zeros(R, int)
            for r in range(R):
                rows.append((p.to_timestamp(), omcs[i], REGIONS_GH[r], int(outlets[i, r]),
                             vol_pms[i, r], vol_ago[i, r], vol_lpg[i, r],
                             pump[i] * (1 + rng.normal(0, 0.002)), margin[i], int(inc_r[r]),
                             credit_days[i] + rng.normal(0, 1.5)))
        incidents_lag = inc.astype(float)

    raw = pd.DataFrame(rows, columns=[
        "period", "omc", "region", "outlets", "vol_pms", "vol_ago", "vol_lpg",
        "avg_pump_price_pms", "margin_pct", "incidents", "supplier_credit_days"])
    market = pd.DataFrame({"period": periods.to_timestamp(), "brent_usd": brent, "fx_usd_ghs": fx})
    return raw, market


if __name__ == "__main__":
    raw, market = make_synthetic()
    raw.to_csv("data/omc_region_month.csv", index=False)
    market.to_csv("data/market_month.csv", index=False)
    print(raw.shape, market.shape)
