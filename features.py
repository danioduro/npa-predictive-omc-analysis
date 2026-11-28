"""Turn raw OMC x region x month returns into a modelling panel (OMC x month)."""
import numpy as np
import pandas as pd

from .schema import HORIZON

# Features fed to the models. Kept explicit so scenarios can recompute them.
FEATURES = [
    "share", "share_lag1", "share_lag3", "share_lag6", "share_lag12",
    "share_mom3", "share_mom12", "share_ago", "share_lpg",
    "vol_yoy", "vol_vs_mkt_3m",
    "outlets", "outlet_growth3", "outlet_growth12", "throughput_per_outlet",
    "region_hhi", "n_regions",
    "price_premium", "price_premium_3m",
    "margin", "margin_chg3", "margin_gap",
    "incident_rate", "incident_rate_3m",
    "credit_days",
    "fx_chg3", "fx_chg12", "brent_chg3", "mkt_hhi",
    "m_sin", "m_cos",
]


def build_panel(raw, market):
    """Return panel with one row per (period, omc): features + raw state columns."""
    d = raw.copy()
    d["vol"] = d["vol_pms"] + d["vol_ago"]            # LPG kept separate (different unit)
    d["w_price"] = d["avg_pump_price_pms"] * d["vol_pms"]
    d["w_margin"] = d["margin_pct"] * d["vol_pms"]
    d["w_credit"] = d["supplier_credit_days"] * d["vol_pms"]

    g = d.groupby(["period", "omc"])
    p = g.agg(vol=("vol", "sum"), vol_pms=("vol_pms", "sum"), vol_ago=("vol_ago", "sum"),
              vol_lpg=("vol_lpg", "sum"), outlets=("outlets", "sum"),
              incidents=("incidents", "sum"), w_price=("w_price", "sum"),
              w_margin=("w_margin", "sum"), w_credit=("w_credit", "sum"),
              n_regions=("outlets", lambda s: int((s > 0).sum()))).reset_index()
    wp = p["vol_pms"].replace(0, np.nan)
    p["price"] = p["w_price"] / wp
    p["margin"] = p["w_margin"] / wp
    p["credit_days"] = p["w_credit"] / wp
    p = p.drop(columns=["w_price", "w_margin", "w_credit"])

    # regional concentration of each OMC's volume
    reg = d.groupby(["period", "omc", "region"])["vol"].sum().reset_index()
    reg["s"] = reg["vol"] / reg.groupby(["period", "omc"])["vol"].transform("sum").replace(0, np.nan)
    hhi = (reg["s"] ** 2).groupby([reg["period"], reg["omc"]]).sum().rename("region_hhi").reset_index()
    p = p.merge(hhi, on=["period", "omc"], how="left")

    # market-level
    tot = p.groupby("period").agg(mkt_vol=("vol", "sum"), mkt_pms=("vol_pms", "sum"),
                                  mkt_ago=("vol_ago", "sum"), mkt_lpg=("vol_lpg", "sum")).reset_index()
    p = p.merge(tot, on="period")
    p["share"] = p["vol"] / p["mkt_vol"]
    p["share_ago"] = p["vol_ago"] / p["mkt_ago"]
    p["share_lpg"] = p["vol_lpg"] / p["mkt_lpg"].replace(0, np.nan)
    mp = p.assign(w=p["price"] * p["vol_pms"]).groupby("period").agg(
        w=("w", "sum"), v=("vol_pms", "sum")).reset_index()
    mp["mkt_price"] = mp["w"] / mp["v"]
    mkt_margin = p.assign(w=p["margin"] * p["vol_pms"]).groupby("period").agg(
        w=("w", "sum"), v=("vol_pms", "sum")).reset_index()
    mkt_margin["mkt_margin"] = mkt_margin["w"] / mkt_margin["v"]
    p = p.merge(mp[["period", "mkt_price"]], on="period").merge(
        mkt_margin[["period", "mkt_margin"]], on="period")
    mh = p.groupby("period")["share"].apply(lambda s: float((s ** 2).sum())).rename("mkt_hhi")
    p = p.merge(mh.reset_index(), on="period")
    if market is not None:
        p = p.merge(market, on="period", how="left")
    else:
        p["brent_usd"] = np.nan
        p["fx_usd_ghs"] = np.nan

    # safety net: exactly one row per OMC per month, whatever the inputs looked like
    p = p.drop_duplicates(["period", "omc"], keep="first")
    p = p.sort_values(["omc", "period"]).reset_index(drop=True)
    p = add_derived(p)
    return p


def _lag(p, col, k):
    return p.groupby("omc")[col].shift(k)


def add_derived(p):
    """Compute all lag/rolling-based features from the raw state columns."""
    g = p.groupby("omc")
    for k in (1, 3, 6, 12):
        p[f"share_lag{k}"] = g["share"].shift(k)
    p["share_mom3"] = p["share"] - p["share_lag3"]
    p["share_mom12"] = p["share"] - p["share_lag12"]
    p["outlets_lag3"] = g["outlets"].shift(3)
    p["outlets_lag12"] = g["outlets"].shift(12)
    p["vol_lag12"] = g["vol"].shift(12)
    p["mkt_vol_lag12"] = p.groupby("omc")["mkt_vol"].shift(12)
    p["outlet_growth3"] = p["outlets"] / p["outlets_lag3"].replace(0, np.nan) - 1
    p["outlet_growth12"] = p["outlets"] / p["outlets_lag12"].replace(0, np.nan) - 1
    p["throughput_per_outlet"] = p["vol"] / p["outlets"].replace(0, np.nan)
    p["vol_yoy"] = p["vol"] / p["vol_lag12"].replace(0, np.nan) - 1
    mkt_yoy = p["mkt_vol"] / p["mkt_vol_lag12"].replace(0, np.nan) - 1
    p["vol_vs_mkt_3m"] = (g["vol"].transform(lambda s: s.rolling(3).sum())
                          / g["mkt_vol"].transform(lambda s: s.rolling(3).sum())) - p["share_lag3"]
    p["price_premium"] = p["price"] / p["mkt_price"] - 1
    p["price_premium_3m"] = p.groupby("omc")["price_premium"].transform(lambda s: s.rolling(3).mean())
    p["margin_3m"] = p.groupby("omc")["margin"].transform(lambda s: s.rolling(3).mean())
    p["margin_chg3"] = p["margin"] - p.groupby("omc")["margin"].shift(3)
    p["margin_gap"] = p["margin"] - p["mkt_margin"]
    p["incident_rate"] = p["incidents"] / p["outlets"].replace(0, np.nan) * 100
    p["incident_rate_3m"] = p.groupby("omc")["incident_rate"].transform(lambda s: s.rolling(3).mean())
    # macro (identical for all OMCs in a month)
    m = p.drop_duplicates("period").sort_values("period")[["period", "brent_usd", "fx_usd_ghs"]].copy()
    m["fx_chg3"] = m["fx_usd_ghs"] / m["fx_usd_ghs"].shift(3) - 1
    m["fx_chg12"] = m["fx_usd_ghs"] / m["fx_usd_ghs"].shift(12) - 1
    m["brent_chg3"] = m["brent_usd"] / m["brent_usd"].shift(3) - 1
    p = p.drop(columns=[c for c in ["fx_chg3", "fx_chg12", "brent_chg3"] if c in p.columns]) \
        .merge(m[["period", "fx_chg3", "fx_chg12", "brent_chg3"]], on="period", how="left")
    mon = p["period"].dt.month
    p["m_sin"] = np.sin(2 * np.pi * mon / 12)
    p["m_cos"] = np.cos(2 * np.pi * mon / 12)
    return p.sort_values(["omc", "period"]).reset_index(drop=True)


def add_targets(p, h=HORIZON):
    """Targets: mean share over t+1..t+h and the relative change vs today."""
    g = p.groupby("omc")["share"]
    fut = sum(g.shift(-k) for k in range(1, h + 1)) / h
    # require all h future months to exist
    ok = pd.concat([g.shift(-k).notna() for k in range(1, h + 1)], axis=1).all(axis=1)
    p = p.copy()
    p["y_share"] = fut.where(ok)
    p["y_delta"] = p["y_share"] - p["share"]
    p["y_rel"] = p["y_share"] / p["share"] - 1
    return p
