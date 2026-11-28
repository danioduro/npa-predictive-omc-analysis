"""Location analytics: regional demand, saturation, opportunity and leadership outlook."""
import numpy as np
import pandas as pd


def _z(s):
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0


def region_table(raw, months=3):
    d = raw.copy()
    d["vol"] = d["vol_pms"] + d["vol_ago"]
    periods = sorted(d["period"].unique())
    recent = periods[-months:]
    prior_yr = periods[-months - 12:-12] if len(periods) >= months + 12 else []

    cur = d[d["period"].isin(recent)]
    r = cur.groupby("region").agg(volume=("vol", "sum"), outlets=("outlets", lambda s: s.sum() / months)).reset_index()
    r["throughput_per_outlet"] = r["volume"] / months / r["outlets"].replace(0, np.nan)
    if len(prior_yr):
        pr = d[d["period"].isin(prior_yr)].groupby("region").agg(
            vol_py=("vol", "sum"), out_py=("outlets", lambda s: s.sum() / months)).reset_index()
        r = r.merge(pr, on="region", how="left")
        r["volume_growth_yoy"] = r["volume"] / r["vol_py"] - 1
        r["outlet_growth_yoy"] = r["outlets"] / r["out_py"] - 1
    else:
        r["volume_growth_yoy"] = np.nan
        r["outlet_growth_yoy"] = np.nan

    sh = cur.groupby(["region", "omc"])["vol"].sum().reset_index()
    sh["share"] = sh["vol"] / sh.groupby("region")["vol"].transform("sum")
    lead = sh.sort_values("share", ascending=False).groupby("region").agg(
        leader=("omc", "first"), leader_share=("share", "first")).reset_index()
    hhi = sh.groupby("region")["share"].apply(lambda s: float((s ** 2).sum())).rename("hhi").reset_index()
    r = r.merge(lead, on="region").merge(hhi, on="region")

    # opportunity: strong demand per outlet + growing demand, with outlets not keeping pace
    r["opportunity_score"] = (_z(r["throughput_per_outlet"]) + _z(r["volume_growth_yoy"].fillna(0))
                              - _z(r["outlet_growth_yoy"].fillna(0)))
    r["saturation_flag"] = np.where(r["throughput_per_outlet"] < r["throughput_per_outlet"].quantile(0.25),
                                    "Over-served", np.where(r["opportunity_score"] > 1, "Under-served", ""))
    return r.sort_values("opportunity_score", ascending=False).reset_index(drop=True)


def regional_share_matrix(raw, months=3):
    d = raw.copy()
    d["vol"] = d["vol_pms"] + d["vol_ago"]
    recent = sorted(d["period"].unique())[-months:]
    cur = d[d["period"].isin(recent)]
    m = cur.pivot_table(index="region", columns="omc", values="vol", aggfunc="sum").fillna(0)
    return m.div(m.sum(axis=1), axis=0)


def regional_outlook(raw, lookback=9, horizon=3, damp=0.6):
    """Damped linear trend of each OMC's share in each region -> next-quarter regional leader."""
    d = raw.copy()
    d["vol"] = d["vol_pms"] + d["vol_ago"]
    periods = sorted(d["period"].unique())[-lookback:]
    lookback = len(periods)
    d = d[d["period"].isin(periods)]
    pv = d.pivot_table(index=["region", "period"], columns="omc", values="vol", aggfunc="sum").fillna(0)
    sh = pv.div(pv.sum(axis=1), axis=0)
    rows = []
    t = np.arange(lookback)
    for region, g in sh.groupby(level=0):
        g = g.droplevel(0).sort_index()
        proj, sig = {}, {}
        for omc in g.columns:
            y = g[omc].values
            slope, icpt = np.polyfit(t, y, 1)
            resid = y - (slope * t + icpt)
            proj[omc] = max(1e-4, y[-3:].mean() + slope * damp * (horizon + 1))
            sig[omc] = resid.std(ddof=2) + 1e-6
        ps = pd.Series(proj)
        ps = ps / ps.sum()
        top = ps.sort_values(ascending=False)
        lead, second = top.index[0], top.index[1]
        gap = top.iloc[0] - top.iloc[1]
        s = np.hypot(sig[lead], sig[second])
        from math import erf, sqrt
        p_hold = 0.5 * (1 + erf(gap / (s * sqrt(2))))
        cur_lead = g.iloc[-3:].mean().idxmax()
        rows.append(dict(region=region, current_leader=cur_lead, forecast_leader=lead,
                         forecast_share=top.iloc[0], runner_up=second, gap_pp=gap * 100,
                         p_leader_holds=p_hold, leader_change=cur_lead != lead))
    return pd.DataFrame(rows).sort_values("gap_pp").reset_index(drop=True)


def omc_whitespace(raw, omc, months=3, top=5):
    """Regions where `omc` is under-indexed vs its national share but demand per outlet is high."""
    rt = region_table(raw, months)
    sm = regional_share_matrix(raw, months)
    d = raw.copy()
    d["vol"] = d["vol_pms"] + d["vol_ago"]
    recent = sorted(d["period"].unique())[-months:]
    nat = d[d["period"].isin(recent)].groupby("omc")["vol"].sum()
    nat = nat / nat.sum()
    out = rt[["region", "throughput_per_outlet", "opportunity_score"]].copy()
    out["omc_share"] = out["region"].map(sm[omc])
    out["omc_national_share"] = nat[omc]
    out["index_vs_national"] = out["omc_share"] / out["omc_national_share"]
    out["white_space_score"] = out["opportunity_score"] - _z(out["index_vs_national"])
    return out.sort_values("white_space_score", ascending=False).head(top).reset_index(drop=True)
