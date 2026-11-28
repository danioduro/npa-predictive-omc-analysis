"""Short-history mode (3 to 11 months of data).

With so little history, a trained model would be unreliable. This mode uses simple,
transparent methods instead:
  * share forecast = latest share + damped linear trend, renormalised
  * uncertainty    = each OMC's own month-to-month share volatility (Monte-Carlo)
  * risk           = rule-based WARNING SCORE (0-100), not a probability
  * regions        = same regional analytics as the full mode
No what-if simulator and no backtest are available in this mode.
"""
import numpy as np
import pandas as pd

from .features import build_panel
from .regions import region_table, regional_outlook, regional_share_matrix

MIN_MONTHS = 3
DAMP = 0.6


def run_short(raw, market, n_sims=5000, seed=1):
    panel = build_panel(raw, market)
    periods = sorted(panel["period"].unique())
    n = len(periods)
    if n < MIN_MONTHS:
        raise ValueError(f"Only {n} month(s) of data found; at least {MIN_MONTHS} are needed even for the "
                         "short-history mode. Check that the 'period' column is read as dates.")
    sh = panel.pivot(index="period", columns="omc", values="share").sort_index().fillna(0.0)
    win = min(n, 6)
    t = np.arange(win)
    last = periods[-1]

    rows = []
    for omc in sh.columns:
        y = sh[omc].values[-win:]
        slope = np.polyfit(t, y, 1)[0]
        base = y[-1]
        pred = max(1e-4, base + DAMP * slope * 2)        # mean of t+1..t+3 is ~2 months ahead
        d = np.diff(sh[omc].values)
        sigma = max(float(np.std(d, ddof=1)) if len(d) > 1 else float(abs(d[0])) if len(d) else 0.002, 1e-4) * np.sqrt(2)
        rows.append((omc, base, pred, sigma, slope))
    f = pd.DataFrame(rows, columns=["omc", "current_share", "pred_raw", "sigma", "slope"])
    f["pred_share"] = f["pred_raw"] / f["pred_raw"].sum()

    rng = np.random.default_rng(seed)
    draws = f["pred_share"].values[None, :] + rng.normal(0, 1, (n_sims, len(f))) * f["sigma"].values[None, :]
    draws = np.clip(draws, 1e-4, None)
    draws = draws / draws.sum(axis=1, keepdims=True)
    f["p10"] = np.percentile(draws, 10, axis=0)
    f["p90"] = np.percentile(draws, 90, axis=0)
    f["p_leader"] = np.bincount(draws.argmax(1), minlength=len(f)) / n_sims
    f["p_top3"] = (np.argsort(-draws, axis=1)[:, :3][..., None] == np.arange(len(f))).any(1).mean(0)
    f["change_pp"] = (f["pred_share"] - f["current_share"]) * 100
    leader = f.sort_values(["p_leader", "pred_share"], ascending=False).reset_index(drop=True)

    # ---- rule-based warning score -----------------------------------------
    cur = panel[panel["period"] == last].set_index("omc")
    first = panel[panel["period"] == periods[-win]].set_index("omc")
    mm = panel.groupby("period").apply(lambda d: d["incident_rate"].median(), include_groups=False)
    inc_med = float(mm.iloc[-3:].mean()) if mm.notna().any() else np.nan
    risk = []
    for omc in sh.columns:
        score, why = 0.0, []
        s0, s1 = sh[omc].values[-win], sh[omc].values[-1]
        rel = (s1 / s0 - 1) if s0 > 0 else 0.0
        if rel < 0:
            pts = min(-rel * 200, 40)
            score += pts
            why.append(f"share {rel*100:+.1f}% over {win} months")
        slope_rel = float(np.polyfit(t, sh[omc].values[-win:], 1)[0] / max(np.mean(sh[omc].values[-win:]), 1e-9))
        if slope_rel < 0:
            score += min(-slope_rel * 400, 20)
            why.append("downward monthly trend")
        o0, o1 = first["outlets"].get(omc, np.nan), cur["outlets"].get(omc, np.nan)
        if pd.notna(o0) and pd.notna(o1) and o0 > 0 and o1 < o0:
            score += min((1 - o1 / o0) * 200, 15)
            why.append(f"outlets {(o1/o0-1)*100:+.1f}%")
        gap = cur["margin_gap"].get(omc, np.nan)
        if pd.notna(gap) and gap < 0:
            score += min(-gap * 8, 15)
            why.append(f"margin {gap:.1f}pp below market")
        ir = cur["incident_rate"].get(omc, np.nan)
        if pd.notna(ir) and pd.notna(inc_med) and inc_med > 0 and ir > 1.5 * inc_med:
            score += 10
            why.append("incident rate well above peers")
        cd = cur["credit_days"].get(omc, np.nan)
        if pd.notna(cd) and cd >= cur["credit_days"].quantile(0.75):
            score += 5
            why.append("long supplier credit")
        risk.append((omc, min(score, 100.0), "; ".join(why) if why else "no warning signs",
                     s1, (s1 - s0) * 100))
    risk = pd.DataFrame(risk, columns=["omc", "warning_score", "reasons", "current_share", "share_change_pp"])
    risk["band"] = pd.cut(risk["warning_score"], [-1, 20, 40, 101], labels=["Low", "Elevated", "High"])
    risk = risk.sort_values("warning_score", ascending=False).reset_index(drop=True)

    out = dict(mode="short", panel=panel, last_period=last, n_months=n, leader=leader, risk=risk,
               share_hist=sh, regions=region_table(raw), region_shares=regional_share_matrix(raw),
               missing_optional=[c for c in ("margin_pct", "incidents", "supplier_credit_days") if raw[c].isna().all()])
    try:
        out["region_outlook"] = regional_outlook(raw, lookback=min(9, n))
    except Exception:  # noqa
        out["region_outlook"] = pd.DataFrame()
    return out
