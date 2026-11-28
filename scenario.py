"""What-if engine: ML baseline forecast  +  estimated structural responses.

Why hybrid?  Gradient-boosted / ridge models are good at forecasting but learn
CORRELATIONS among correlated features (e.g. high price often coincides with
high margin), so their response to a hand-made shock can have the wrong sign.
Scenario responses therefore come from a small, transparent econometric model
estimated on within-OMC changes (OMC and month effects removed):

  (A) Demand:  dlog(share_t)  = a1*d(price premium) + a2*dlog(outlets) + a3*d(incident rate, lagged)
  (B) Footprint: dlog(outlets, next 3m) = c1 * (margin - OMC's usual margin)
  (C) FX/crude pass-through to margin, with heterogeneity by supplier credit days
      margin change(3m) = f1*fx_chg + f2*fx_chg*credit_z + f3*brent_chg

Chain for a shock, e.g. FX +10%:  margin  -> outlets (B) -> share (A).
Every coefficient is reported with a t-stat; each scenario result carries an
"evidence" rating = weakest link in its chain.

Scenario risk: the ML risk model gives the baseline probability that an OMC
loses >= RISK_DROP of its share; a scenario that shifts expected share moves that
probability using a normal approximation with the backtest residual spread.

Levers (per OMC, or "*" for all):  outlets_pct, price_pct, margin_pp, volume_pct, incident_pct
Macro (market-wide):               fx_pct, brent_pct

These are estimated associations in historical data, not guaranteed causal
effects. Large or unprecedented shocks are indicative only.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .models import RISK_DROP, simulate_leader

LEVERS = ["outlets_pct", "price_pct", "margin_pp", "volume_pct", "incident_pct"]
LEVER_LABELS = {
    "outlets_pct": "Outlet count", "price_pct": "Pump price", "margin_pp": "Margin (pp)",
    "volume_pct": "Volume disruption", "incident_pct": "Incident rate",
}
SWEEP = {"outlets_pct": 0.10, "price_pct": 0.01, "margin_pp": -1.5,
         "volume_pct": -0.10, "incident_pct": 0.5}


# ---------------------------------------------------------------------------
def _ols(X, y):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < X.shape[1] + 5:          # too little data to estimate: no effect, zero evidence
        return np.zeros(X.shape[1]), np.full(X.shape[1], np.inf), int(len(y))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtXi = np.linalg.pinv(X.T @ X)
    cov = XtXi @ (X.T * (e ** 2)) @ X @ XtXi          # HC0 robust
    se = np.sqrt(np.diag(cov))
    return beta, se, int(ok.sum())


def _t(b, se):
    return float(b / se) if np.isfinite(se) and se > 0 else 0.0


def _two_way_demean(df, cols):
    """Remove OMC means and month means (OMC + time fixed effects)."""
    out = df.copy()
    for _ in range(2):
        for c in cols:
            out[c] = out[c] - out.groupby("omc")[c].transform("mean")
            out[c] = out[c] - out.groupby("period")[c].transform("mean")
    return out


def fit_structural(panel):
    p = panel.sort_values(["omc", "period"]).copy()
    g = p.groupby("omc")
    p["lS"] = np.log(p["share"].clip(lower=1e-6))
    p["dlS"] = g["lS"].diff()
    p["dprem"] = g["price_premium"].diff()
    p["lO"] = np.log(p["outlets"].clip(lower=1))
    p["dlO"] = g["lO"].diff()
    p["dinc"] = g["incident_rate"].shift(1) - g["incident_rate"].shift(2)
    p["fut_dlO"] = g["lO"].shift(-3) - p["lO"]
    p["margin_dev"] = p["margin"] - g["margin"].transform("mean")

    if p["dinc"].isna().all():            # incidents not supplied
        p["dinc"] = 0.0
    A = p.dropna(subset=["dlS", "dprem", "dlO", "dinc"]).copy()
    A = _two_way_demean(A, ["dlS", "dprem", "dlO", "dinc"])
    bA, seA, nA = _ols(A[["dprem", "dlO", "dinc"]], A["dlS"])

    B = p.dropna(subset=["fut_dlO", "margin_dev"]).copy()
    B = _two_way_demean(B, ["fut_dlO", "margin_dev"])
    bB, seB, nB = _ols(B[["margin_dev"]], B["fut_dlO"])

    d = p.dropna(subset=["margin_chg3", "fx_chg3", "brent_chg3", "credit_days"]).copy()
    if len(d) > 50:
        mu, sd = d["credit_days"].mean(), d["credit_days"].std() or 1.0
        z = (d["credit_days"] - mu) / sd
        X = np.c_[np.ones(len(d)), d["fx_chg3"], d["fx_chg3"] * z, d["brent_chg3"]]
        bC, seC, nC = _ols(X, d["margin_chg3"])
        pt = dict(f1=bC[1], f2=bC[2], f3=bC[3], mu=float(mu), sd=float(sd),
                  t_f1=_t(bC[1], seC[1]), t_f2=_t(bC[2], seC[2]), t_f3=_t(bC[3], seC[3]), n=nC)
    else:
        pt = dict(f1=0, f2=0, f3=0, mu=0, sd=1, t_f1=0, t_f2=0, t_f3=0, n=0)

    coefs = dict(
        a_price=bA[0], a_outlets=bA[1], a_incident=bA[2],
        t_price=_t(bA[0], seA[0]), t_outlets=_t(bA[1], seA[1]), t_incident=_t(bA[2], seA[2]),
        c_margin_outlets=bB[0], t_margin_outlets=_t(bB[0], seB[0]), nA=nA, nB=nB)
    table = pd.DataFrame([
        ("Share response to price premium (per +1.00 premium)", coefs["a_price"], coefs["t_price"]),
        ("Share elasticity to outlet count", coefs["a_outlets"], coefs["t_outlets"]),
        ("Share response to incident rate (per +1 incident/100 outlets)", coefs["a_incident"], coefs["t_incident"]),
        ("Outlet growth (3m) per +1pp margin", coefs["c_margin_outlets"], coefs["t_margin_outlets"]),
        ("Margin change (pp) per +100% FX move, avg credit", pt["f1"], pt["t_f1"]),
        ("  extra per +1 s.d. supplier credit days", pt["f2"], pt["t_f2"]),
        ("Margin change (pp) per +100% crude move", pt["f3"], pt["t_f3"]),
    ], columns=["parameter", "estimate", "t_stat"])
    table["evidence"] = pd.cut(table["t_stat"].abs(), [-1, 2, 3, 1e9], labels=["Weak", "Moderate", "Strong"])
    return coefs, pt, table


def _evidence(tmin):
    return "Strong" if tmin >= 3 else "Moderate" if tmin >= 2 else "Weak"


# ---------------------------------------------------------------------------
class ScenarioEngine:
    def __init__(self, latest, base_shares, base_risk, residuals, coefs, passthrough,
                 sigma_rel, n_sims=4000):
        self.latest = latest.reset_index(drop=True)
        self.omcs = list(self.latest["omc"])
        self.base_shares = base_shares.reindex(self.omcs)
        self.base_risk = pd.Series(base_risk, index=self.omcs)
        self.resid, self.c, self.pt = residuals, coefs, passthrough
        self.sigma = max(sigma_rel, 1e-3)
        self.n_sims = n_sims

    # lever lookup: "*" applies to all OMCs, plus OMC-specific values (additive)
    def _lv(self, shocks, key):
        shocks = shocks or {}
        return np.array([shocks.get("*", {}).get(key, 0.0) + shocks.get(o, {}).get(key, 0.0)
                         for o in self.omcs])

    def delta_log_share(self, shocks=None, fx_pct=0.0, brent_pct=0.0):
        L, c, pt = self.latest, self.c, self.pt
        out_pct, price_pct, marg_pp, vol_pct, inc_pct = (self._lv(shocks, k) for k in LEVERS)

        # (C) macro -> margin
        z = (L["credit_days"].fillna(pt["mu"]).values - pt["mu"]) / pt["sd"]
        marg_pp = marg_pp + (pt["f1"] + pt["f2"] * z) * fx_pct + pt["f3"] * brent_pct

        # (B) margin -> footprint, plus direct outlet shock
        dlO = np.log1p(np.clip(out_pct, -0.95, None)) + c["c_margin_outlets"] * marg_pp

        # price premium change (relative to volume-weighted market price after shock)
        w = L["vol_pms"].values
        p_old = L["price"].values
        p_new = p_old * (1 + price_pct)
        prem_old = p_old / (p_old * w).sum() * w.sum() - 1
        prem_new = p_new / (p_new * w).sum() * w.sum() - 1
        dprem = prem_new - prem_old

        dinc = L["incident_rate"].fillna(0).values * inc_pct
        dl = (c["a_price"] * dprem + c["a_outlets"] * dlO + c["a_incident"] * dinc
              + np.log1p(np.clip(vol_pct, -0.95, None)))
        return pd.Series(dl, index=self.omcs), marg_pp

    def run(self, shocks=None, fx_pct=0.0, brent_pct=0.0):
        dl, marg_pp = self.delta_log_share(shocks, fx_pct, brent_pct)
        raw = self.base_shares * np.exp(dl)
        scen = raw / raw.sum()
        rel = scen / self.base_shares - 1
        z0 = norm.ppf(self.base_risk.clip(0.001, 0.999))
        risk1 = pd.Series(norm.cdf(z0 - rel.values / self.sigma), index=self.omcs)

        sim0 = simulate_leader(self.base_shares, self.resid, n=self.n_sims).set_index("omc")
        sim1 = simulate_leader(scen, self.resid, n=self.n_sims).set_index("omc")
        out = pd.DataFrame({
            "omc": self.omcs,
            "share_base": self.base_shares.values, "share_scen": scen.values,
            "p_leader_base": sim0["p_leader"].reindex(self.omcs).values,
            "p_leader_scen": sim1["p_leader"].reindex(self.omcs).values,
            "risk_base": self.base_risk.values, "risk_scen": risk1.values,
            "margin_shift_pp": marg_pp,
        })
        out["d_share_pp"] = (out["share_scen"] - out["share_base"]) * 100
        out["d_leader_pp"] = (out["p_leader_scen"] - out["p_leader_base"]) * 100
        out["d_risk_pp"] = (out["risk_scen"] - out["risk_base"]) * 100
        return out.sort_values("share_scen", ascending=False).reset_index(drop=True)

    # -- sweeps -------------------------------------------------------------
    def _evidence_for(self, lever=None, macro=None):
        c, pt = self.c, self.pt
        if lever == "outlets_pct":
            t = [abs(c["t_outlets"])]
        elif lever == "price_pct":
            t = [abs(c["t_price"])]
        elif lever == "margin_pp":
            t = [abs(c["t_margin_outlets"]), abs(c["t_outlets"])]
        elif lever == "incident_pct":
            t = [abs(c["t_incident"])]
        elif lever == "volume_pct":
            return "Direct (assumes disruption lasts the quarter)"
        elif macro == "fx":
            t = [abs(pt["t_f1"]), abs(c["t_margin_outlets"]), abs(c["t_outlets"])]
        else:
            t = [abs(pt["t_f3"]), abs(c["t_margin_outlets"]), abs(c["t_outlets"])]
        return _evidence(min(t))

    def sensitivity_table(self, sweep=None):
        sweep = sweep or SWEEP
        rows = []
        for omc in self.omcs:
            for lv, size in sweep.items():
                r = self.run({omc: {lv: size}}).set_index("omc").loc[omc]
                rows.append(dict(omc=omc, lever=LEVER_LABELS[lv], shock=size,
                                 d_share_pp=r["d_share_pp"], d_risk_pp=r["d_risk_pp"],
                                 evidence=self._evidence_for(lever=lv)))
        return pd.DataFrame(rows)

    def macro_table(self):
        rows = []
        for name, kw, tag in [("FX depreciates +5%", dict(fx_pct=0.05), "fx"),
                              ("FX depreciates +10%", dict(fx_pct=0.10), "fx"),
                              ("FX depreciates +20%", dict(fx_pct=0.20), "fx"),
                              ("Crude +15%", dict(brent_pct=0.15), "brent"),
                              ("Crude -15%", dict(brent_pct=-0.15), "brent")]:
            r = self.run(**kw)
            ev = self._evidence_for(macro=tag)
            for _, x in r.iterrows():
                rows.append(dict(scenario=name, omc=x["omc"], margin_shift_pp=x["margin_shift_pp"],
                                 d_share_pp=x["d_share_pp"], d_risk_pp=x["d_risk_pp"],
                                 risk_scen=x["risk_scen"], evidence=ev))
        return pd.DataFrame(rows)
