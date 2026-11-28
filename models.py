"""Share forecasting, leader probabilities and OMC risk scoring.

Design notes
------------
* Share model predicts the CHANGE in market share over the next quarter
  (mean of t+1..t+3 minus today). Blend of ridge (stable, linear) and gradient
  boosting (non-linear). Predicted shares are renormalised to sum to 1.
* Leader probability: Monte-Carlo. Out-of-fold residuals are resampled by whole
  MONTH (so cross-OMC correlation is preserved), added to the forecast, shares
  renormalised, and the leader counted over many draws.
* Risk model: classifier for "this OMC loses >= RISK_DROP of its relative
  share over the next quarter".
* Every model is evaluated out-of-sample with an expanding-window backtest that
  leaves a HORIZON-month gap so no future information leaks into training.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES
from .schema import HORIZON

RISK_DROP = 0.04       # underperformer = loses >=4% of its own share in a quarter
SEVERE_DROP = 0.10


def _ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30.0))


def _gbr(seed=0):
    return GradientBoostingRegressor(n_estimators=250, learning_rate=0.03, max_depth=3,
                                     subsample=0.8, min_samples_leaf=8, random_state=seed)


def _logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.3, max_iter=2000))


def _gbc(seed=0):
    return GradientBoostingClassifier(n_estimators=200, learning_rate=0.04, max_depth=2,
                                      subsample=0.8, min_samples_leaf=10, random_state=seed)


@dataclass
class ShareModel:
    features: list = field(default_factory=lambda: list(FEATURES))
    ridge: object = None
    gbr: object = None
    gbr_imputer: object = None

    def fit(self, df):
        d = df.dropna(subset=["y_delta"])
        X, y = d[self.features], d["y_delta"]
        self.ridge = _ridge().fit(X, y)
        self.gbr_imputer = SimpleImputer(strategy="median").fit(X)
        self.gbr = _gbr().fit(self.gbr_imputer.transform(X), y)
        return self

    def predict_delta(self, X):
        r = self.ridge.predict(X[self.features])
        g = self.gbr.predict(self.gbr_imputer.transform(X[self.features]))
        return 0.5 * r + 0.5 * g

    def predict_share(self, df):
        """df: one row per OMC for ONE month. Returns Series of normalised shares."""
        raw = df["share"].values + self.predict_delta(df)
        raw = np.clip(raw, 1e-4, None)
        return pd.Series(raw / raw.sum(), index=df["omc"].values)


@dataclass
class RiskModel:
    features: list = field(default_factory=lambda: list(FEATURES))
    logit: object = None
    gbc: object = None
    imputer: object = None

    def fit(self, df, thresh=RISK_DROP):
        d = df.dropna(subset=["y_rel"])
        X, y = d[self.features], (d["y_rel"] <= -thresh).astype(int)
        self.logit = _logit().fit(X, y)
        self.imputer = SimpleImputer(strategy="median").fit(X)
        self.gbc = _gbc().fit(self.imputer.transform(X), y)
        return self

    def predict_proba(self, X):
        a = self.logit.predict_proba(X[self.features])[:, 1]
        b = self.gbc.predict_proba(self.imputer.transform(X[self.features]))[:, 1]
        return 0.5 * a + 0.5 * b


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------
def backtest(panel, min_train_months=24, step=HORIZON):
    """Expanding-window, gap-aware backtest. Returns (oof DataFrame, metrics dict)."""
    p = panel.dropna(subset=["y_delta"]).copy()
    periods = sorted(panel["period"].unique())
    pos = {t: i for i, t in enumerate(periods)}
    p["ti"] = p["period"].map(pos)
    last_target_i = p["ti"].max()
    n_months = len(periods)
    # Short histories: shrink the warm-up window and minimum training size so a
    # (rough) backtest can still be produced. Long histories keep strict settings.
    if n_months < 36:
        min_train_months = max(4, n_months // 2 - 1)
        min_rows = 30
    else:
        min_rows = 100
    out = []
    for cut in range(min_train_months, last_target_i, step):
        # train only on rows whose full target window had finished by month `cut`
        train = p[p["ti"] <= cut - HORIZON]
        test = p[(p["ti"] > cut) & (p["ti"] <= cut + step)]
        if len(train) < min_rows or test.empty:
            continue
        sm = ShareModel().fit(train)
        rm = RiskModel().fit(train)
        t = test.copy()
        t["pred_delta"] = sm.predict_delta(t)
        t["pred_share"] = t["share"] + t["pred_delta"]
        t["risk_p"] = rm.predict_proba(t)
        out.append(t)
    if not out:
        raise ValueError(
            f"Not enough history to train and test the models: your data covers {n_months} month(s) "
            f"and {panel['omc'].nunique()} OMC(s). At least 12 months are needed to run (and below ~18 months the forecasts add little over "
            "assuming no change); 30+ months are recommended. Add more months, or check that the 'period' column is read "
            "as dates (one row per OMC, region and month).")
    oof = pd.concat(out).sort_values(["period", "omc"])
    return oof, _metrics(oof)


def _metrics(oof):
    m = {}
    err_model = (oof["pred_share"] - oof["y_share"]).abs().mean()
    err_naive = (oof["share"] - oof["y_share"]).abs().mean()
    m["share_mae_model_pp"] = round(err_model * 100, 3)
    m["share_mae_naive_pp"] = round(err_naive * 100, 3)
    m["share_mae_improvement_pct"] = round((1 - err_model / err_naive) * 100, 1)

    hits, naive_hits, n, rank_corr = 0, 0, 0, []
    for _, g in oof.groupby("period"):
        if g["y_share"].notna().sum() < 3:
            continue
        n += 1
        hits += g.loc[g["pred_share"].idxmax(), "omc"] == g.loc[g["y_share"].idxmax(), "omc"]
        naive_hits += g.loc[g["share"].idxmax(), "omc"] == g.loc[g["y_share"].idxmax(), "omc"]
        rank_corr.append(g["pred_share"].rank().corr(g["y_share"].rank()))
    m["leader_hit_rate_model"] = round(hits / n, 3)
    m["leader_hit_rate_naive"] = round(naive_hits / n, 3)
    m["rank_corr_mean"] = round(float(np.nanmean(rank_corr)), 3)

    y = (oof["y_rel"] <= -RISK_DROP).astype(int)
    m["risk_base_rate"] = round(float(y.mean()), 3)
    if y.nunique() == 2:
        m["risk_auc"] = round(float(roc_auc_score(y, oof["risk_p"])), 3)
    m["n_backtest_rows"] = int(len(oof))
    return m


# --------------------------------------------------------------------------
# Leader probability (Monte-Carlo)
# --------------------------------------------------------------------------
def residual_matrix(oof):
    r = oof.assign(res=oof["y_share"] - oof["pred_share"]).pivot(
        index="period", columns="omc", values="res")
    return r.fillna(0.0)


def simulate_leader(pred_share, residuals, n=5000, seed=1):
    """pred_share: Series(omc->share). Returns DataFrame with leader prob and share P10/P90."""
    rng = np.random.default_rng(seed)
    omcs = list(pred_share.index)
    R = residuals.reindex(columns=omcs).fillna(0.0).values
    idx = rng.integers(0, len(R), n)
    draws = pred_share.values[None, :] + R[idx]
    draws = np.clip(draws, 1e-4, None)
    draws = draws / draws.sum(1, keepdims=True)
    lead = np.bincount(draws.argmax(1), minlength=len(omcs)) / n
    return pd.DataFrame({
        "omc": omcs, "pred_share": pred_share.values,
        "p10": np.percentile(draws, 10, axis=0), "p90": np.percentile(draws, 90, axis=0),
        "p_leader": lead,
        "p_top3": (np.argsort(-draws, axis=1)[:, :3][..., None] == np.arange(len(omcs))).any(1).mean(0),
    }).sort_values(["p_leader", "pred_share"], ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Explanations: which features drive an OMC's risk? (perturbation attribution)
# --------------------------------------------------------------------------
GROUPS = {
    "Share momentum": ["share_mom3", "share_mom12", "vol_vs_mkt_3m", "vol_yoy"],
    "Outlet footprint": ["outlets", "outlet_growth3", "outlet_growth12", "throughput_per_outlet", "n_regions"],
    "Pricing": ["price_premium", "price_premium_3m"],
    "Margin health": ["margin", "margin_chg3", "margin_gap"],
    "Compliance": ["incident_rate", "incident_rate_3m"],
    "Credit exposure": ["credit_days"],
    "Macro (FX/crude)": ["fx_chg3", "fx_chg12", "brent_chg3"],
    "Regional concentration": ["region_hhi"],
}


def risk_drivers(risk_model, latest, top=3):
    """For each OMC: groups whose replacement by the peer median lowers risk the most."""
    base = risk_model.predict_proba(latest)
    med = latest[risk_model.features].median()
    res = {}
    for gname, cols in GROUPS.items():
        cols = [c for c in cols if c in latest.columns]
        alt = latest.copy()
        for c in cols:
            alt[c] = med[c]
        res[gname] = base - risk_model.predict_proba(alt)   # positive = group pushes risk UP
    res = pd.DataFrame(res, index=latest["omc"].values)
    drivers = res.apply(lambda r: ", ".join(
        f"{k} ({v*100:+.0f}pp)" for k, v in r.sort_values(ascending=False).head(top).items() if v > 0.005),
        axis=1)
    return res, drivers
