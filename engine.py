"""One call that runs everything. Used by both run_pipeline.py and the dashboard."""
import pandas as pd

from .features import FEATURES, add_targets, build_panel
from .market import early_warnings, forecast_market
from .models import (RISK_DROP, RiskModel, ShareModel, backtest, residual_matrix,
                     risk_drivers, simulate_leader)
from .regions import region_table, regional_outlook, regional_share_matrix
from .scenario import ScenarioEngine, fit_structural
from .short import run_short

MIN_FULL_MONTHS = 12


def run_all(raw, market, n_sims=5000):
    panel = add_targets(build_panel(raw, market))
    n_months = int(panel["period"].nunique())
    if n_months < MIN_FULL_MONTHS:
        return run_short(raw, market, n_sims=n_sims)
    oof, metrics = backtest(panel)
    resid = residual_matrix(oof)

    train = panel.dropna(subset=["y_delta"])
    sm = ShareModel().fit(train)
    rm = RiskModel().fit(train)

    last_period = panel["period"].max()
    latest = panel[panel["period"] == last_period].sort_values("omc").reset_index(drop=True)

    shares = sm.predict_share(latest)
    leader = simulate_leader(shares, resid, n=n_sims)
    latest_view = latest.set_index("omc")
    leader["current_share"] = leader["omc"].map(latest_view["share"])
    leader["change_pp"] = (leader["pred_share"] - leader["current_share"]) * 100

    risk = pd.DataFrame({"omc": latest["omc"], "risk_prob": rm.predict_proba(latest)})
    contrib, drivers = risk_drivers(rm, latest)
    risk["main_drivers"] = risk["omc"].map(drivers)
    risk["current_share"] = risk["omc"].map(latest_view["share"])
    risk["share_mom3_pp"] = risk["omc"].map(latest_view["share_mom3"]) * 100
    risk["margin"] = risk["omc"].map(latest_view["margin"])
    risk["outlet_growth3_pct"] = risk["omc"].map(latest_view["outlet_growth3"]) * 100
    risk["credit_days"] = risk["omc"].map(latest_view["credit_days"])
    warn = early_warnings(panel)
    risk = risk.merge(warn, on="omc", how="left").sort_values("risk_prob", ascending=False).reset_index(drop=True)
    risk["risk_band"] = pd.cut(risk["risk_prob"], [-1, 0.15, 0.35, 2], labels=["Low", "Elevated", "High"])

    coefs, pt, struct_table = fit_structural(panel)
    sigma_rel = float(((oof["y_rel"] - oof["pred_delta"] / oof["share"]).dropna()).std())
    scen = ScenarioEngine(latest, shares, risk.set_index("omc")["risk_prob"].reindex(latest["omc"]).values,
                          resid, coefs, pt, sigma_rel)
    sens = scen.sensitivity_table()
    macro = scen.macro_table()
    mkt_fc, mkt_mape, mkt_hist = forecast_market(raw)

    return dict(
        panel=panel, latest=latest, last_period=last_period, oof=oof, metrics=metrics,
        resid=resid, share_model=sm, risk_model=rm, leader=leader, risk=risk,
        risk_contrib=contrib, sens=sens, macro=macro, passthrough=pt, scenario_engine=scen,
        struct_table=struct_table, struct_coefs=coefs,
        regions=region_table(raw), region_shares=regional_share_matrix(raw),
        region_outlook=regional_outlook(raw), market_fc=mkt_fc, market_mape=mkt_mape,
        market_hist=mkt_hist, risk_threshold=RISK_DROP,
        n_months=n_months, short_history=n_months < 30,
        missing_optional=[c for c in ('margin_pct', 'incidents', 'supplier_credit_days') if raw[c].isna().all()],
    )
