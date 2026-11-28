"""NPA Downstream Outlook - interactive dashboard.   Run:  streamlit run app.py"""
import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from npa.engine import run_all
from npa.loader import load_raw, validate
from npa.regions import omc_whitespace
from npa.scenario import LEVER_LABELS
from npa.synth import make_synthetic

st.set_page_config(page_title="NPA Downstream Outlook", page_icon="⛽", layout="wide")

BLUE, ORANGE, GREY, RED, GREEN = "#2a6fbb", "#e8833a", "#9aa5b1", "#c8452c", "#2e8b57"
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1300px}
[data-testid="stMetricValue"]{font-size:1.6rem}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data ----
@st.cache_resource(show_spinner="Running models and backtest…")
def get_results(key, _raw, _market):
    return run_all(_raw, _market)


def _data_key(raw, market):
    """Content hash: any change to the data triggers a fresh model run."""
    h = int(pd.util.hash_pandas_object(raw, index=False).sum() % (2 ** 62))
    m = int(pd.util.hash_pandas_object(market, index=False).sum() % (2 ** 62)) if market is not None else 0
    return f"{h}-{m}"


def load_data():
    st.sidebar.header("Data")
    src = st.sidebar.radio("Source", ["Demo (synthetic)", "Project data folder (data/)", "Upload my data"], index=0)
    if src.startswith("Demo"):
        raw, market = make_synthetic()
        st.sidebar.caption("Fictional OMCs and made-up numbers, for demonstration only. "
                           "Editing files in data/ does NOT change this; use 'Project data folder'.")
        return "demo", raw, market, True
    if src.startswith("Project"):
        base = os.path.dirname(os.path.abspath(__file__))
        rp = os.path.join(base, "data", "omc_region_month.csv")
        mp = os.path.join(base, "data", "market_month.csv")
        cm = os.path.join(base, "data", "column_map.json")
        if st.sidebar.button("Reload files now"):
            st.cache_resource.clear()
            st.rerun()
        if not (os.path.exists(rp) and os.path.exists(mp)):
            st.error("Expected data/omc_region_month.csv and data/market_month.csv next to app.py.")
            st.stop()
        try:
            raw, market = load_raw(rp, mp, cm)
        except Exception as e:  # noqa
            st.error(f"Could not read the data: {e}")
            st.stop()
        st.sidebar.caption("Reads data/omc_region_month.csv and data/market_month.csv. "
                           "Save your changes, then refresh the page (or press Reload).")
        return _data_key(raw, market), raw, market, False
    st.sidebar.caption("Upload one .xlsx with sheets `omc_region_month` and `market_month`, "
                       "or the two CSVs. Column names must match the schema (see README).")
    x = st.sidebar.file_uploader("Excel workbook", type=["xlsx"])
    c1 = st.sidebar.file_uploader("…or omc_region_month.csv", type=["csv"])
    c2 = st.sidebar.file_uploader("…and market_month.csv", type=["csv"])
    try:
        if x is not None:
            raw = pd.read_excel(x, sheet_name="omc_region_month")
            market = pd.read_excel(x, sheet_name="market_month")
        elif c1 is not None and c2 is not None:
            raw, market = pd.read_csv(c1), pd.read_csv(c2)
        else:
            st.info("Upload your data in the sidebar, or switch to the demo.")
            st.stop()
        raw, market = validate(raw, market)
    except Exception as e:  # noqa
        st.error(f"Could not read the data: {e}")
        st.stop()
    return _data_key(raw, market), raw, market, False


key, raw, market, is_demo = load_data()
def pct(x, d=1):
    return f"{x*100:.{d}f}%"


def render_short(R):
    last = R["last_period"]
    w_start = (last + pd.offsets.MonthBegin(1)).strftime("%b %Y")
    w_end = (last + pd.offsets.MonthBegin(3)).strftime("%b %Y")
    st.title("NPA Downstream Outlook")
    st.caption(f"Data through **{last:%b %Y}**  ·  {R['n_months']} months  ·  outlook window **{w_start} – {w_end}**"
               + ("  ·  ⚠️ DEMO DATA: fictional OMCs" if is_demo else ""))
    st.warning(f"**Short-history mode.** Only {R['n_months']} months of data, so this uses simple share trends "
               "and rule-based warnings, not a trained model. Treat everything as indicative. The what-if simulator "
               "and backtest need 12+ months; 30+ is recommended for full forecasts.")
    if R.get("missing_optional"):
        st.info("Not supplied in your data: " + ", ".join(R["missing_optional"]) +
                ". Warnings that rely on these fields are skipped.")
    L, K = R["leader"], R["risk"]
    t1, t2, t3, t4 = st.tabs(["Outlook", "Warning flags", "Regions", "Notes"])
    with t1:
        top = L.iloc[0]
        c = st.columns(3)
        c[0].metric("Most likely leader", top["omc"], f"{top['p_leader']*100:.0f}% probability")
        c[1].metric("Its predicted share", pct(top["pred_share"]), f"{top['change_pp']:+.2f} pp vs now")
        mv = L.reindex(L["change_pp"].abs().sort_values(ascending=False).index).iloc[0]
        c[2].metric("Biggest expected mover", mv["omc"], f"{mv['change_pp']:+.2f} pp")
        d = L.sort_values("pred_share")
        fig = go.Figure()
        fig.add_bar(y=d["omc"], x=d["pred_share"] * 100, orientation="h", marker_color=BLUE, name="Trend forecast",
                    error_x=dict(type="data", symmetric=False, array=(d["p90"] - d["pred_share"]) * 100,
                                 arrayminus=(d["pred_share"] - d["p10"]) * 100, color="#33414f"))
        fig.add_scatter(y=d["omc"], x=d["current_share"] * 100, mode="markers", name="Today",
                        marker=dict(color=ORANGE, size=9, symbol="diamond"))
        fig.update_layout(template="plotly_white", height=520, xaxis_title="Market share (%)",
                          title="Next-quarter share: trend forecast with 80% range", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width='stretch')
        hist = R["share_hist"] * 100
        fh = px.line(hist, template="plotly_white", title="Monthly market share by OMC (%)")
        fh.update_layout(height=420, xaxis_title=None, yaxis_title="%", legend_title=None)
        st.plotly_chart(fh, width='stretch')
        t = L[["omc", "current_share", "pred_share", "p10", "p90", "p_leader", "p_top3"]].copy()
        for col in ["current_share", "pred_share", "p10", "p90", "p_leader", "p_top3"]:
            t[col] = t[col] * 100
        st.dataframe(t.rename(columns={"omc": "OMC", "current_share": "Share now %", "pred_share": "Forecast %",
                                       "p10": "Low (P10)", "p90": "High (P90)", "p_leader": "P(leader) %",
                                       "p_top3": "P(top 3) %"}), hide_index=True, width='stretch',
                     column_config={c_: st.column_config.NumberColumn(format="%.1f") for c_ in
                                    ["Share now %", "Forecast %", "Low (P10)", "High (P90)", "P(leader) %", "P(top 3) %"]})
    with t2:
        st.markdown("**Warning score (0–100)** adds up simple warning signs: falling share, downward trend, "
                    "shrinking outlets, margin below market, high incident rate, long supplier credit. "
                    "It is a **screening score, not a probability**.")
        k = K.copy()
        k["band"] = k["band"].astype(str)
        k["current_share"] *= 100
        st.dataframe(k.rename(columns={"omc": "OMC", "warning_score": "Score", "band": "Band",
                                       "current_share": "Share %", "share_change_pp": "Share Δ over window (pp)",
                                       "reasons": "Why"}),
                     hide_index=True, width='stretch',
                     column_config={"Score": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
                                    "Share %": st.column_config.NumberColumn(format="%.1f"),
                                    "Share Δ over window (pp)": st.column_config.NumberColumn(format="%+.2f")})
    with t3:
        rt = R["regions"]
        d = rt.sort_values("opportunity_score")
        fr = go.Figure(go.Bar(y=d["region"], x=d["opportunity_score"], orientation="h", marker_color=BLUE))
        fr.update_layout(template="plotly_white", height=520, title="Regional opportunity score",
                         xaxis_title="Higher = more demand per outlet (growth terms need 12+ months)")
        st.plotly_chart(fr, width='stretch')
        tt = rt[["region", "outlets", "throughput_per_outlet", "leader", "leader_share", "saturation_flag"]].copy()
        tt["leader_share"] *= 100
        st.dataframe(tt.rename(columns={"region": "Region", "outlets": "Outlets",
                                        "throughput_per_outlet": "Litres / outlet / month", "leader": "Leader",
                                        "leader_share": "Leader share %", "saturation_flag": "Flag"}),
                     hide_index=True, width='stretch')
        ro = R["region_outlook"]
        if len(ro):
            ro = ro.copy()
            ro["p_leader_holds"] *= 100
            st.subheader("Who leads each region next quarter?")
            st.dataframe(ro[["region", "current_leader", "forecast_leader", "runner_up", "gap_pp",
                             "p_leader_holds", "leader_change"]].rename(columns={
                "region": "Region", "current_leader": "Leader now", "forecast_leader": "Forecast leader",
                "runner_up": "Runner-up", "gap_pp": "Gap pp", "p_leader_holds": "Confidence %",
                "leader_change": "Change?"}), hide_index=True, width='stretch')
        sm = R["region_shares"]
        hm2 = px.imshow(sm.loc[rt["region"]] * 100, aspect="auto", color_continuous_scale="Blues",
                        text_auto=".0f", template="plotly_white")
        hm2.update_layout(height=560, title="Market share by region and OMC (%), latest months")
        st.plotly_chart(hm2, width='stretch')
    with t4:
        st.markdown("""
**What this mode does:** projects each OMC's share with a damped trend, estimates uncertainty from its own
month-to-month swings, and flags warning signs with transparent rules.

**What it cannot do yet (needs 12+ months):** the trained forecast model, backtest accuracy, the what-if simulator
and the FX / crude pass-through. Add more months of data to unlock them: the dashboard switches to the full mode
automatically once the data covers 12 months or more.

**Limits:** a trend over a few months can be dominated by seasonality or one-off events. Do not read a
single month's move as a lasting shift.
""")


R = get_results(key, raw, market)
if R.get("mode") == "short":
    render_short(R)
    st.stop()
panel, latest, scen = R["panel"], R["latest"], R["scenario_engine"]
last = R["last_period"]
w_start = (last + pd.offsets.MonthBegin(1)).strftime("%b %Y")
w_end = (last + pd.offsets.MonthBegin(3)).strftime("%b %Y")
omcs = sorted(panel["omc"].unique())

st.title("NPA Downstream Outlook")
st.caption(f"Data through **{last:%b %Y}**  ·  forecast window **{w_start} – {w_end}** (average monthly share)"
           + ("  ·  ⚠️ DEMO DATA: fictional OMCs" if is_demo else ""))

if R.get("short_history"):
    st.warning(f"Short history: only {R['n_months']} months of data. Forecasts, risk scores and what-if effects are "
               "rough and indicative only; 30+ months is recommended. Treat the Model health tab with caution.")
if R.get("missing_optional"):
    st.info("Not supplied in your data: " + ", ".join(R["missing_optional"]) +
            ". The system still runs, but risk scores and scenarios involving these are weaker.")

tabs = st.tabs(["Outlook", "OMC risk", "What-if simulator", "Regions", "Market volumes", "Model health"])


def pct(x, d=1):
    return f"{x*100:.{d}f}%"


# ------------------------------------------------------------- 1 outlook ----
with tabs[0]:
    L = R["leader"]
    top = L.iloc[0]
    n_high = int((R["risk"]["risk_band"] == "High").sum())
    c = st.columns(4)
    c[0].metric("Most likely leader", top["omc"], f"{top['p_leader']*100:.0f}% probability")
    c[1].metric("Predicted share", pct(top["pred_share"]), f"{top['change_pp']:+.2f} pp vs now")
    gap = (L["pred_share"].iloc[0] - L["pred_share"].iloc[1]) * 100
    c[2].metric("Lead over #2", f"{gap:.1f} pp", f"{L['omc'].iloc[1]} runner-up")
    c[3].metric("OMCs at high risk", n_high, f"of {len(L)}")

    d = L.sort_values("pred_share")
    fig = go.Figure()
    fig.add_bar(y=d["omc"], x=d["pred_share"] * 100, orientation="h", marker_color=BLUE, name="Forecast",
                error_x=dict(type="data", symmetric=False, array=(d["p90"] - d["pred_share"]) * 100,
                             arrayminus=(d["pred_share"] - d["p10"]) * 100, color="#33414f"))
    fig.add_scatter(y=d["omc"], x=d["current_share"] * 100, mode="markers", name="Today",
                    marker=dict(color=ORANGE, size=9, symbol="diamond"))
    fig.update_layout(template="plotly_white", height=520, xaxis_title="Market share (%)",
                      title="Next-quarter market share: forecast with 80% range", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width='stretch')

    t = L[["omc", "current_share", "pred_share", "p10", "p90", "p_leader", "p_top3"]].copy()
    for col in ["current_share", "pred_share", "p10", "p90"]:
        t[col] = t[col] * 100
    t["p_leader"] *= 100
    t["p_top3"] *= 100
    st.dataframe(t.rename(columns={"omc": "OMC", "current_share": "Share now (%)", "pred_share": "Forecast (%)",
                                   "p10": "Low (P10)", "p90": "High (P90)", "p_leader": "P(leader) %",
                                   "p_top3": "P(top 3) %"}),
                 hide_index=True, width='stretch',
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                                ["Share now (%)", "Forecast (%)", "Low (P10)", "High (P90)", "P(leader) %", "P(top 3) %"]})
    if top["p_leader"] > 0.99:
        st.info("The leader is a near-certainty because it is far ahead today. The more informative "
                "signals are the movers: check who is gaining and losing share, and the risk tab.")

# ---------------------------------------------------------------- 2 risk ----
with tabs[1]:
    st.markdown(f"**Risk** = modelled probability that an OMC **loses ≥ {R['risk_threshold']*100:.0f}% of its own "
                f"market share** over the next quarter. Drivers show which factor groups push the risk up "
                f"relative to a typical peer.")
    rk = R["risk"].copy()
    show = rk[["omc", "risk_band", "risk_prob", "current_share", "share_mom3_pp", "margin",
               "outlet_growth3_pct", "credit_days", "main_drivers", "flags"]].copy()
    show["risk_prob"] *= 100
    show["current_share"] *= 100
    show["risk_band"] = show["risk_band"].astype(str)
    st.dataframe(show.rename(columns={
        "omc": "OMC", "risk_band": "Band", "risk_prob": "Risk %", "current_share": "Share %",
        "share_mom3_pp": "Share Δ 3m (pp)", "margin": "Margin %", "outlet_growth3_pct": "Outlets Δ 3m %",
        "credit_days": "Credit days", "main_drivers": "Main risk drivers", "flags": "Early-warning flags"}),
        hide_index=True, width='stretch',
        column_config={"Risk %": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
                       "Share %": st.column_config.NumberColumn(format="%.1f"),
                       "Share Δ 3m (pp)": st.column_config.NumberColumn(format="%+.2f"),
                       "Margin %": st.column_config.NumberColumn(format="%.1f"),
                       "Outlets Δ 3m %": st.column_config.NumberColumn(format="%+.1f"),
                       "Credit days": st.column_config.NumberColumn(format="%.0f")})
    st.divider()
    sel = st.selectbox("Drill into an OMC", rk["omc"], key="risk_omc")
    h = panel[panel["omc"] == sel].sort_values("period")
    mk = panel.drop_duplicates("period").set_index("period")["mkt_margin"]
    a, b, c3 = st.columns(3)
    f1 = px.line(h, x="period", y=h["share"] * 100, title="Market share (%)", template="plotly_white")
    f1.update_traces(line_color=BLUE).update_layout(height=280, yaxis_title=None, xaxis_title=None)
    a.plotly_chart(f1, width='stretch')
    f2 = px.line(h, x="period", y="outlets", title="Outlets", template="plotly_white")
    f2.update_traces(line_color=BLUE).update_layout(height=280, yaxis_title=None, xaxis_title=None)
    b.plotly_chart(f2, width='stretch')
    f3 = go.Figure()
    f3.add_scatter(x=h["period"], y=h["margin"], name=sel, line=dict(color=BLUE))
    f3.add_scatter(x=mk.index, y=mk.values, name="Market", line=dict(color=GREY, dash="dot"))
    f3.update_layout(template="plotly_white", height=280, title="Margin (%) vs market",
                     legend=dict(orientation="h", y=-0.2))
    c3.plotly_chart(f3, width='stretch')
    cd = R["risk_contrib"].loc[sel].sort_values()
    f4 = go.Figure(go.Bar(x=cd.values * 100, y=cd.index, orientation="h",
                          marker_color=[RED if v > 0 else GREEN for v in cd.values]))
    f4.update_layout(template="plotly_white", height=330, title=f"What pushes {sel}'s risk up (+) or down (−), pp",
                     xaxis_title="Change in risk probability if this factor group were typical (pp)")
    st.plotly_chart(f4, width='stretch')

# ------------------------------------------------------------ 3 what-if ----
with tabs[2]:
    st.markdown("Shock the market or individual OMCs and see the effect on **next-quarter share, leader "
                "probability and risk**. Responses come from effects *estimated from your own history* "
                "(see “Estimated effects” below), not from a black box.")
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Market-wide")
        fx = st.slider("FX depreciation (cedi vs USD)", -10, 30, 0, 1, format="%d%%") / 100
        br = st.slider("Crude price change", -30, 40, 0, 5, format="%d%%") / 100
        st.subheader("OMC-specific")
        tgt = st.selectbox("OMC", omcs, key="wi_omc")
        o_pct = st.slider("Outlet count", -30, 30, 0, 1, format="%d%%") / 100
        p_pct = st.slider("Pump price vs market", -5.0, 5.0, 0.0, 0.5, format="%.1f%%") / 100
        m_pp = st.slider("Margin (percentage points)", -4.0, 4.0, 0.0, 0.5, format="%.1f pp")
        v_pct = st.slider("Volume disruption (supply issue)", -40, 20, 0, 5, format="%d%%") / 100
        i_pct = st.slider("Incident rate", -50, 200, 0, 10, format="%d%%") / 100
        shocks = {tgt: dict(outlets_pct=o_pct, price_pct=p_pct, margin_pp=m_pp,
                            volume_pct=v_pct, incident_pct=i_pct)}
    with right:
        res = scen.run(shocks, fx_pct=fx, brent_pct=br)
        moved = res.reindex(res["d_share_pp"].abs().sort_values(ascending=False).index)
        no_change = (abs(res["d_share_pp"]).max() < 1e-9)
        if no_change:
            st.info("Move a slider to run a scenario.")
        lead0 = res.sort_values("p_leader_base").iloc[-1]
        lead1 = res.sort_values("p_leader_scen").iloc[-1]
        k = st.columns(3)
        k[0].metric("Most likely leader", lead1["omc"],
                    "unchanged" if lead0["omc"] == lead1["omc"] else f"was {lead0['omc']}")
        k[1].metric(f"{tgt}: share", pct(res.set_index("omc").loc[tgt, "share_scen"]),
                    f"{res.set_index('omc').loc[tgt, 'd_share_pp']:+.2f} pp")
        k[2].metric(f"{tgt}: risk", pct(res.set_index("omc").loc[tgt, "risk_scen"], 0),
                    f"{res.set_index('omc').loc[tgt, 'd_risk_pp']:+.0f} pp", delta_color="inverse")
        d = res.sort_values("d_share_pp")
        fg = go.Figure(go.Bar(y=d["omc"], x=d["d_share_pp"], orientation="h",
                              marker_color=[GREEN if v >= 0 else RED for v in d["d_share_pp"]]))
        fg.update_layout(template="plotly_white", height=420, xaxis_title="Change in forecast share (pp)",
                         title="Who gains and who loses vs baseline")
        st.plotly_chart(fg, width='stretch')
        tb = res[["omc", "share_base", "share_scen", "d_share_pp", "p_leader_base", "p_leader_scen",
                  "risk_base", "risk_scen", "d_risk_pp", "margin_shift_pp"]].copy()
        for c_ in ["share_base", "share_scen", "p_leader_base", "p_leader_scen", "risk_base", "risk_scen"]:
            tb[c_] *= 100
        st.dataframe(tb.rename(columns={
            "omc": "OMC", "share_base": "Share base %", "share_scen": "Share scenario %", "d_share_pp": "Δ share pp",
            "p_leader_base": "P(lead) base %", "p_leader_scen": "P(lead) scen %", "risk_base": "Risk base %",
            "risk_scen": "Risk scen %", "d_risk_pp": "Δ risk pp", "margin_shift_pp": "Margin shift pp"}),
            hide_index=True, width='stretch',
            column_config={c_: st.column_config.NumberColumn(format="%.2f") for c_ in
                           ["Share base %", "Share scenario %", "Δ share pp", "Margin shift pp"]}
            | {c_: st.column_config.NumberColumn(format="%.0f") for c_ in
               ["P(lead) base %", "P(lead) scen %", "Risk base %", "Risk scen %", "Δ risk pp"]})
        st.caption("Shares always sum to 100%, so one OMC's gain is the others' loss. A market-wide shock "
                   "mostly redistributes share according to each OMC's exposure.")

    st.divider()
    st.subheader("Sensitivity: which lever hurts which OMC most?")
    sens = R["sens"]
    pv = sens.pivot(index="omc", columns="lever", values="d_risk_pp")
    shock_lbl = {LEVER_LABELS[k]: v for k, v in
                 {"outlets_pct": "+10%", "price_pct": "+1%", "margin_pp": "−1.5pp", "volume_pct": "−10%",
                  "incident_pct": "+50%"}.items()}
    pv = pv[list(shock_lbl)]
    pv.columns = [f"{c} {shock_lbl[c]}" for c in pv.columns]
    hm = px.imshow(pv, color_continuous_scale="RdBu_r", color_continuous_midpoint=0, aspect="auto",
                   text_auto=".0f", template="plotly_white")
    hm.update_layout(height=470, title="Change in underperformance risk (pp) from a one-off shock to that OMC alone")
    st.plotly_chart(hm, width='stretch')

    st.subheader("Macro scenarios")
    mc = R["macro"]
    sc_sel = st.selectbox("Scenario", mc["scenario"].unique(), index=1)
    mm = mc[mc["scenario"] == sc_sel].sort_values("d_share_pp")
    f5 = go.Figure(go.Bar(y=mm["omc"], x=mm["d_share_pp"], orientation="h",
                          marker_color=[GREEN if v >= 0 else RED for v in mm["d_share_pp"]],
                          customdata=mm[["margin_shift_pp", "d_risk_pp"]],
                          hovertemplate="%{y}<br>Δ share %{x:.2f} pp<br>margin %{customdata[0]:+.1f} pp"
                                        "<br>Δ risk %{customdata[1]:+.0f} pp<extra></extra>"))
    f5.update_layout(template="plotly_white", height=420, xaxis_title="Δ share (pp)",
                     title=f"{sc_sel}: relative winners and losers (evidence: {mm['evidence'].iloc[0]})")
    st.plotly_chart(f5, width='stretch')

    with st.expander("Estimated effects behind these scenarios (from your data)"):
        st.dataframe(R["struct_table"].assign(evidence=R["struct_table"]["evidence"].astype(str)),
                     hide_index=True, width='stretch')
        st.caption("t-stat above ±3 = strong evidence, ±2–3 moderate, below ±2 weak. These are associations in "
                   "historical data with OMC and month effects removed; they are good guides, not proof of "
                   "causation. Treat very large shocks as indicative only.")

# ------------------------------------------------------------- 4 regions ----
with tabs[3]:
    rt = R["regions"]
    a, b = st.columns([3, 2])
    with a:
        d = rt.sort_values("opportunity_score")
        fr = go.Figure(go.Bar(y=d["region"], x=d["opportunity_score"], orientation="h",
                              marker_color=[ORANGE if s == "Under-served" else (GREY if s == "Over-served" else BLUE)
                                            for s in d["saturation_flag"]]))
        fr.update_layout(template="plotly_white", height=520, title="Regional opportunity score",
                         xaxis_title="Higher = demand per outlet and growth outpace new outlets")
        st.plotly_chart(fr, width='stretch')
    with b:
        t = rt[["region", "outlets", "throughput_per_outlet", "volume_growth_yoy", "outlet_growth_yoy",
                "leader", "leader_share", "saturation_flag"]].copy()
        t["volume_growth_yoy"] *= 100
        t["outlet_growth_yoy"] *= 100
        t["leader_share"] *= 100
        st.dataframe(t.rename(columns={
            "region": "Region", "outlets": "Outlets", "throughput_per_outlet": "Litres / outlet / month",
            "volume_growth_yoy": "Vol YoY %", "outlet_growth_yoy": "Outlets YoY %", "leader": "Leader",
            "leader_share": "Leader share %", "saturation_flag": "Flag"}),
            hide_index=True, width='stretch', height=520,
            column_config={"Outlets": st.column_config.NumberColumn(format="%.0f"),
                           "Litres / outlet / month": st.column_config.NumberColumn(format="%.0f"),
                           "Vol YoY %": st.column_config.NumberColumn(format="%+.1f"),
                           "Outlets YoY %": st.column_config.NumberColumn(format="%+.1f"),
                           "Leader share %": st.column_config.NumberColumn(format="%.1f")})
    st.subheader("Who leads each region next quarter?")
    ro = R["region_outlook"].copy()
    ro["p_leader_holds"] *= 100
    st.dataframe(ro.rename(columns={
        "region": "Region", "current_leader": "Leader now", "forecast_leader": "Forecast leader",
        "forecast_share": "Forecast share", "runner_up": "Runner-up", "gap_pp": "Gap pp",
        "p_leader_holds": "Confidence %", "leader_change": "Change?"}),
        hide_index=True, width='stretch',
        column_config={"Forecast share": st.column_config.NumberColumn(format="%.3f"),
                       "Gap pp": st.column_config.NumberColumn(format="%.2f"),
                       "Confidence %": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Regional outlook uses a damped trend of each OMC's regional share; sorted by narrowest lead first.")
    sm = R["region_shares"]
    hm2 = px.imshow(sm.loc[rt["region"]] * 100, aspect="auto", color_continuous_scale="Blues",
                    text_auto=".0f", template="plotly_white")
    hm2.update_layout(height=560, title="Market share by region and OMC (%), last 3 months")
    st.plotly_chart(hm2, width='stretch')
    ws_omc = st.selectbox("Expansion white space for…", omcs, key="ws_omc")
    ws = omc_whitespace(raw, ws_omc)
    ws["omc_share"] *= 100
    ws["omc_national_share"] *= 100
    st.dataframe(ws.rename(columns={
        "region": "Region", "throughput_per_outlet": "Litres / outlet", "opportunity_score": "Region opportunity",
        "omc_share": "OMC share here %", "omc_national_share": "OMC national share %",
        "index_vs_national": "Index vs national", "white_space_score": "White-space score"}),
        hide_index=True, width='stretch')

# ------------------------------------------------------------- 5 market ----
with tabs[4]:
    fc, hist = R["market_fc"], R["market_hist"]
    prod = st.radio("Product", fc["product"].unique(), horizontal=True)
    col = {"Petrol (litres)": "vol_pms", "Diesel (litres)": "vol_ago", "LPG (kg)": "vol_lpg"}[prod]
    f = fc[fc["product"] == prod]
    fm = go.Figure()
    fm.add_scatter(x=hist.index, y=hist[col] / 1e6, name="Actual", line=dict(color=BLUE))
    fm.add_scatter(x=f["period"], y=f["forecast"] / 1e6, name="Forecast", line=dict(color=ORANGE, dash="dash"))
    fm.add_scatter(x=pd.concat([f["period"], f["period"][::-1]]), y=pd.concat([f["p90"], f["p10"][::-1]]) / 1e6,
                   fill="toself", fillcolor="rgba(232,131,58,.18)", line=dict(width=0), name="80% range")
    fm.update_layout(template="plotly_white", height=420, yaxis_title="Million units / month", title=f"{prod}")
    st.plotly_chart(fm, width='stretch')
    st.caption(f"3-month holdout error for this product: {R['market_mape'][prod]*100:.1f}% MAPE. "
               "Trend + seasonality only: it does not know about price or policy changes.")
    hh = panel.drop_duplicates("period").set_index("period")["mkt_hhi"]
    fh = px.line(x=hh.index, y=hh.values, title="Market concentration (HHI of OMC shares)", template="plotly_white")
    fh.update_traces(line_color=BLUE).update_layout(height=300, xaxis_title=None, yaxis_title="HHI")
    st.plotly_chart(fh, width='stretch')

# ----------------------------------------------------------- 6 model ------
with tabs[5]:
    m = R["metrics"]
    c = st.columns(4)
    c[0].metric("Share error (MAE)", f"{m['share_mae_model_pp']:.2f} pp",
                f"{-m['share_mae_improvement_pct']:.0f}% vs 'no change'", delta_color="inverse")
    c[1].metric("Rank correlation", f"{m['rank_corr_mean']:.2f}")
    c[2].metric("Leader hit rate", f"{m['leader_hit_rate_model']*100:.0f}%",
                f"naive {m['leader_hit_rate_naive']*100:.0f}%", delta_color="off")
    c[3].metric("Risk model AUC", f"{m.get('risk_auc', float('nan')):.2f}", f"base rate {m['risk_base_rate']*100:.0f}%",
                delta_color="off")
    oof = R["oof"]
    fs = px.scatter(oof, x=oof["y_share"] * 100, y=oof["pred_share"] * 100, color="omc", template="plotly_white",
                    labels={"x": "Actual next-quarter share (%)", "y": "Predicted (%)"},
                    title="Out-of-sample backtest: predicted vs actual")
    mx = float(oof[["y_share", "pred_share"]].max().max() * 100)
    fs.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(color=GREY, dash="dot"))
    fs.update_layout(height=480)
    st.plotly_chart(fs, width='stretch')
    st.markdown("""
**How to read this.** Every backtest prediction was made using only data available at the time (with a
3-month gap so the target quarter never leaks into training). “No change” = assume each OMC keeps today's share.

**Limitations**
- Statistical forecasts from historical patterns; they cannot anticipate policy shocks, new entrants, mergers,
  licence revocations or supply-chain events that are not in the data.
- Scenario effects are estimated associations (with OMC and month effects removed), not proven causation.
- With few OMCs and months, uncertainty is large. Use the ranges, not just the point estimates.
- Model quality depends on data quality: check outlet counts, price and margin fields are consistent across OMCs.
""")
