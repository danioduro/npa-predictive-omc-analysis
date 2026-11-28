# NPA Downstream Outlook: predictive system

Forecasts OMC market share, next-quarter leadership odds, underperformance risk, regional
opportunity and what-if scenarios from NPA downstream returns.

> The bundled data is **synthetic** (fictional OMCs). It exists so the system runs and is tested
> today. Replace it with real returns before using any output for decisions.

## Quick start
```
pip install -r requirements.txt
python run_pipeline.py                  # demo data -> outputs/npa_downstream_forecast.xlsx
streamlit run app.py                    # interactive dashboard
python -m pytest -q                     # tests
```

## Using your real data
Provide monthly data at **OMC x region x month** level. One Excel workbook with two sheets, or two CSVs:

| `omc_region_month` | meaning |
|---|---|
| period, omc, region | month, OMC, region |
| outlets | retail outlets in that region |
| vol_pms, vol_ago, vol_lpg | petrol (L), diesel (L), LPG (kg) |
| avg_pump_price_pms | petrol pump price GHS/L |
| margin_pct, incidents, supplier_credit_days | optional but strongly recommended |

| `market_month` | brent_usd, fx_usd_ghs, period |

If your column headings differ, edit `data/column_map.json` (your heading -> schema name); no code changes.
Then: `python run_pipeline.py --raw returns.xlsx` or upload in the dashboard sidebar.
At least ~30 months of history is recommended (24 minimum for the backtest).

## What it predicts
| Question | Method |
|---|---|
| Who leads next quarter? | Ridge + gradient-boosting forecast of each OMC's share change, then Monte-Carlo using out-of-sample residuals -> P(leader), P(top 3), 80% range |
| Who is likely to slip? | Classifier for "loses >= 4% of its own share next quarter", with driver attribution and rule-based early-warning flags |
| What if X changes? | Estimated structural model (see below), applied on top of the ML baseline |
| Where to expand / who leads each region? | Throughput-per-outlet, growth and outlet-growth opportunity score; damped-trend regional leader outlook |
| Market volumes | Trend + seasonality per product with bootstrap intervals |

### Scenario engine
Machine-learning models learn correlations, so their response to a hand-made shock can have the wrong sign
(we saw this in testing). Scenario responses instead use effects estimated from your history with OMC and month
effects removed: price premium -> share, outlets -> share, incidents -> share, margin -> outlet growth, and FX/crude ->
margin (larger for OMCs with longer supplier credit). Each effect has a t-stat and an evidence rating (Weak / Moderate / Strong).

## Honest limits
* Forecasts are statistical, not certain; always read the ranges and the backtest (dashboard -> Model health).
* Scenario effects are associations, not proof of causation; extreme shocks are indicative only.
* Cannot foresee policy changes, new entrants, mergers, licence actions, supply disruptions.
* On the demo data the leader is trivially obvious (one OMC far ahead), so leader hit-rate is uninformative there.
  The share-error improvement vs "no change" and the risk AUC are the better yardsticks.

## Layout
`npa/` (loader, features, models, scenario, regions, market, engine) · `run_pipeline.py` · `app.py` · `tests/`
