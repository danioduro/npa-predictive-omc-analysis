"""Run the full analysis and write an Excel report + CSVs to outputs/.

    python run_pipeline.py                          # uses data/*.csv (synthetic demo data)
    python run_pipeline.py --raw my_returns.xlsx    # xlsx with sheets omc_region_month, market_month
    python run_pipeline.py --raw a.csv --market b.csv
"""
import argparse
import json
import os

import pandas as pd

from npa.engine import run_all
from npa.loader import load_raw
from npa.synth import make_synthetic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/omc_region_month.csv")
    ap.add_argument("--market", default="data/market_month.csv")
    ap.add_argument("--map", default="data/column_map.json")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if not os.path.exists(a.raw):
        print("No data file found - generating SYNTHETIC demo data (not real NPA data).")
        raw, market = make_synthetic()
        os.makedirs("data", exist_ok=True)
        raw.to_csv("data/omc_region_month.csv", index=False)
        market.to_csv("data/market_month.csv", index=False)
    else:
        market_path = a.market if (a.market and os.path.exists(a.market)) else None
        raw, market = load_raw(a.raw, market_path, a.map)

    res = run_all(raw, market)
    nxt = (res["last_period"] + pd.offsets.MonthBegin(1)).strftime("%b %Y")
    end = (res["last_period"] + pd.offsets.MonthBegin(3)).strftime("%b %Y")

    path = os.path.join(a.out, "npa_downstream_forecast.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"item": ["Data through", "Forecast window", "Risk definition",
                               "OMCs covered", "Note"],
                      "value": [res["last_period"].strftime("%b %Y"), f"{nxt} - {end} (avg monthly share)",
                                f"Loses >= {res['risk_threshold']*100:.0f}% of its own market share in the window",
                                res["panel"]["omc"].nunique(),
                                "Statistical forecasts with uncertainty - decision support, not certainty."]}
                     ).to_excel(xw, "README", index=False)
        res["leader"].to_excel(xw, "Leader_forecast", index=False)
        res["risk"].drop(columns=["risk_band"]).assign(risk_band=res["risk"]["risk_band"].astype(str)
                                                        ).to_excel(xw, "OMC_risk", index=False)
        res["sens"].to_excel(xw, "Sensitivity_by_lever", index=False)
        res["macro"].to_excel(xw, "Macro_scenarios", index=False)
        res["regions"].to_excel(xw, "Regions", index=False)
        res["region_outlook"].to_excel(xw, "Regional_leaders_outlook", index=False)
        res["market_fc"].to_excel(xw, "Market_volume_forecast", index=False)
        res["struct_table"].assign(evidence=res["struct_table"]["evidence"].astype(str)).to_excel(xw, "Estimated_elasticities", index=False)
        pd.DataFrame([res["metrics"]]).T.rename(columns={0: "value"}).to_excel(xw, "Backtest_metrics")
    res["leader"].to_csv(os.path.join(a.out, "leader_forecast.csv"), index=False)
    res["risk"].to_csv(os.path.join(a.out, "omc_risk.csv"), index=False)
    with open(os.path.join(a.out, "backtest_metrics.json"), "w") as f:
        json.dump({k: float(v) for k, v in res["metrics"].items()}, f, indent=2)

    print(f"Data through {res['last_period']:%b %Y}; forecast window {nxt} - {end}")
    print("\nBacktest:", json.dumps({k: float(v) for k, v in res["metrics"].items()}, indent=1))
    print("\nLeader forecast:\n", res["leader"][["omc", "current_share", "pred_share", "p10", "p90", "p_leader"]]
          .head(6).round(3).to_string(index=False))
    print("\nTop risk:\n", res["risk"][["omc", "risk_prob", "main_drivers", "flags"]].head(5).round(2).to_string(index=False))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
