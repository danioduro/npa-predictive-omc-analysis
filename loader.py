"""Load raw NPA returns from CSV/Excel and validate them against the schema."""
import json
import os

import pandas as pd

from .schema import MARKET_COLS, OPTIONAL_COLS, RAW_COLS


def _read(path, sheet=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet or 0)
    return pd.read_csv(path)


def _apply_map(df, mapping):
    """mapping: {"your column name": "schema column name"}"""
    return df.rename(columns={k: v for k, v in (mapping or {}).items() if k in df.columns})


def load_raw(raw_path, market_path=None, map_path="data/column_map.json"):
    """Return (raw, market) DataFrames with standard column names.

    - raw_path may be a .csv, or an .xlsx containing sheets 'omc_region_month'
      and 'market_month' (then market_path can be omitted).
    - map_path is an optional JSON file: {"raw": {...}, "market": {...}}
    """
    mapping = {}
    if map_path and os.path.exists(map_path):
        with open(map_path) as f:
            mapping = json.load(f)

    if raw_path.lower().endswith((".xlsx", ".xlsm", ".xls")):
        raw = _read(raw_path, "omc_region_month")
        market = _read(raw_path, "market_month") if market_path is None else _read(market_path)
    else:
        raw = _read(raw_path)
        market = _read(market_path) if market_path else None

    raw = _apply_map(raw, mapping.get("raw"))
    if market is not None:
        market = _apply_map(market, mapping.get("market"))
    return validate(raw, market)


def validate(raw, market):
    missing = [c for c in RAW_COLS if c not in raw.columns and c not in OPTIONAL_COLS]
    if missing:
        found = list(raw.columns)
        hint = ""
        if "omc" in missing and {"region", "product"}.issubset(found):
            hint = (" This looks like REGIONAL consumption data (region x product) with no OMC breakdown. "
                    "The predictor needs one row per OMC x region x month.")
        raise ValueError(
            f"Your file is missing required columns: {missing}. Columns found: {found}.{hint} "
            "Download the template (templates/NPA_input_template.xlsx), paste your data under the same "
            "headings, or map your headings in data/column_map.json.")
    raw = raw.copy()
    for c in OPTIONAL_COLS:
        if c not in raw.columns:
            raw[c] = float("nan")
    raw["period"] = pd.to_datetime(raw["period"]).dt.to_period("M").dt.to_timestamp()
    raw["omc"] = raw["omc"].astype(str).str.strip()
    raw["region"] = raw["region"].astype(str).str.strip()
    for c in ["outlets", "vol_pms", "vol_ago", "vol_lpg"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0).clip(lower=0)
    dup = raw.duplicated(["period", "omc", "region"]).sum()
    if dup:
        raw = raw.groupby(["period", "omc", "region"], as_index=False).agg(
            {**{c: "sum" for c in ["outlets", "vol_pms", "vol_ago", "vol_lpg", "incidents"]},
             **{c: "mean" for c in ["avg_pump_price_pms", "margin_pct", "supplier_credit_days"]}})

    if market is not None:
        miss_m = [c for c in MARKET_COLS if c not in market.columns]
        if miss_m:
            raise ValueError(f"market_month is missing columns: {miss_m}")
        market = market.copy()
        market["period"] = pd.to_datetime(market["period"]).dt.to_period("M").dt.to_timestamp()
        # Several rows per month (daily/weekly prices, or a month listed twice) -> one monthly average
        for c in ["brent_usd", "fx_usd_ghs"]:
            market[c] = pd.to_numeric(market[c], errors="coerce")
        market = market.groupby("period", as_index=False)[["brent_usd", "fx_usd_ghs"]].mean()
    return raw.sort_values(["period", "omc", "region"]).reset_index(drop=True), market
