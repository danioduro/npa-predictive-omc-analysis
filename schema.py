"""Data schema the system expects, plus the column-mapping helper.

Two tables are needed (monthly frequency). Your real NPA returns can be mapped
onto these with data/column_map.json (see README) - no code changes needed.

omc_region_month  (one row per OMC x region x month)
    period              month, e.g. 2026-09 or 2026-09-01
    omc                 OMC name
    region              region name
    outlets             number of retail outlets operated in that region
    vol_pms             petrol volume sold (litres)
    vol_ago             diesel volume sold (litres)
    vol_lpg             LPG volume sold (kg)
    avg_pump_price_pms  average petrol pump price (GHS/litre)
    margin_pct          OMC margin as % of pump price (0-100 scale)
    incidents           compliance incidents (short-delivery, quality, licence breaches)
    supplier_credit_days average days of credit owed to suppliers / BDCs

market_month  (one row per month)
    period, brent_usd, fx_usd_ghs
"""

RAW_COLS = [
    "period", "omc", "region", "outlets", "vol_pms", "vol_ago", "vol_lpg",
    "avg_pump_price_pms", "margin_pct", "incidents", "supplier_credit_days",
]
MARKET_COLS = ["period", "brent_usd", "fx_usd_ghs"]

# Optional columns: the system works without them (features are skipped).
OPTIONAL_COLS = ["supplier_credit_days", "incidents", "margin_pct"]

HORIZON = 3  # months ahead; "next quarter" = mean of months t+1..t+3

REGIONS_GH = [
    "Greater Accra", "Ashanti", "Western", "Western North", "Central", "Eastern",
    "Volta", "Oti", "Northern", "Savannah", "North East", "Upper East",
    "Upper West", "Bono", "Bono East", "Ahafo",
]

PRODUCTS = {"vol_pms": "Petrol", "vol_ago": "Diesel", "vol_lpg": "LPG"}
