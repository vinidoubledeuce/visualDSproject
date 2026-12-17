"""
Downloads the data for the dashboard ONCE and saves it into the data/ folder.
Run it with:  python prepare_data.py
The dashboard (app.py) only reads the files this script creates.

Sources:
  - Statistics Finland (PxWeb API), table 15er: buildings by municipality,
    year of construction and heat source (2025)
  - Statistics Finland, table 15f7: buildings by region, 2005-2025
  - Statistics Finland, table 11ra: population by municipality (2024 and 2025)
  - Statistics Finland geoserver: municipality and region borders
    (based on National Land Survey of Finland data)
"""
import json
import os

import pandas as pd
import requests
from shapely.geometry import shape

PXWEB = "https://pxdata.stat.fi/PxWeb/api/v1/en/"  # + database/folder/table
GEOSERVER = "https://geo.stat.fi/geoserver/wfs"
COTTAGE = "02"  # "02 Free-time residential buildings" = the mökki

os.makedirs("data", exist_ok=True)


def get_table(table, selection):
    """Ask the PxWeb API for a table and return it as a pandas DataFrame.

    selection is a dict {variable code: list of value codes}.
    The answer has one column per variable (as text, e.g. 'Akaa')
    plus one column per variable with the code (e.g. 'KU020').
    """
    url = PXWEB + table
    meta = requests.get(url).json()

    query = {"query": [], "response": {"format": "json"}}
    for code, values in selection.items():
        query["query"].append(
            {"code": code, "selection": {"filter": "item", "values": values}}
        )
    answer = requests.post(url, json=query).json()

    # 'columns' tells us the order of the keys and values in each data row
    key_columns = [c["code"] for c in answer["columns"] if c["type"] != "c"]
    value_columns = [c["code"] for c in answer["columns"] if c["type"] == "c"]

    rows = []
    for item in answer["data"]:
        row = dict(zip(key_columns, item["key"]))
        row.update(zip(value_columns, item["values"]))
        rows.append(row)
    df = pd.DataFrame(rows)

    # translate codes to readable text using the metadata
    for variable in meta["variables"]:
        code = variable["code"]
        if code in key_columns:
            to_text = dict(zip(variable["values"], variable["valueTexts"]))
            df[code + "_code"] = df[code]
            df[code] = df[code].map(to_text)

    # numbers come as text; '.' or '..' means missing -> 0
    for column in value_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)
    return df


def get_codes(table, variable_code):
    """Return all value codes of one variable of a table."""
    meta = requests.get(PXWEB + table).json()
    for variable in meta["variables"]:
        if variable["code"] == variable_code:
            return variable["values"]


def get_borders(layer):
    """Download polygons from the Statistics Finland geoserver as GeoJSON."""
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeName": "tilastointialueet:" + layer,
        "outputFormat": "json",
        "srsName": "EPSG:4326",  # longitude / latitude
    }
    return requests.get(GEOSERVER, params=params).json()


# ---------------------------------------------------------------------------
# 1) Map borders + which region (maakunta) each municipality belongs to
# ---------------------------------------------------------------------------
print("Downloading borders ...")
municipalities = get_borders("kunta4500k")
regions = get_borders("maakunta4500k")

region_shapes = [(shape(f["geometry"]), f["properties"]["name"]) for f in regions["features"]]

region_of = {}  # municipality code (e.g. '020') -> region name
for feature in municipalities["features"]:
    point = shape(feature["geometry"]).representative_point()
    for region_shape, region_name in region_shapes:
        if region_shape.contains(point):
            region_of[feature["properties"]["kunta"]] = region_name

with open("data/municipalities.geojson", "w", encoding="utf-8") as f:
    json.dump(municipalities, f)

# ---------------------------------------------------------------------------
# 2) Cottages per municipality, year of construction and heat source
# ---------------------------------------------------------------------------
print("Downloading cottages per municipality ...")
area_codes = [c for c in get_codes("StatFin/raku/15er.px", "alue_23_20260101") if c.startswith("KU")]
year_codes = get_codes("StatFin/raku/15er.px", "rak_valm_v_10_20210101")
heat_codes = get_codes("StatFin/raku/15er.px", "polttoaineet_12_20260101")

cottages = get_table(
    "StatFin/raku/15er.px",
    {
        "alue_23_20260101": area_codes,
        "rakennus_6_20180101": [COTTAGE],
        "timeperiod_y": ["2025"],
        "rak_valm_v_10_20210101": [c for c in year_codes if c != "SSS"],  # no total
        "polttoaineet_12_20260101": [c for c in heat_codes if c != "SSS"],  # no total
        "contentscode": ["rakennus_lkm", "kerrosala_rakennus"],
    },
)
cottages = pd.DataFrame(
    {
        "code": cottages["alue_23_20260101_code"].str[2:],  # 'KU020' -> '020'
        "municipality": cottages["alue_23_20260101"],
        "built": cottages["rak_valm_v_10_20210101"].str.strip(),
        "heat": cottages["polttoaineet_12_20260101"],
        "buildings": cottages["rakennus_lkm"],
        "floor_area": cottages["kerrosala_rakennus"],
    }
)
cottages["region"] = cottages["code"].map(region_of)
cottages = cottages[cottages["buildings"] > 0]

# 7 heat sources are too many colours for a chart -> group them into 4
heat_groups = {
    "Wood, peat": "Wood / peat",
    "Electricity": "Electricity",
    "Oil, gas": "Oil, gas, ground, district",
    "Ground heat": "Oil, gas, ground, district",
    "Long-distance or regional heating": "Oil, gas, ground, district",
    "Coal, coke": "Oil, gas, ground, district",
    "Other or unknown": "Other or unknown",
}
cottages["heat"] = cottages["heat"].map(heat_groups)

# shorter names for the construction periods (they are used as axis labels)
period_names = {
    "- 1920": "-1920", "1921 - 1939": "1921-39", "1940 - 1959": "1940-59",
    "1960 - 1969": "1960s", "1970 - 1979": "1970s", "1980 - 1989": "1980s",
    "1990 - 1999": "1990s", "2000 - 2009": "2000s", "2010 - 2019": "2010s",
    "2020 -": "2020-25", "Unknown": "Unknown",
}
cottages["built"] = cottages["built"].map(period_names)
cottages = cottages.groupby(
    ["code", "municipality", "region", "built", "heat"], as_index=False
)[["buildings", "floor_area"]].sum()
cottages.to_csv("data/cottages.csv", index=False)

# ---------------------------------------------------------------------------
# 3) Permanent population for summer estimates (2024) and cottage stock (2025)
# ---------------------------------------------------------------------------
print("Downloading population ...")
population = get_table(
    "StatFin/vaerak/11ra.px",
    {
        "alue_23_20260101": area_codes,
        "contentscode": ["vaerak-vaesto"],
        "timeperiod_y": ["2024", "2025"],
    },
)
population["code"] = population["alue_23_20260101_code"].str[2:]
population = population.pivot(index="code", columns="timeperiod_y", values="vaerak-vaesto")
population = population.rename(columns={"2025": "population", "2024": "population_2024"})
population = population.reindex([code[2:] for code in area_codes]).reset_index()
population = population[["code", "population", "population_2024"]]
population.to_csv("data/population.csv", index=False)

# ---------------------------------------------------------------------------
# 4) Cottages per region, 2005-2025
# ---------------------------------------------------------------------------
print("Downloading cottages per region over time ...")
region_codes = [c for c in get_codes("StatFin/raku/15f7.px", "alue_23_20260101") if c.startswith("MK")]
years = get_codes("StatFin/raku/15f7.px", "timeperiod_y")
over_time = get_table(
    "StatFin/raku/15f7.px",
    {
        "alue_23_20260101": region_codes,
        "rakennus_6_20180101": [COTTAGE],
        "polttoaineet_12_20260101": ["SSS"],
        "timeperiod_y": years,
        "contentscode": ["rakennus_lkm"],
    },
)
over_time = pd.DataFrame(
    {
        "region": over_time["alue_23_20260101"].str[5:],  # 'MK01 Uusimaa' -> 'Uusimaa'
        "year": over_time["timeperiod_y"].astype(int),
        "buildings": over_time["rakennus_lkm"],
    }
)
over_time.to_csv("data/regions_over_time.csv", index=False)

# ---------------------------------------------------------------------------
# 5) Summer residents per municipality (2024 = latest year with data)
#    Table 142h (municipal key figures). "Summer residents" = all people in the
#    households of cottage owners who live in ANOTHER municipality. It is an
#    estimate from the owner register, not a count of people present in July.
# ---------------------------------------------------------------------------
print("Downloading summer residents ...")
summer = get_table(
    "Kuntien_avainluvut/2026/142h_al2026.px",
    {
        "alue_23_20260101": area_codes,
        "contentscode": ["M47", "M48", "M29"],
        "timeperiod_y": ["2024"],
    },
)
summer = pd.DataFrame(
    {
        "code": summer["alue_23_20260101_code"].str[2:],
        "summer_residents": summer["M47"],  # number of summer residents
        "summer_per_100": summer["M48"],    # summer residents per 100 residents
        "owned_by_outsiders": summer["M29"],  # % of cottages owned by people from elsewhere
    }
)
summer.to_csv("data/summer_residents.csv", index=False)

print("Done. Files are in the data/ folder.")
