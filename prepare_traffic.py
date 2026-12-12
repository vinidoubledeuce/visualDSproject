"""
Downloads road traffic counts ONCE and saves small tables in data/.
Run it with:  python prepare_traffic.py   (takes several minutes, downloads ~4 GB)

Why traffic? There is no open data on how many people are really in a municipality
in summer (people stay registered at home). But cars leaving Helsinki on Friday and
coming back on Sunday show the cottage trips directly.

Source: Fintraffic / Digitraffic open data (CC BY 4.0), automatic traffic counting
stations (TMS / "LAM"). Each raw file = one station, one day, one line per vehicle.

Output:
  data/traffic_hourly.csv     2 highways, every hour of 2023-2025
  data/traffic_midsummer.csv  all highway stations around Helsinki, every hour of
                              Midsummer week 2025
"""
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import requests

API = "https://tie.digitraffic.fi/api/tms/v1/"
RAW_URL = API + "history/raw/lamraw_{station}_{yy}_{day}.csv"
HEADERS = {"Digitraffic-User": "student-dashboard", "Accept-Encoding": "gzip"}

# For all stations used here: direction 1 = away from Helsinki,
# direction 2 = towards Helsinki (checked in the station information of the API).


def count_one_day(station, day):
    """Download one raw file and count the vehicles per hour and direction.
    Returns 24 rows (one per hour): date, hour, leaving, returning."""
    url = RAW_URL.format(station=station, yy=day.year % 100, day=day.timetuple().tm_yday)
    answer = requests.get(url, headers=HEADERS)
    if answer.status_code != 200 or not answer.text:
        return []  # no data for this day (station broken etc.)

    leaving = [0] * 24    # one counter per hour of the day
    returning = [0] * 24
    for row in csv.reader(io.StringIO(answer.text), delimiter=";"):
        # columns: 3 = hour, 9 = direction, 12 = faulty measurement (1 = yes)
        if len(row) < 13 or row[12] != "0":
            continue
        hour = int(row[3])
        if row[9] == "1":
            leaving[hour] += 1
        elif row[9] == "2":
            returning[hour] += 1
    return [{"date": day, "hour": h, "leaving": leaving[h], "returning": returning[h]}
            for h in range(24)]


def download(jobs):
    """jobs = list of (extra columns, station, day). Downloads 16 files at the same
    time, otherwise this would take half an hour."""
    def run(job):
        extra, station, day = job
        return [{**extra, **row} for row in count_one_day(station, day)]

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(run, jobs))
    return pd.DataFrame([row for rows in results for row in rows])


def days_between(first, last):
    days = []
    while first <= last:
        days.append(first)
        first += timedelta(days=1)
    return days


# ---------------------------------------------------------------------------
# 1) Two highways, every hour of 2023-2025
# ---------------------------------------------------------------------------
ROADS = {
    "Highway 4 to Lahti / Lakeland": 110,     # vt4 Mäntsälä
    "Highway 1 to Turku / archipelago": 192,  # vt1 Veikkola
}
jobs = [({"road": road}, station, day)
        for road, station in ROADS.items()
        for day in days_between(date(2023, 1, 1), date(2025, 12, 31))]
print(f"1) Downloading {len(jobs)} files ...")
hourly = download(jobs)
hourly.to_csv("data/traffic_hourly.csv", index=False)
print(f"   saved {len(hourly)} rows")

# ---------------------------------------------------------------------------
# 2) All highway stations around Helsinki, Midsummer week 2025
#    (Wednesday 18 June - Monday 23 June, Midsummer Eve = Friday 20 June)
# ---------------------------------------------------------------------------
stations = requests.get(API + "stations", headers=HEADERS).json()["features"]
chosen = []
for s in stations:
    name = s["properties"]["name"]           # e.g. 'vt4_Mäntsälä_Hakkari'
    number = s["properties"]["tmsNumber"]
    lon, lat = s["geometry"]["coordinates"][:2]
    road = name.split("_")[0]                # 'vt4' = valtatie (highway) 4
    near_helsinki = 23.9 < lon < 26.4 and 60.15 < lat < 60.8
    # numbers >= 2000 are extra city stations inside Espoo, not needed
    if road in ("vt1", "vt2", "vt3", "vt4", "vt6", "vt7") and near_helsinki and number < 2000:
        chosen.append({"station": number, "name": name, "road": road, "lat": lat, "lon": lon})

jobs = [(s, s["station"], day)
        for s in chosen
        for day in days_between(date(2025, 6, 18), date(2025, 6, 23))]
print(f"2) Downloading {len(jobs)} files for {len(chosen)} stations ...")
midsummer = download(jobs)
midsummer.to_csv("data/traffic_midsummer.csv", index=False)
print(f"   saved {len(midsummer)} rows")
