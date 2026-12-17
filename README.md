# visualDSproject
The Great Finnish "Mökki" Migration: an interactive dashboard about Finnish summer cottages
(186.868 Visual Data Science, Pihla Tarkkanen, Vincent Skakala).

## Files
- `prepare_data.py`: downloads the data from Statistics Finland once and saves it in `data/`
- `prepare_traffic.py`: downloads road traffic counts (two highways out of Helsinki every hour of 2023-2025,
  and all highway stations around Helsinki in Midsummer week 2025)
  and saves hourly totals in `data/traffic_hourly.csv` and `data/traffic_midsummer.csv`
  (slow: ~4 GB download, run only once)
- `app.py`: the dashboard (Dash + Plotly Express), reads only the files in `data/`
- `data/`: the downloaded data (CSV files and the municipality borders as GeoJSON)
- `assets/world_110m.json`: world outline Plotly needs for maps (kept here so the dashboard works offline)

## Run it
The data is already in `data/`, nothing has to be downloaded.
```
pip install -r requirements.txt
python app.py
```
The dashboard opens in the browser at http://127.0.0.1:8050. Keep the terminal open while using it.

## Download the data again (normally not needed)
Only if `data/` is missing or you want newer numbers:
```
python prepare_data.py      # Statistics Finland data, about 1 minute
python prepare_traffic.py   # road traffic counts, ~4 GB download, several minutes
```

## Build the EXE (for the submission)
```
python -m PyInstaller --onefile --name MokkiDashboard --add-data "data;data" --add-data "assets;assets" --collect-all dash --collect-all plotly app.py
```
The EXE is created in `dist/MokkiDashboard.exe`. Double-clicking it starts the dashboard and opens it
in the browser. Zip it before uploading to TUWEL (TUWEL does not accept EXE files).

## The dashboard
| Chart | Question | Interaction |
|---|---|---|
| Choropleth map of municipalities | Where are the cottages? | zoom (mouse wheel), pan, hover, click = select |
| Vertical stacked histogram by heat source | When were the cottages built? | hover for counts, filter sources, select a municipality |
| Line chart: average floor area by construction period | How big are cottages from each construction period? | Finland vs. selected municipality |
| Line: cottages per region 2005-2025 (2005 = 100) | Which regions are growing? | selected region highlighted |
| Scatter: summer residents per 100 permanent residents (2024) | Rural vs. urban: where are there as many summer residents as residents? | logarithmic population axis, hover, click = select |
| Calendar heatmap: vehicles leaving minus vehicles returning to Helsinki, per weekday and week (average 2023-2025) | When does the migration happen during the year? | road selector, hover |

Filters (top row): year-of-construction range slider, heat-source tick boxes, map measure
(cottages, cottages per 100 residents, or summer residents per 100 residents).
Summer residents = household members of cottage owners living in another municipality
(Statistics Finland estimate, not a count of people actually present).

Construction periods vary in length. From 1921 onward, bar width represents years and height represents the number of cottages in the 2025 stock divided by the years in that period. Bar area represents the count. Hover for exact totals. The line shows mean floor area at each period midpoint. Select ≤1920 alone to see the earliest group. It has no known start year, so it is excluded from the timeline.

The summer-resident chart uses 2024 for both axes. Each dot represents one municipality. Farther right means more permanent residents. Higher means more summer residents per 100 permanent residents. Cottage rates use the 2025 population to match the building stock.
