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

## Run it
```
pip install -r requirements.txt
python prepare_data.py     # only needed if data/ is missing or you want fresh data
python prepare_traffic.py  # only needed if the data/traffic_*.csv files are missing
python app.py            # opens http://127.0.0.1:8050 in the browser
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
| Scatter: residents vs. cottages per 100 residents | Rural vs. urban contrast | hover, click = select |
| Stacked bars: cottages by year of construction and heat source | When were they built? | follows filters and selection |
| Line: average floor area by year of construction | From small cabins to big cottages | Finland vs. selected municipality |
| Line: cottages per region 2005-2025 (2005 = 100) | Which regions are growing? | selected region highlighted |
| Scatter: residents vs. summer residents per 100 residents (2024) | Where does the population double in summer? | hover, click = select |
| Calendar heatmap: cars leaving minus cars returning to Helsinki, per weekday and week (average 2023-2025) | When does the migration happen during the year? | road selector, hover |

Filters (top row): year-of-construction range slider, heat-source tick boxes, map measure
(cottages, cottages per 100 residents, or summer residents per 100 residents).
Summer residents = household members of cottage owners living in another municipality
(Statistics Finland estimate, not a count of people actually present).
