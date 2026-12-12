"""
The Great Finnish "Mökki" Migration - interactive dashboard.

Run it with:  python app.py
It opens the dashboard in the browser (http://127.0.0.1:8050).
The data in data/ is created by prepare_data.py.
"""
import json
import os
import sys
import webbrowser
from threading import Timer

import numpy as np
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, State, callback, ctx, dcc, html

# ---------------------------------------------------------------------------
# Load the data
# ---------------------------------------------------------------------------
# When the app runs as an EXE, PyInstaller unpacks the files into a temporary
# folder whose path is stored in sys._MEIPASS. Otherwise we use this folder.
BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def data_file(name):
    return os.path.join(BASE, "data", name)


cottages = pd.read_csv(data_file("cottages.csv"), dtype={"code": str})
population = pd.read_csv(data_file("population.csv"), dtype={"code": str})
over_time = pd.read_csv(data_file("regions_over_time.csv"))
summer = pd.read_csv(data_file("summer_residents.csv"), dtype={"code": str})
with open(data_file("municipalities.geojson"), encoding="utf-8") as f:
    geojson = json.load(f)

# one row per municipality: code, name, region, population, summer residents
municipalities = cottages[["code", "municipality", "region"]].drop_duplicates()
municipalities = municipalities.merge(population, on="code")
municipalities = municipalities.merge(summer, on="code", how="left")

# road traffic per hour on two highways, 2023-2025 (made by prepare_traffic.py)
hourly = pd.read_csv(data_file("traffic_hourly.csv"), parse_dates=["date"])
daily = hourly.groupby(["road", "date"], as_index=False)[["leaving", "returning"]].sum()
# days with (almost) no cars = counting station was broken -> leave them out
daily = daily[(daily["leaving"] > 1000) & (daily["returning"] > 1000)]
daily["net"] = daily["leaving"] - daily["returning"]
hourly = hourly.merge(daily[["road", "date"]], on=["road", "date"])  # only good days
hourly["weekday"] = hourly["date"].dt.dayofweek  # 0 = Monday ... 6 = Sunday

# calendar: average of 2023, 2024 and 2025 for every road, week and weekday
traffic = daily.copy()
traffic["week"] = traffic["date"].dt.isocalendar().week  # week of the year, 1-53
traffic["weekday"] = traffic["date"].dt.dayofweek
traffic = traffic.groupby(["road", "week", "weekday"], as_index=False)[
    ["leaving", "returning"]].mean()
# net flow: positive = more cars leaving Helsinki, negative = more cars coming back
traffic["net"] = traffic["leaving"] - traffic["returning"]
ROADS = list(traffic["road"].unique())
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# all highway counting stations around Helsinki, every hour of Midsummer week 2025
mid = pd.read_csv(data_file("traffic_midsummer.csv"), parse_dates=["date"])
mid["highway"] = mid["road"].str.replace("vt", "Highway ")
mid["total"] = mid["leaving"] + mid["returning"]
# a few stations count only one direction (broken) -> keep stations where both
# directions have at least 20 % of the cars over the whole week
week_share = mid.groupby("station")["leaving"].sum() / mid.groupby("station")["total"].sum()
mid = mid[mid["station"].isin(week_share[week_share.between(0.2, 0.8)].index)]
mid["datetime"] = mid["date"] + pd.to_timedelta(mid["hour"], unit="h")
# distance from the centre of Helsinki: used to connect the stations of a road in order
mid["distance"] = ((mid["lat"] - 60.17) ** 2 + ((mid["lon"] - 24.94) * 0.5) ** 2) ** 0.5

# growth of the number of cottages per region, 2005 = 100
first_year = over_time[over_time["year"] == 2005][["region", "buildings"]]
over_time = over_time.merge(first_year, on="region", suffixes=("", "_2005"))
over_time["index"] = over_time["buildings"] / over_time["buildings_2005"] * 100

# ---------------------------------------------------------------------------
# Constants: order of categories and colours
# ---------------------------------------------------------------------------
PERIODS = ["<1920", "1920-39", "1940-59", "1960s", "1970s",
           "1980s", "1990s", "2000s", "2010s", "2020-25"]

HEATS = ["Wood", "Electricity", "Other heating", "Unknown / none"]
HEAT_COLORS = {
    "Wood": "#f47230",           # orange = fire
    "Electricity": "#257de0",    # blue
    "Other heating": "#00b894",  # aqua
    "Unknown / none": "#9c9c9c", # grey = no information
}
HIGHLIGHT = "#d7191c"  # red: the selected municipality / region (stands out from the blues)
MUTED = "#c8c8c8"      # grey: everything else
TEXT = "#333333"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def filter_cottages(period_range, heats):
    """Keep only cottages built in the chosen periods with the chosen heat sources."""
    first, last = period_range
    chosen_periods = PERIODS[first:last + 1]
    keep = cottages["built"].isin(chosen_periods) & cottages["heat"].isin(heats)
    return cottages[keep]


def count_per_municipality(df):
    """Number of cottages and cottages per 100 residents for every municipality."""
    counts = df.groupby("code", as_index=False)["buildings"].sum()
    result = municipalities.merge(counts, on="code", how="left")
    result["buildings"] = result["buildings"].fillna(0)
    result["per_100"] = result["buildings"] / result["population"] * 100
    return result


def region_of(code):
    """Region of a municipality code (or None if nothing is selected)."""
    if code is None:
        return None
    return municipalities.loc[municipalities["code"] == code, "region"].iloc[0]


def name_of(code):
    if code is None:
        return "Finland"
    return municipalities.loc[municipalities["code"] == code, "municipality"].iloc[0]


def empty_figure(title):
    """A chart without data that tells the user what to do."""
    fig = px.scatter()
    fig.add_annotation(text="Tick at least one heat source", showarrow=False,
                       font=dict(size=16, color="#777777"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style_figure(fig, title)


def highlight_dots(data, selected):
    """Sort the rows and give every dot a colour and size:
    selected municipality = big red dot, same region = light blue, rest = grey.
    Dots are drawn in row order, so the selected one is drawn last (in front)."""
    selected_region = region_of(selected)
    data = data.copy()
    data["draw_order"] = (data["region"] == selected_region) * 1 + (data["code"] == selected) * 2
    data = data.sort_values("draw_order")
    colors, sizes = [], []
    for code, region in zip(data["code"], data["region"]):
        if code == selected:
            colors.append(HIGHLIGHT)
            sizes.append(14)
        elif region == selected_region:
            colors.append("#84b9f3")  # light blue: same region as the selection
            sizes.append(8)
        else:
            colors.append(MUTED)
            sizes.append(8)
    return data, colors, sizes


def style_figure(fig, title):
    """Same simple look for every chart: white background, light grid, small margins."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        font=dict(family="Arial", size=12, color=TEXT),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=55, r=20, t=45, b=45),
        legend_title_text="",
        dragmode=False,  # dragging the mouse does nothing (no box zoom / box select)
    )
    # fixedrange=True: the axes cannot be zoomed or moved
    fig.update_xaxes(showgrid=False, linecolor="#999999", fixedrange=True)
    fig.update_yaxes(gridcolor="#eeeeee", linecolor="#999999", fixedrange=True)
    return fig


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
CARD = {"background": "white", "border": "1px solid #e3e3e3", "borderRadius": "6px",
        "padding": "6px"}
# heights in % of the window height (vh), so the dashboard fits on one screen
CHART_HEIGHT = "24vh"
MAP_HEIGHT = "calc(72vh + 44px)"  # three charts + the gaps and padding between them

# no toolbar above the charts
CHART_CONFIG = {"displayModeBar": False}
# the map: no toolbar either, but zooming with the mouse wheel is allowed.
# topojsonURL: load Plotly's world outline from our assets/ folder (no internet needed)
MAP_CONFIG = {"displayModeBar": False, "scrollZoom": True, "topojsonURL": "/assets/"}

# assets/ holds world_110m.json, a file Plotly needs for maps. Plotly would
# download it from the internet; serving it ourselves makes the EXE work offline.
app = Dash(__name__, title="Mökki dashboard", assets_folder=os.path.join(BASE, "assets"))

# The HTML page around the dashboard. The only addition to Dash's default page
# is the small <script>: it stops Ctrl + mouse wheel from zooming the whole page.
app.index_string = """<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
</head>
<body style="margin: 0">
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
    <script>
        window.addEventListener("wheel", function (event) {
            if (event.ctrlKey) { event.preventDefault(); }
        }, {passive: false});
    </script>
</body>
</html>"""

controls = html.Div(
    style={**CARD, "display": "flex", "gap": "40px", "alignItems": "center",
           "padding": "10px 20px"},
    children=[
        html.Div(style={"flex": "3"}, children=[
            html.B("Year of construction"),
            dcc.RangeSlider(
                id="years", min=0, max=len(PERIODS) - 1, step=1,
                value=[0, len(PERIODS) - 1],
                marks={i: label for i, label in enumerate(PERIODS)},
                allow_direct_input=False,  # no number boxes next to the slider
            ),
        ]),
        html.Div(style={"flex": "2"}, children=[
            html.B("Heat source"),
            dcc.Checklist(id="heats", options=HEATS, value=HEATS, inline=True,
                          inputStyle={"marginRight": "4px", "marginLeft": "12px"}),
        ]),
        html.Div(style={"flex": "2"}, children=[
            html.B("Map colour"),
            dcc.RadioItems(
                id="map-measure", inline=True,
                options=[{"label": "Number of cottages", "value": "buildings"},
                         {"label": "Cottages per 100 residents", "value": "per_100"},
                         {"label": "Summer residents per 100 residents (2024)",
                          "value": "summer_per_100"}],
                value="per_100",
                inputStyle={"marginRight": "4px", "marginLeft": "12px"},
            ),
        ]),
        html.Div(children=[
            html.Div(id="selected-text", style={"marginBottom": "4px"}),
            # hidden at the start: there is nothing to clear yet
            html.Button("Clear selection", id="reset", style={"display": "none"}),
        ]),
    ],
)

charts = html.Div(
    style={"display": "grid", "gridTemplateColumns": "1.1fr 1fr 1fr 1fr", "gap": "10px",
           "marginTop": "10px"},
    children=[
        # the map is in the first column and spans both rows
        html.Div(dcc.Graph(id="map", style={"height": MAP_HEIGHT}, config=MAP_CONFIG),
                 style={**CARD, "gridRow": "span 3"}),
        html.Div(dcc.Graph(id="scatter", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        html.Div(dcc.Graph(id="summer", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        html.Div(dcc.Graph(id="bars", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        html.Div(dcc.Graph(id="size", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        html.Div(dcc.Graph(id="growth", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style={**CARD, "gridColumn": "span 2"}),
        # third row: the traffic calendar, as wide as the three chart columns
        html.Div(style={**CARD, "gridColumn": "span 3"}, children=[
            dcc.RadioItems(id="road", options=ROADS, value=ROADS[0], inline=True,
                           inputStyle={"marginRight": "4px", "marginLeft": "12px"},
                           style={"fontSize": "13px"}),
            dcc.Graph(id="traffic", style={"height": "calc(24vh - 20px)"},
                      config=CHART_CONFIG),
        ]),
    ],
)


def experiment_card(letter, text, children, span=1):
    """A white card with a title like 'A: ...' above an experiment."""
    return html.Div(style={**CARD, "gridColumn": f"span {span}", "padding": "10px"},
                    children=[html.B(f"Experiment {letter}: "), html.Span(text), *children])


experiments = html.Div(style={"marginTop": "30px"}, children=[
    html.H3("Traffic experiments: which way of showing the cottage trips works best?",
            style={"margin": "0 0 4px 0"}),
    html.P("Red = cars leaving Helsinki, blue = cars coming back.",
           style={"margin": "0 0 8px 0", "color": "#777777"}),
    html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "10px"},
             children=[
        experiment_card("E", "Midsummer week 2025 hour by hour, average of the six "
                             "highways shown on the map.", [
            html.Div(style={"display": "grid", "gridTemplateColumns": "2fr 1fr"}, children=[
                dcc.Graph(id="exp-week", style={"height": "450px"}, config=CHART_CONFIG),
                dcc.Graph(id="exp-week-map", style={"height": "450px"}, config=MAP_CONFIG),
            ]),
        ], span=2),
        experiment_card("D", "the whole year 2025 day by day: cars leaving minus cars "
                             "coming back (road chosen in the calendar above).", [
            dcc.Graph(id="exp-pulse", style={"height": "450px"}, config=CHART_CONFIG),
        ], span=2),
    ]),
])

app.layout = html.Div(
    style={"fontFamily": "Arial", "color": TEXT, "background": "#f4f5f7",
           "padding": "8px 16px 0 16px"},
    children=[
        html.H2("The Great Finnish \"Mökki\" Migration", style={"margin": "0"}),
        html.P(
            "Finland has almost half a million summer cottages (mökki). "
            "Where are they, who owns more cottages than residents, and how did they change?",
            style={"margin": "2px 0 2px 0"},
        ),
        html.P(
            "How to use: the filters below change all charts. "
            "Click a municipality on the map (or a dot in the scatter plot) to compare it with Finland.",
            style={"margin": "0 0 8px 0", "fontSize": "13px", "color": "#777777",
                   "fontStyle": "italic"},
        ),
        controls,
        # one line that says what is shown right now -> you see every filter change here
        html.Div(id="summary", style={"margin": "8px 0 0 4px", "fontSize": "15px"}),
        # while the charts are recalculated they become half transparent
        dcc.Loading(charts, delay_show=200,
                    overlay_style={"visibility": "visible", "opacity": 0.4}),
        html.P(
            "Data: Statistics Finland (building stock 2025, population 2025, "
            "summer residents 2024 from municipal key figures), "
            "road traffic counts: Fintraffic / Digitraffic (CC BY 4.0), "
            "borders based on National Land Survey of Finland. "
            "Cottages = '02 Free-time residential buildings'. "
            "Cottages with unknown year of construction (0.2 %) are not shown.",
            style={"fontSize": "11px", "color": "#777777", "margin": "8px 0 0 0"},
        ),
        experiments,
        # remembers which municipality is selected (code like '020', or None)
        dcc.Store(id="selected", data=None),
    ],
)


# ---------------------------------------------------------------------------
# Callbacks (they run every time the user changes something)
# ---------------------------------------------------------------------------
@callback(
    Output("selected", "data"),
    Input("map", "clickData"),
    Input("scatter", "clickData"),
    Input("summer", "clickData"),
    Input("reset", "n_clicks"),
    State("selected", "data"),  # State = read the current value, but don't react to it
    prevent_initial_call=True,
)
def select_municipality(map_click, scatter_click, summer_click, reset_clicks,
                        currently_selected):
    """Remember the municipality that was clicked on the map or in the scatter plot.
    Clicking the selected municipality again unselects it."""
    if ctx.triggered_id == "reset":
        return None
    if ctx.triggered_id == "map":
        click = map_click
    elif ctx.triggered_id == "scatter":
        click = scatter_click
    else:
        click = summer_click
    clicked = click["points"][0]["customdata"][0]
    if clicked == currently_selected:
        return None
    return clicked


@callback(
    Output("selected-text", "children"),
    Output("reset", "style"),
    Input("selected", "data"),
)
def show_selected(selected):
    """Show the selected municipality; the 'Clear selection' button only when one is selected."""
    if selected is None:
        return "No municipality selected", {"display": "none"}
    return ["Selected: ", html.B(name_of(selected))], {"display": "inline-block"}


@callback(
    Output("summary", "children"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("selected", "data"),
)
def show_summary(period_range, heats, selected):
    """The line above the charts, e.g. 'Showing 485,475 cottages in Finland, built ...'."""
    data = filter_cottages(period_range, heats)
    if selected is not None:
        data = data[data["code"] == selected]
    first, last = period_range
    if len(heats) == len(HEATS):
        heat_text = "all heat sources"
    elif len(heats) == 0:
        heat_text = "no heat source ticked"
    else:
        heat_text = "heat source: " + ", ".join(heats)
    return [
        "Showing ", html.B(f"{data['buildings'].sum():,.0f} cottages"),
        " in ", html.B(name_of(selected)),
        f", built {PERIODS[first]} to {PERIODS[last]}, {heat_text}",
    ]


@callback(
    Output("map", "figure"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("map-measure", "value"),
    Input("selected", "data"),
)
def draw_map(period_range, heats, measure, selected):
    """Chart 1: choropleth map of the municipalities (zoom with the mouse wheel)."""
    if not heats:
        return empty_figure("Where are the cottages?")
    data = count_per_municipality(filter_cottages(period_range, heats))
    # put the selected municipality in the last row: it is drawn last, so its
    # border lies on top of the borders of its neighbours
    data["is_selected"] = data["code"] == selected
    data = data.sort_values("is_selected")
    label = {"buildings": "Cottages",
             "per_100": "Cottages per<br>100 residents",
             "summer_per_100": "Summer residents<br>per 100 residents"}[measure]

    fig = px.choropleth(
        data,
        geojson=geojson,
        locations="code",
        featureidkey="properties.kunta",  # the municipality code in the GeoJSON
        color=measure,
        color_continuous_scale="Blues",
        # a few very large values would make all other municipalities look the same
        range_color=[0, data[measure].quantile(0.95)],
        hover_name="municipality",
        hover_data={"code": False, "region": True, "buildings": ":,.0f",
                    "population": ":,.0f", "per_100": ":.1f",
                    "summer_residents": ":,.0f", "owned_by_outsiders": ":.0f"},
        labels={"buildings": "Cottages", "population": "Residents",
                "per_100": "Cottages per 100 residents", "region": "Region",
                "summer_per_100": "Summer residents per 100 residents",
                "summer_residents": "Summer residents (2024)",
                "owned_by_outsiders": "% of cottages owned by non-locals"},
        custom_data=["code"],
    )
    # zoom to Finland, hide the world map, Mercator so Finland is not squashed
    fig.update_geos(fitbounds="geojson", visible=False, projection_type="mercator")
    # thick red border around the selected municipality
    fig.update_traces(
        marker_line_color=[HIGHLIGHT if c == selected else "white" for c in data["code"]],
        marker_line_width=[4 if c == selected else 0.3 for c in data["code"]],
    )
    # colour bar at a fixed place INSIDE the chart (top right, next to Finland).
    # Outside the chart, Plotly would make room for it and the map would change
    # size every time the title of the colour bar changes.
    fig.update_layout(coloraxis_colorbar=dict(title=dict(text=label, side="top"),
                                              len=0.4, thickness=15, y=0.95, yanchor="top",
                                              x=0.98, xanchor="right"))
    # uirevision: keep the user's zoom when the map is redrawn (e.g. new colour)
    fig.update_layout(uirevision="keep zoom")
    style_figure(fig, "Where are the cottages? (scroll to zoom, drag to move)")
    # the map is the one chart where dragging is allowed: it moves the map
    fig.update_layout(margin=dict(l=5, r=5, t=45, b=5), dragmode="pan")
    return fig


@callback(
    Output("scatter", "figure"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("selected", "data"),
)
def draw_scatter(period_range, heats, selected):
    """Chart 2: residents vs. cottages per 100 residents, one dot per municipality."""
    if not heats:
        return empty_figure("Small rural municipalities: more cottages than people")
    data = count_per_municipality(filter_cottages(period_range, heats))
    data = data[data["population"] > 0]  # log axis cannot show 0

    data, colors, sizes = highlight_dots(data, selected)

    fig = px.scatter(
        data, x="population", y="per_100", log_x=True,
        hover_name="municipality",
        hover_data={"region": True, "buildings": ":,.0f", "population": ":,.0f",
                    "per_100": ":.1f"},
        labels={"population": "Permanent residents (log scale)",
                "per_100": "Cottages per 100 residents",
                "buildings": "Cottages", "region": "Region"},
        custom_data=["code"],
    )
    fig.update_traces(marker=dict(color=colors, size=sizes, opacity=0.85,
                                  line=dict(color="white", width=1)))
    fig.add_hline(y=100, line_dash="dot", line_color="#777777",
                  annotation_text="as many cottages as residents",
                  annotation_position="top right")
    return style_figure(fig, "Small rural municipalities: more cottages than people")


@callback(Output("summer", "figure"), Input("selected", "data"))
def draw_summer(selected):
    """Chart 6: residents vs. summer residents per 100 residents (2024).
    Not affected by the filters: this table has no construction year / heat source."""
    data = municipalities[municipalities["summer_per_100"].notna()]
    data, colors, sizes = highlight_dots(data, selected)

    fig = px.scatter(
        data, x="population", y="summer_per_100", log_x=True,
        hover_name="municipality",
        hover_data={"region": True, "population": ":,.0f",
                    "summer_residents": ":,.0f", "summer_per_100": ":.0f"},
        labels={"population": "Permanent residents (log scale)",
                "summer_per_100": "Summer residents per 100 residents",
                "summer_residents": "Summer residents", "region": "Region"},
        custom_data=["code"],
    )
    fig.update_traces(marker=dict(color=colors, size=sizes, opacity=0.85,
                                  line=dict(color="white", width=1)))
    # above this line there are more summer residents than permanent residents
    fig.add_hline(y=100, line_dash="dot", line_color="#777777",
                  annotation_text="population doubles in summer",
                  annotation_position="top right")
    return style_figure(fig, "Summer residents (estimate from cottage owners, 2024)")


@callback(Output("traffic", "figure"), Input("road", "value"))
def draw_traffic(road):
    """Chart 8: calendar heatmap of cars leaving / returning to Helsinki.
    One cell = one weekday of one week, average of 2023-2025."""
    data = traffic[traffic["road"] == road]
    # tables with weekdays as rows and weeks as columns
    net = data.pivot(index="weekday", columns="week", values="net")
    leaving = data.pivot(index="weekday", columns="week", values="leaving")
    returning = data.pivot(index="weekday", columns="week", values="returning")

    # colour scale: same distance from 0 for red and blue. Midsummer is so extreme
    # that it would make every normal weekend look white -> cap the scale at the
    # 95th percentile; Midsummer is then simply the darkest cell.
    biggest = np.percentile(net.abs().values, 95)
    fig = px.imshow(
        net, x=list(net.columns), y=WEEKDAYS, aspect="auto",
        color_continuous_scale="RdBu_r",  # blue = coming back, red = leaving
        range_color=[-biggest, biggest],
    )
    # hover: show both directions, not only the difference
    fig.update_traces(
        customdata=np.dstack([leaving.values, returning.values]),
        hovertemplate="Week %{x}, %{y}<br>Leaving Helsinki: %{customdata[0]:,.0f} cars"
                      "<br>Coming back: %{customdata[1]:,.0f} cars<extra></extra>",
    )
    fig.add_annotation(x=25, y="Sun", text="Midsummer", showarrow=True, arrowhead=0,
                       ax=40, ay=-25)
    # month names instead of week numbers on the x axis (first week of each month)
    fig.update_xaxes(tickvals=[1, 5, 9, 14, 18, 22, 27, 31, 36, 40, 44, 49],
                     ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    fig.update_layout(coloraxis_colorbar=dict(
        title="Cars per day<br>red: leaving<br>blue: coming back", len=1))
    fig = style_figure(fig, "Traffic out of and back into Helsinki (average 2023-2025)")
    fig.update_xaxes(title=None)
    fig.update_yaxes(showgrid=False, title=None)
    fig.update_layout(margin=dict(t=35, b=25))
    return fig


@callback(
    Output("bars", "figure"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("selected", "data"),
)
def draw_bars(period_range, heats, selected):
    """Chart 3: how many cottages were built in each period, split by heat source."""
    if not heats:
        return empty_figure("When were the cottages built?")
    data = filter_cottages(period_range, heats)
    if selected is not None:
        data = data[data["code"] == selected]
    data = data.groupby(["built", "heat"], as_index=False)["buildings"].sum()

    # In every bar the biggest part should be at the bottom, the smallest on top.
    # Plotly stacks the heat sources always in the same order, so we compute
    # where each part starts ourselves ("base" = sum of the bigger parts below it).
    data = data.sort_values(["built", "buildings"], ascending=[True, False])
    data["base"] = data.groupby("built")["buildings"].cumsum() - data["buildings"]

    fig = px.bar(
        data, x="built", y="buildings", color="heat", base="base",
        category_orders={"built": PERIODS, "heat": HEATS},
        color_discrete_map=HEAT_COLORS,
        hover_data={"base": False, "buildings": ":,.0f"},
        labels={"built": "Year of construction", "buildings": "Cottages",
                "heat": "Heat source"},
    )
    fig.update_traces(marker_line_color="white", marker_line_width=1, opacity=1)
    # "overlay": draw every part at its own base (no extra stacking by Plotly)
    fig.update_layout(bargap=0.15, barmode="overlay")
    return style_figure(fig, f"When were the cottages built? ({name_of(selected)})")


@callback(
    Output("size", "figure"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("selected", "data"),
)
def draw_size(period_range, heats, selected):
    """Chart 4: average floor area of a cottage by year of construction."""
    if not heats:
        return empty_figure("Average size of a cottage by year of construction")
    data = filter_cottages(period_range, heats)

    finland = data.groupby("built", as_index=False)[["buildings", "floor_area"]].sum()
    finland["area"] = "Finland"
    lines = [finland]
    if selected is not None:
        local = data[data["code"] == selected]
        local = local.groupby("built", as_index=False)[["buildings", "floor_area"]].sum()
        local["area"] = name_of(selected)
        lines.append(local)
    lines = pd.concat(lines, ignore_index=True)  # new row numbers 0, 1, 2, ...
    lines["avg_size"] = lines["floor_area"] / lines["buildings"]
    # a line connects the points in row order -> sort the rows by period
    lines["order"] = lines["built"].map(PERIODS.index)
    lines = lines.sort_values("order")

    line_colors = {"Finland": "#777777"}  # Finland is always grey
    if selected is not None:
        line_colors[name_of(selected)] = HIGHLIGHT  # the selected municipality is red

    fig = px.line(
        lines, x="built", y="avg_size", color="area", markers=True,
        category_orders={"built": PERIODS},
        color_discrete_map=line_colors,
        hover_data={"buildings": ":,.0f", "avg_size": ":.0f"},
        labels={"built": "Year of construction", "avg_size": "Average floor area (m²)",
                "buildings": "Cottages", "area": ""},
    )
    fig.update_traces(line_width=2, marker_size=8)
    fig.update_yaxes(rangemode="tozero")

    # label the smallest and the largest average size of the Finland line,
    # so the chart says exactly what the data shows (also after filtering)
    finland = lines[lines["area"] == "Finland"]
    smallest = finland.loc[finland["avg_size"].idxmin()]
    largest = finland.loc[finland["avg_size"].idxmax()]
    for row, word in [(smallest, "smallest"), (largest, "largest")]:
        fig.add_annotation(x=row["built"], y=row["avg_size"],
                           text=f"{word}: {row['avg_size']:.0f} m²",
                           showarrow=False, yshift=-18 if word == "smallest" else 16)
    return style_figure(fig, "Average size of a cottage by year of construction")


@callback(Output("growth", "figure"), Input("selected", "data"))
def draw_growth(selected):
    """Chart 5: growth of the number of cottages per region since 2005."""
    selected_region = region_of(selected)
    colors = {region: MUTED for region in over_time["region"].unique()}
    if selected_region is not None:
        colors[selected_region] = HIGHLIGHT

    fig = px.line(
        over_time, x="year", y="index", color="region",
        color_discrete_map=colors,
        hover_data={"buildings": ":,.0f", "index": ":.1f"},
        labels={"year": "Year", "index": "Cottages (2005 = 100)",
                "buildings": "Cottages", "region": "Region"},
    )
    fig.update_traces(line_width=1.5, showlegend=False)
    if selected_region is not None:
        # draw the selected region on top and thicker
        fig.update_traces(line_width=3, selector=dict(name=selected_region))
        fig.data = sorted(fig.data, key=lambda trace: trace.name == selected_region)

    # label the two fastest growing regions and the selected one at the line end
    last = over_time[over_time["year"] == over_time["year"].max()]
    to_label = set(last.nlargest(2, "index")["region"])
    if selected_region is not None:
        to_label.add(selected_region)
    for _, row in last[last["region"].isin(to_label)].iterrows():
        fig.add_annotation(x=row["year"], y=row["index"], text=row["region"],
                           xanchor="left", showarrow=False, xshift=4)
    # almost all regions jump between 2019 and 2020 -> mark it as a break in the data
    fig.add_vline(x=2019.5, line_dash="dot", line_color="#999999",
                  annotation_text="break in statistics", annotation_position="top left")
    fig = style_figure(fig, "Since 2005, Lapland and Åland grew the most")
    fig.update_layout(margin=dict(r=110))
    return fig


# ---------------------------------------------------------------------------
# Traffic experiments
# ---------------------------------------------------------------------------
TRAFFIC_COLORS = {"More cars leaving Helsinki": "#d7191c", "More cars coming back": "#2c7bb6",
                  "Leaving Helsinki": "#d7191c", "Coming back": "#2c7bb6"}


@callback(Output("exp-pulse", "figure"), Input("road", "value"))
def draw_exp_pulse(road):
    """Experiment D: one bar per day of 2025, up = more cars leaving, down = coming back."""
    data = daily[(daily["road"] == road) & (daily["date"].dt.year == 2025)].copy()
    data["direction"] = np.where(data["net"] > 0, "More cars leaving Helsinki",
                                 "More cars coming back")
    fig = px.bar(
        data, x="date", y="net", color="direction", color_discrete_map=TRAFFIC_COLORS,
        hover_data={"leaving": ":,.0f", "returning": ":,.0f", "direction": False},
        labels={"date": "", "net": "Cars leaving minus cars coming back",
                "leaving": "Leaving", "returning": "Coming back"},
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(bargap=0)
    # the holidays (2025) as labels at the top of the chart
    for day, text, height in [("2025-04-18", "Easter", 1.02), ("2025-05-29", "Ascension", 1.08),
                              ("2025-06-20", "Midsummer", 1.02),
                              ("2025-10-17", "Autumn holiday", 1.02),
                              ("2025-12-23", "Christmas", 1.02)]:
        fig.add_annotation(x=day, y=height, yref="paper", text=text, showarrow=False,
                           font=dict(size=11))
    fig = style_figure(fig, "")
    fig.update_layout(margin=dict(t=45), legend=dict(orientation="h", y=-0.1))
    return fig


# one typical station on each highway, about 30-60 km from Helsinki
TYPICAL_STATION = {"vt1": 192, "vt2": 106, "vt3": 108, "vt4": 110, "vt6": 111, "vt7": 198}


@callback(Output("exp-week", "figure"), Input("road", "value"))  # drawn once at the start
def draw_exp_week(_):
    """Experiment E: cars per hour, average of one typical station on each of six highways."""
    data = mid[mid["station"].isin(TYPICAL_STATION.values())]
    average = data.groupby("datetime", as_index=False)[["leaving", "returning"]].mean()
    # long format: one row per hour and direction (needed for one line per direction)
    average = average.melt(id_vars="datetime", value_vars=["leaving", "returning"],
                           var_name="direction", value_name="cars")
    average["direction"] = average["direction"].map({"leaving": "Leaving Helsinki",
                                                     "returning": "Coming back"})
    fig = px.line(
        average, x="datetime", y="cars", color="direction",
        color_discrete_map=TRAFFIC_COLORS,
        hover_data={"cars": ":,.0f"},
        labels={"datetime": "", "cars": "Cars per hour (average of 6 highways)",
                "direction": ""},
    )
    fig.update_traces(line_width=2.5)
    # Midsummer Eve (Friday) as a light grey band
    fig.add_vrect(x0="2025-06-20", x1="2025-06-21", fillcolor="#eeeeee", line_width=0,
                  layer="below", annotation_text="Midsummer Eve",
                  annotation_position="top left")
    fig.update_xaxes(dtick=24 * 60 * 60 * 1000, tickformat="%a %d.%m.")  # one tick per day
    fig = style_figure(fig, "")
    fig.update_layout(margin=dict(t=30), legend=dict(orientation="h", y=1.1, x=0.5))
    return fig


@callback(Output("exp-week-map", "figure"), Input("road", "value"))  # drawn once at the start
def draw_exp_week_map(_):
    """Map for experiment E: the six highways and the counting station used on each."""
    # the highways = lines through all counting stations of a road, from Helsinki outwards
    stations = mid.drop_duplicates("station").sort_values("distance")
    stations = stations[stations["road"].isin(TYPICAL_STATION)]
    # background: all municipalities in light grey (detailed borders and coast)
    fig = px.choropleth(municipalities, geojson=geojson, locations="code",
                        featureidkey="properties.kunta",
                        color_discrete_sequence=["#eeeeee"])
    fig.update_traces(marker_line_color="white", marker_line_width=0.5, hoverinfo="skip",
                      showlegend=False)
    roads = px.line_geo(stations, lat="lat", lon="lon", line_group="road",
                        color_discrete_sequence=["#555555"])
    roads.update_traces(line_width=3, hoverinfo="skip")
    fig.add_traces(roads.data)
    # the six stations whose numbers are averaged: dots with the highway name
    used = stations[stations["station"].isin(TYPICAL_STATION.values())]
    dots = px.scatter_geo(used, lat="lat", lon="lon", text="highway", hover_name="name",
                          hover_data={"lat": False, "lon": False, "highway": False})
    # Highway 1 and Highway 2 are close together: one label below, the others above
    dots.update_traces(marker=dict(size=10, color="black"),
                       textposition=["bottom center" if h == "Highway 1" else "top center"
                                     for h in used["highway"]])
    fig.add_traces(dots.data)
    # show only the area around Helsinki, no world map behind it
    fig.update_geos(projection_type="mercator", lataxis_range=[59.95, 61.0],
                    lonaxis_range=[23.6, 26.6], visible=False)
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), dragmode="pan",
                      title=dict(text="Highways in the average", font=dict(size=14)))
    return fig


# ---------------------------------------------------------------------------
# Start the app and open it in the browser
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    Timer(1, lambda: webbrowser.open("http://127.0.0.1:8050")).start()
    app.run(debug=False, port=8050)
