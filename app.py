"""
The Great Finnish "Mökki" Migration - interactive dashboard.

Run it with:  python app.py
It opens the dashboard in the browser (http://127.0.0.1:8050).
The data in data/ is created by prepare_data.py.
"""
if __name__ == "__main__":
    print("Loading the Finnish cottage dashboard... Please keep this window open.", flush=True)

import json
import os
import socket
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

# The published rate rounds to one decimal, even for small positive counts.
municipalities["summer_rate_label"] = [
    "Under 0.1" if rate == 0 and count > 0 else f"{rate:.1f}"
    for rate, count in zip(municipalities["summer_per_100"], municipalities["summer_residents"])
]

# road traffic per hour on two highways, 2023-2025 (made by prepare_traffic.py)
hourly = pd.read_csv(data_file("traffic_hourly.csv"), parse_dates=["date"])
daily = hourly.groupby(["road", "date"], as_index=False)[["leaving", "returning"]].sum()
# days with (almost) no vehicles = counting station was broken -> leave them out
daily = daily[(daily["leaving"] > 1000) & (daily["returning"] > 1000)]
daily["net"] = daily["leaving"] - daily["returning"]

# calendar: average of 2023, 2024 and 2025 for every road, week and weekday
traffic = daily.copy()
traffic["week"] = traffic["date"].dt.isocalendar().week  # week of the year, 1-53
traffic["weekday"] = traffic["date"].dt.dayofweek       # 0 = Monday ... 6 = Sunday
traffic = traffic.groupby(["road", "week", "weekday"], as_index=False)[
    ["leaving", "returning"]].mean()
# net flow: positive = more vehicles leaving Helsinki, negative = more coming back
traffic["net"] = traffic["leaving"] - traffic["returning"]
ROADS = list(traffic["road"].unique())
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# growth of the number of cottages per region, 2005 = 100
first_year = over_time[over_time["year"] == 2005][["region", "buildings"]]
over_time = over_time.merge(first_year, on="region", suffixes=("", "_2005"))
over_time["index"] = over_time["buildings"] / over_time["buildings_2005"] * 100

# ---------------------------------------------------------------------------
# Constants: order of categories and colours
# ---------------------------------------------------------------------------
# "-1920" = built in 1920 or earlier (as in the Statistics Finland table)
PERIODS = ["-1920", "1921-39", "1940-59", "1960s", "1970s",
           "1980s", "1990s", "2000s", "2010s", "2020-25"]
PERIOD_LABELS = ["≤1920", "1921–1939", "1940–1959", "1960s", "1970s",
                 "1980s", "1990s", "2000s", "2010s", "2020–2025"]
PERIOD_NAMES = dict(zip(PERIODS, PERIOD_LABELS))
# Half-open intervals. Statistics Finland gives no start year for the first group.
YEAR_EDGES = [1921, 1940, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2026]
YEAR_SPANS = dict(zip(PERIODS[1:], zip(YEAR_EDGES, YEAR_EDGES[1:])))
TRAFFIC_COLORS = px.colors.diverging.BrBG

# Every colour has ONE meaning in the whole dashboard:
#   blue  = Finland / the data itself (the map uses light-to-dark blue too)
#   red   = the municipality or region you selected
#   grey  = everything in the background
#   heat source colours = only for heat sources
# (checked with a colour-blindness validator: all pairs can be told apart)
HEATS = ["Wood / peat", "Electricity", "Oil, gas, ground, district", "Other or unknown"]
HEAT_COLORS = {
    "Wood / peat": "#f47230",                 # orange = fire
    "Electricity": "#6a4ce2",                 # violet
    "Oil, gas, ground, district": "#00b894",  # aqua
    "Other or unknown": "#c4c4c4",            # light grey = no information
}
DATA_BLUE = "#2370cd"  # blue: Finland / the data when nothing is selected
HIGHLIGHT = "#d7191c"  # red: the selected municipality / region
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


def empty_figure(title, message="Tick at least one heat source"):
    """A chart without data that tells the user why it is empty."""
    fig = px.scatter()
    fig.add_annotation(text=message, showarrow=False,
                       font=dict(size=16, color="#777777"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style_figure(fig, title)


def highlight_dots(data, selected):
    """Sort the rows and give every dot a colour and size:
    nothing selected = blue; selected = big red dot, same region = light blue, rest = grey."""
    selected_region = region_of(selected)
    data = data.copy()
    data["draw_order"] = (data["region"] == selected_region) * 1 + (data["code"] == selected) * 2
    data = data.sort_values("draw_order")
    colors, sizes = [], []
    for code, region in zip(data["code"], data["region"]):
        if selected is None:
            colors.append(DATA_BLUE)  # nothing selected: all dots are "the data"
            sizes.append(8)
        elif code == selected:
            colors.append(HIGHLIGHT)
            sizes.append(14)
        elif region == selected_region:
            colors.append("#84b9f3")  # light blue: same region as the selection
            sizes.append(9)
        else:
            colors.append(MUTED)
            sizes.append(7)
    return data, colors, sizes


def color_label(heat):
    """Label for a heat-source tick box: a small coloured square + the name."""
    square = html.Span(style={"display": "inline-block", "width": "11px", "height": "11px",
                              "background": HEAT_COLORS[heat], "marginRight": "4px",
                              "borderRadius": "2px", "verticalAlign": "-1px"})
    short = {"Wood / peat": "Wood", "Other or unknown": "Other / unknown"}
    tip = "Includes peat in Statistics Finland’s data" if heat == "Wood / peat" else heat
    return html.Span([square, short.get(heat, heat)], title=tip)


def style_figure(fig, title, font=13):
    """Same simple look for every chart: white background, light grid, small margins."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=font+2)),
        font=dict(family="Arial", size=font, color=TEXT),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=50, r=15, t=35, b=35),
        legend_title_text="",
        dragmode=False,  # dragging the mouse does nothing (no box zoom / box select)
        hoverlabel=dict(bgcolor="white", font_size=font+1, font_family="Arial"),
    )
    # fixedrange=True: the axes cannot be zoomed or moved
    fig.update_xaxes(showgrid=False, linecolor="#999999", fixedrange=True)
    fig.update_yaxes(gridcolor="#eeeeee", linecolor="#999999", fixedrange=True)
    return fig


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
# Allow both dimensions to shrink on resize. Otherwise the other charts keep
# their old pixel widths and squeeze the map out of the first column.
CARD = {"background": "white", "border": "1px solid #e3e3e3", "borderRadius": "6px",
        "padding": "6px", "minHeight": "0", "minWidth": "0"}
# a chart fills its whole card
FILL = {"height": "100%"}

# no toolbar above the charts
CHART_CONFIG = {"displayModeBar": False}
# the map: no toolbar either, but zooming with the mouse wheel is allowed.
# topojsonURL: load Plotly's world outline from our assets/ folder (no internet needed)
MAP_CONFIG = {"displayModeBar": False, "scrollZoom": True, "topojsonURL": "/assets/"}

app = Dash(__name__, title="Mökki dashboard", assets_folder=os.path.join(BASE, "assets"))

app.index_string = """<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
        /* The flex gap already separates options. Remove Dash's extra inline margin. */
        #heats label { margin: 0; padding: 0; }
    </style>
</head>
<body style="margin: 0; background: #f4f5f7">
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
</body>
</html>"""

controls = html.Div(
    # flexShrink 0: the filter box keeps its height on a small screen
    # Fit the middle column to the options and share the remaining width
    # between the slider and dropdown, with the same gap on either side.
    style={**CARD, "display": "flex", "gap": "clamp(26px, 2.3vw, 84px)", "alignItems": "flex-start",
           "padding": "8px clamp(20px, 1.5vw, 44px)", "flexShrink": "0"},
    children=[
        html.Div(style={"flex": "4", "paddingBottom": "clamp(16px, 1.1vw, 30px)"}, children=[
            html.Div([html.B("Construction period"),
                      html.Span(id="period-label", style={"color": "#18549b", "fontWeight": "bold"})],
                     style={"display": "flex", "justifyContent": "space-between", "marginBottom": "5px"}),
            dcc.RangeSlider(
                id="years", min=0, max=len(PERIODS) - 1, step=1,
                value=[0, len(PERIODS) - 1],
                marks={i: {"label": label.replace("–", "\n–"),
                           "style": {"fontSize": "clamp(14px, 0.9vw, 25px)", "color": "#334155", "whiteSpace": "pre", "textAlign": "center",
                                     "lineHeight": "1.12"}}
                       for i, label in enumerate(PERIOD_LABELS)},
                dots=True,
                allow_direct_input=False,
            ),
        ]),
        html.Div(style={"flex": "0 1 max-content", "minWidth": "0"}, children=[
            html.B("Heat source"),
            # each tick box shows the colour of its heat source in the bar chart,
            # so the filter is also the legend (the bar chart needs no legend)
            dcc.Checklist(
                id="heats", value=HEATS, inline=True,
                options=[{"label": color_label(heat), "value": heat} for heat in HEATS],
                style={"display": "flex", "flexWrap": "wrap", "gap": "6px clamp(8px, 0.65vw, 18px)",
                       "marginTop": "clamp(9px, 0.6vw, 18px)", "fontSize": "clamp(14px, 1.05vw, 25px)"},
                labelStyle={"whiteSpace": "nowrap", "display": "inline-flex", "alignItems": "center"},
                inputStyle={"margin": "0 2px 0 0"},
            ),
        ]),
        html.Div(style={"flex": "2.2", "minWidth": "0"}, children=[
            html.B("Show on map"),
            # a dropdown takes one line, three radio buttons took three
            dcc.Dropdown(
                id="map-measure", clearable=False, searchable=False,
                options=[{"label": "Number of cottages", "value": "buildings"},
                         {"label": "Cottages per 100 residents", "value": "per_100"},
                         {"label": "Summer residents per 100 residents (2024)",
                          "value": "summer_per_100"}],
                value="per_100",
            ),
        ]),
    ],
)

# The charts: a grid of 4 columns and 2 equally high rows that fills all the
# space left on the screen (flex 1 = take the rest of the page height).
# Only 2 rows, so every chart stays readable on a laptop screen.
# minHeight 430px: on a very small window the charts are not squeezed flat;
# the page gets a scroll bar instead.
charts = html.Div(
    style={"display": "grid", "gridTemplateColumns": "0.9fr 1fr 1fr 1fr",
           "gridTemplateRows": "repeat(2, minmax(0, 1fr))", "gap": "8px",
           "flex": "1", "minHeight": "430px"},
    children=[
        # the map is in the first column and spans both rows
        html.Div(dcc.Graph(id="map", style=FILL, config=MAP_CONFIG, responsive=True),
                 id="map-card",
                 style={**CARD, "gridRow": "span 2"}),
        # row 1
        html.Div(dcc.Graph(id="summer", style=FILL, config=CHART_CONFIG), style=CARD),
        html.Div(dcc.Graph(id="bars", style=FILL, config=CHART_CONFIG), style=CARD),
        html.Div(dcc.Graph(id="size", style=FILL, config=CHART_CONFIG), style=CARD),
        # row 2
        html.Div(dcc.Graph(id="growth", style=FILL, config=CHART_CONFIG), style=CARD),
        # the traffic calendar, spanning two columns.
        # The card is a column: road buttons on top, the chart takes the rest (flex 1).
        html.Div(style={**CARD, "gridColumn": "span 2", "display": "flex",
                        "flexDirection": "column"}, children=[
            dcc.RadioItems(id="road", options=ROADS, value=ROADS[0], inline=True,
                           inputStyle={"marginRight": "4px", "marginLeft": "12px"},
                           style={"fontSize": "clamp(13px, 0.85vw, 24px)"}),
            html.Div([
                html.Div([html.B("Vehicle flow near Helsinki"),
                          html.Div("Daily averages, 2023–2025", style={"fontSize": "clamp(13px, 0.82vw, 24px)"})]),
                html.Div([
                    html.Div(style={"height": "9px", "borderRadius": "3px",
                                    "background": "linear-gradient(to right, " + ", ".join(TRAFFIC_COLORS) + ")"}),
                    html.Div([html.Span("More entering"), html.Span("Balanced"), html.Span("More leaving")],
                             style={"display": "flex", "justifyContent": "space-between", "marginTop": "3px"}),
                ], style={"width": "55%", "fontSize": "clamp(13px, 0.85vw, 24px)"}),
            ], style={"display": "flex", "alignItems": "center", "justifyContent": "space-between",
                      "margin": "3px 12px 0", "fontSize": "clamp(14px, 0.9vw, 25px)"}),
            dcc.Graph(id="traffic", style={"flex": "1", "minHeight": "0"},
                      config=CHART_CONFIG),
        ]),
    ],
)

# The page is exactly as high as the browser window (100vh) and is a column:
# title, filters and summary take what they need, the charts get the rest (flex 1).
# So the dashboard always fits on one screen, on a laptop and on a big monitor.
app.layout = html.Div(
    style={"fontFamily": "Arial", "fontSize": "clamp(16px, 1vw, 26px)", "color": TEXT, "background": "#f4f5f7",
           "padding": "8px 16px", "height": "100vh", "boxSizing": "border-box",
           "display": "flex", "flexDirection": "column", "gap": "6px"},
    children=[
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "12px"}, children=[
            html.H2('The Great Finnish "Mökki" Migration', style={"margin": "0", "marginRight": "auto"}),
            html.Div(id="selected-text"),
            html.Button("Clear selection", id="reset", style={"display": "none"}),
        ]),
        controls,
        html.Div(style={"display": "flex", "justifyContent": "space-between",
                        "fontSize": "clamp(14px, 0.9vw, 25px)", "margin": "0 4px"}, children=[
            # one line that says what is shown right now -> every filter change is visible here
            html.Div(id="summary"),
            html.Span(id="selection-hint", role="status", style={"color": "#555555"}),
        ]),
        # no loading overlay around the charts: it greyed out ALL charts on every
        # filter change, even the ones that did not change (the charts are fast anyway)
        charts,
        html.P(
            "Data: Statistics Finland (building stock 2025, population 2024–2025, "
            "summer residents 2024 from municipal key figures), "
            "road traffic counts: Fintraffic / Digitraffic (CC BY 4.0), "
            "borders based on National Land Survey of Finland. "
            "Cottages = '02 Free-time residential buildings'. "
            "Cottages with unknown year of construction (0.2 %) are not shown.",
            style={"fontSize": "clamp(12px, 0.76vw, 21px)", "color": "#777777", "margin": "0"},
        ),
        dcc.Store(id="selected", data=None),
        dcc.Store(id="map-size"),
        dcc.Store(id="chart-font", data=13),
        dcc.Store(id="map-figure"),
    ],
)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@callback(
    Output("selected", "data"),
    Input("map", "clickData"),
    Input("summer", "clickData"),
    Input("reset", "n_clicks"),
    State("selected", "data"),
    prevent_initial_call=True,
)
def select_municipality(map_click, summer_click, reset_clicks, currently_selected):
    """Remember the municipality that was clicked on the map or in the scatter plot.
    Clicking the selected municipality again unselects it."""
    if ctx.triggered_id == "reset":
        return None
    click = map_click if ctx.triggered_id == "map" else summer_click
    clicked = click["points"][0]["customdata"][0]
    if clicked == currently_selected:
        return None
    return clicked


@callback(
    Output("selected-text", "children"),
    Output("reset", "style"),
    Output("selection-hint", "children"),
    Input("selected", "data"),
)
def show_selected(selected):
    """Show the selected municipality; the 'Clear selection' button only when one is selected."""
    if selected is None:
        return ("No municipality selected", {"display": "none"},
                "Select a municipality on the map or scatterplot.")
    return (["Selected: ", html.B(name_of(selected))], {"display": "inline-block"},
            "Choose another municipality or clear the selection to return to Finland.")


@callback(Output("period-label", "children"), Input("years", "value"))
def period_label(period_range):
    first, last = period_range
    if first == last:
        return PERIOD_LABELS[first]
    if first == 0 and last == len(PERIODS) - 1:
        return "All periods"
    end = YEAR_EDGES[last] - 1
    return f"Through {end}" if first == 0 else f"{PERIOD_LABELS[first][:4]}–{end}"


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
    hint = "Bar width = years covered. Hover for totals." if period_range[1] else "Built through 1920."
    return [html.B(f"{data['buildings'].sum():,.0f} cottages"), " in ", html.B(name_of(selected)),
            " · " + hint]


# Measure the card's content box even when a wrapped header changes its height.
app.clientside_callback(
    """
    function(id) {
        const card = document.getElementById(id);
        let timer, lastFont = 13;
        const observer = new ResizeObserver(([entry]) => {
            const {width, height} = entry.contentRect;
            clearTimeout(timer);
            timer = setTimeout(() => {
                dash_clientside.set_props("map-size", {data: [width, height]});
                // Grow type with the available chart area, including after resizing.
                const font = Math.max(13, Math.min(24, Math.round(
                    Math.min(width / 26, height / 41))));
                if (font !== lastFont) {
                    lastFont = font;
                    dash_clientside.set_props("chart-font", {data: font});
                }
            }, 80);
        });
        observer.observe(card);
        return window.dash_clientside.no_update;
    }
    """,
    Output("map-size", "data"),
    Input("map-card", "id"),
)

# Plotly normally clips Mercator maps to a square. Match the projected bounds
# to the entire space between the title and legend, including the drag surface.
app.clientside_callback(
    """
    function(fig, size) {
        if (!fig || !size) return window.dash_clientside.no_update;
        const {geo, margin} = fig.layout;
        if (!geo) return fig;
        const width = Math.max(1, size[0] - margin.l - margin.r);
        const height = Math.max(1, size[1] - margin.t - margin.b);
        const rad = Math.PI / 180;
        const mercator = lat => Math.asinh(Math.tan(lat * rad)) / rad;
        const latitude = y => Math.atan(Math.sinh(y * rad)) / rad;
        const [west, south, east, north] = fig.layout.meta.bounds;
        const lon = (west + east) / 2;
        const lat = latitude((mercator(south) + mercator(north)) / 2);
        const units = 1.05 * Math.max((east - west) / width,
                                      (mercator(north) - mercator(south)) / height);
        const dx = width * units / 2;
        const dy = latitude(height * units / 2);
        return {...fig, layout: {...fig.layout, geo: {...geo,
            center: {lon, lat},
            projection: {type: "mercator", rotation: {lon}, scale: 1},
            lonaxis: {range: [-dx, dx]}, lataxis: {range: [-dy, dy]}
        }}};
    }
    """,
    Output("map", "figure"),
    Input("map-figure", "data"),
    Input("map-size", "data"),
)


@callback(
    Output("map-figure", "data"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("map-measure", "value"),
    Input("selected", "data"),
    Input("chart-font", "data"),
)
def draw_map(period_range, heats, measure, selected, font=13):
    """Chart 1: choropleth map of the municipalities (zoom with the mouse wheel)."""
    # the summer-resident measure does not depend on the heat filter, so it is
    # still drawn when no heat source is ticked
    if not heats and measure != "summer_per_100":
        return empty_figure("Where are the cottages?")
    data = count_per_municipality(filter_cottages(period_range, heats))
    data["is_selected"] = data["code"] == selected
    data = data.sort_values("is_selected")
    label = {"buildings": "Cottages",
             "per_100": "Cottages per 100 residents",
             "summer_per_100": "Summer residents per 100 residents"}[measure]
    # the colours stop at the 95th percentile (a few extreme municipalities would
    # otherwise make all others look the same) -> say so in the colour bar title
    label += "<br>(darkest = top 5 %)"

    fig = px.choropleth(
        data,
        geojson=geojson,
        locations="code",
        featureidkey="properties.kunta",
        color=measure,
        color_continuous_scale="Blues",
        range_color=[0, data[measure].quantile(0.95)],
        hover_name="municipality",
        hover_data=({"code": False, "region": True, "population_2024": ":,.0f",
                     "summer_residents": ":,.0f", "summer_per_100": False,
                     "summer_rate_label": True,
                     "owned_by_outsiders": ":.0f"} if measure == "summer_per_100" else
                    {"code": False, "region": True, "buildings": ":,.0f",
                     "population": ":,.0f", "per_100": ":.1f",
                     "summer_residents": ":,.0f", "owned_by_outsiders": ":.0f"}),
        labels={"buildings": "Cottages", "population": "Residents (2025)",
                "population_2024": "Permanent residents (2024)",
                "per_100": "Cottages per 100 residents", "region": "Region",
                "summer_rate_label": "Summer residents per 100 permanent residents",
                "summer_residents": "Summer residents (2024)",
                "owned_by_outsiders": "% of cottages owned by non-locals"},
        custom_data=["code"],
    )
    fig.update_geos(visible=False, projection_type="mercator")
    fig.update_traces(
        marker_line_color=[HIGHLIGHT if c == selected else "white" for c in data["code"]],
        marker_line_width=[4 if c == selected else 0.3 for c in data["code"]],
    )
    # horizontal colour bar below the map, so it never covers municipalities
    fig.update_layout(coloraxis_colorbar=dict(title=dict(text=label, side="top"),
                                              orientation="h", len=0.8, thickness=10,
                                              x=0.5, xanchor="center", y=0, yanchor="top"))
    fig.update_layout(uirevision="keep zoom")
    # the title says what the map shows right now
    title = ("Summer residents (2024)" if measure == "summer_per_100"
             else "Where are the cottages?")
    style_figure(fig, f"{title}<br>"
                      f"<span style='font-size:{font}px'>scroll to zoom, drag to move</span>", font)
    fig.update_layout(margin=dict(l=1, r=1, t=3.7*font, b=5*font+20, autoexpand=False),
                      meta=dict(bounds=geojson["bbox"]), dragmode="pan")
    return fig


@callback(
    Output("summer", "figure"),
    Input("selected", "data"),
    Input("chart-font", "data"),
)
def draw_summer(selected, font=13):
    """Chart 2: residents vs. summer residents per 100 residents (2024)."""
    data = municipalities[municipalities["summer_per_100"].notna()]
    data, colors, sizes = highlight_dots(data, selected)

    fig = px.scatter(
        data, x="population_2024", y="summer_per_100", log_x=True,
        custom_data=["code", "municipality", "region", "summer_residents", "summer_rate_label"],
    )
    sizes = [round(size * font / 13) for size in sizes]
    fig.update_traces(
        marker=dict(color=colors, size=sizes, opacity=0.85,
                    line=dict(color="white", width=1)),
        hovertemplate=(
            "<b>%{customdata[1]}</b>, %{customdata[2]}<br>"
            "Permanent residents: %{x:,.0f}<br>"
            "Summer residents (est.): %{customdata[3]:,.0f}<br>"
            "<b>%{customdata[4]}</b> summer residents per 100<br>"
            "permanent residents<extra></extra>"
        ),
    )
    fig.add_hline(y=100, line_dash="dot", line_color="#777777",
                  annotation_text="Equal numbers", annotation_position="top right")
    style_figure(fig, "Summer residents per 100<br>permanent residents (2024)", font)
    fig.update_xaxes(title="Permanent residents", tickmode="array",
                     tickvals=[100, 1000, 10000, 100000, 1000000],
                     ticktext=["100", "1k", "10k", "100k", "1M"], title_standoff=6)
    fig.update_yaxes(title=None, dtick=100)
    fig.update_layout(margin=dict(l=3*font, r=2*font, t=3.8*font, b=3.3*font))
    return fig


@callback(
    Output("traffic", "figure"),
    Input("road", "value"),
    Input("chart-font", "data"),
)
def draw_traffic(road, font=13):
    """Chart 6: calendar heatmap of vehicles leaving / returning to Helsinki."""
    data = traffic[traffic["road"] == road]
    net = data.pivot(index="weekday", columns="week", values="net")
    leaving = data.pivot(index="weekday", columns="week", values="leaving")
    returning = data.pivot(index="weekday", columns="week", values="returning")

    biggest = np.percentile(net.abs().values, 95)
    fig = px.imshow(
        net, x=list(net.columns), y=WEEKDAYS, aspect="auto",
        # diverging scale (ColorBrewer BrBG): blue-green = more vehicles leaving,
        # brown = more vehicles coming back, white = balanced. Not red/blue,
        # because red already means "selected" in the other charts.
        color_continuous_scale=TRAFFIC_COLORS,
        color_continuous_midpoint=0,
        range_color=[-biggest, biggest],
    )
    fig.update_traces(
        customdata=np.dstack([leaving.values, returning.values]),
        hovertemplate="Week %{x}, %{y}<br>Leaving Helsinki: %{customdata[0]:,.0f} vehicles"
                      "<br>Entering Helsinki: %{customdata[1]:,.0f} vehicles<br>"
                      "Net outbound: %{z:+,.0f} vehicles<extra></extra>",
    )
    fig.add_annotation(
        x=25, y=0, yref="paper",
        text="<b>Midsummer</b>",
        showarrow=True, arrowhead=2, arrowsize=0.8, arrowwidth=1.2,
        arrowcolor="#333333",
        ax=0, ay=font+2,
        font=dict(size=font, color="#333333"),
    )
    fig.update_xaxes(
        side="top",
        tickvals=[1, 5, 9, 14, 18, 22, 27, 31, 36, 40, 44, 49],
                     ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])

    fig = style_figure(fig, "", font)
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(title=None)
    # all seven weekday names (Plotly would otherwise skip some when the chart is small)
    fig.update_yaxes(showgrid=False, title=None, tickmode="array", tickvals=WEEKDAYS,
                     tickfont_size=font)
    fig.update_layout(margin=dict(l=3*font, r=font, t=1.45*font, b=1.8*font))
    return fig


def time_axis(fig, period_range, title, note, font):
    """Align the histogram boundaries and the period midpoints on one year scale."""
    first, last = period_range
    start, stop = YEAR_EDGES[max(0, first - 1)], YEAR_EDGES[last]
    periods = PERIODS[max(1, first):last + 1]
    ticks = [sum(YEAR_SPANS[key]) / 2 for key in periods]
    labels = [PERIOD_NAMES[key] for key in periods]
    crowded = len(periods) >= 4
    if crowded:
        labels = [key.replace("-", "–") for key in periods]
    style_figure(fig, title, font)
    fig.update_layout(showlegend=False, margin=dict(l=3.25*font, r=1.2*font, t=(3.6 if note else 2.4)*font, b=4.55*font if crowded else 2.2*font),
                      title=dict(x=0.035, y=0.98, yanchor="top", pad=dict(t=0)))
    if note:
        fig.add_annotation(text=note, x=0, y=1, xref="paper", yref="paper",
                           xanchor="left", yanchor="bottom", yshift=3, showarrow=False,
                           font=dict(size=font, color="#334155"))
    fig.update_xaxes(range=[start, stop], tickmode="array", tickvals=ticks, ticktext=labels,
                     tickangle=-60 if crowded else 0, title=None, tickfont_size=font+1)
    fig.update_yaxes(title=None, rangemode="tozero", nticks=5)
    return fig


@callback(
    Output("bars", "figure"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("selected", "data"),
    Input("chart-font", "data"),
)
def draw_bars(period_range, heats, selected, font=13):
    """Bar area is the number of surviving cottages in a construction period."""
    title = "Cottages per construction year"
    if not heats:
        return empty_figure(title)
    data = filter_cottages(period_range, heats)
    if selected is not None:
        data = data[data["code"] == selected]
    data = data.groupby(["built", "heat"], as_index=False)["buildings"].sum()
    if data.empty:
        return empty_figure(title, "No cottages match these filters")
    if period_range[1] == 0:
        fig = px.bar(data, x="built", y="buildings", color="heat", color_discrete_map=HEAT_COLORS,
                     category_orders={"heat": HEATS}, labels={"buildings": "Cottages"})
        fig.update_xaxes(title=None, tickvals=["-1920"], ticktext=["≤1920"])
        fig.update_traces(hovertemplate="≤1920 · %{y:,.0f} cottages")
        fig.update_layout(showlegend=False, barmode="stack", bargap=0.55)
        return style_figure(fig, "Cottages built through 1920", font)
    note = None if period_range[0] == 0 else "Average within each period"
    data = data[data["built"].isin(YEAR_SPANS)].copy()
    if data.empty:
        return empty_figure(title, "No matches after 1920")
    data["years"] = data["built"].map(lambda k: YEAR_SPANS[k][1] - YEAR_SPANS[k][0])
    data["mid"] = data["built"].map(lambda k: sum(YEAR_SPANS[k]) / 2)
    data["period"] = data["built"].map(PERIOD_NAMES)
    data["total"] = data.groupby("built")["buildings"].transform("sum")
    data["annual"] = data["buildings"] / data["years"]
    fig = px.bar(data, x="mid", y="annual", color="heat", orientation="v",
                 category_orders={"heat": HEATS}, color_discrete_map=HEAT_COLORS,
                 custom_data=["period", "years", "buildings", "heat", "total"])
    for trace in fig.data:
        trace.width = [row[1] for row in trace.customdata]
    fig.update_traces(marker_line_width=0.65, marker_line_color="white",
                      hovertemplate="<b>%{customdata[0]} · %{customdata[3]}</b><br>"
                      "%{customdata[2]:,.0f} cottages over %{customdata[1]} years<br>"
                      "%{y:,.1f} per year<br>All selected sources: %{customdata[4]:,.0f}<extra></extra>")
    # Draw once above every shared edge to avoid subpixel seams disappearing
    # when Plotly rounds adjacent SVG rectangles to the same screen pixel.
    heights = data.groupby("built")["annual"].sum()
    for left, right in zip(PERIODS[1:], PERIODS[2:]):
        if left in heights and right in heights:
            edge = YEAR_SPANS[left][1]
            fig.add_shape(type="line", x0=edge, x1=edge, y0=0,
                          y1=max(heights[left], heights[right]),
                          line=dict(color="white", width=2), layer="above")
    fig.update_layout(barmode="stack", bargap=0)
    return time_axis(fig, period_range, title, note, font)


@callback(
    Output("size", "figure"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("selected", "data"),
    Input("chart-font", "data"),
)
def draw_size(period_range, heats, selected, font=13):
    """Plot averages at period midpoints, preserving gaps for missing values."""
    title = "Average floor area (m²)"
    if not heats:
        return empty_figure(title)
    data = filter_cottages(period_range, heats)
    first, last = period_range
    groups = [("Finland", data)]
    if selected is not None:
        local = data[data["code"] == selected]
        if local.empty:
            return empty_figure(title, "No cottages match these filters")
        groups.append((name_of(selected), local))
        title = f"Mean m²   <span style='color:{DATA_BLUE}'>● Finland</span>   <span style='color:{HIGHLIGHT}'>● Selected</span>"

    periods = PERIODS[max(first, 1):last+1] if last else PERIODS[:1]
    lines = []
    for name, rows in groups:
        sums = rows.groupby("built")[["buildings", "floor_area"]].sum()
        sums["avg"] = sums["floor_area"] / sums["buildings"]
        points = sums.reindex(periods).reset_index()
        points["area"] = name
        points["period"] = points["built"].map(PERIOD_NAMES)
        points["mid"] = [sum(YEAR_SPANS[k])/2 for k in periods] if last else [0]
        lines.append(points)
    values = pd.concat(lines, ignore_index=True)
    note = None if first == 0 else "One point per construction period"
    if values["avg"].isna().all():
        return empty_figure(title, "No matches after 1920")
    fig = px.line(values, x="mid", y="avg", color="area", markers=True,
                  color_discrete_sequence=[DATA_BLUE, HIGHLIGHT],
                  custom_data=["period", "area", "buildings"])
    fig.update_traces(line_width=max(2, font/7), marker_size=round(font*0.55), connectgaps=False,
                      hovertemplate="<b>%{customdata[1]} · %{customdata[0]}</b><br>"
                      "%{y:.1f} m² · %{customdata[2]:,.0f} cottages<extra></extra>")
    if selected is None:
        fig.update_traces(mode="lines+markers+text", textposition="top center",
                          texttemplate="%{y:.0f}", textfont_size=font)
    elif len(periods) == 1:
        for trace, position in zip(fig.data, ["top center", "bottom center"]):
            trace.update(mode="markers+text", textposition=position, texttemplate="%{y:.0f}")
    fig.update_yaxes(range=[0, values["avg"].max() * 1.32])
    if not last:
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title=None, tickvals=[0], ticktext=["≤1920"])
        fig.update_yaxes(title=None)
        return style_figure(fig, title, font)
    return time_axis(fig, period_range, title, note, font)


@callback(
    Output("growth", "figure"),
    Input("selected", "data"),
    Input("chart-font", "data"),
)
def draw_growth(selected, font=13):
    """Chart 5: growth of the number of cottages per region since 2005."""
    selected_region = region_of(selected)
    last = over_time[over_time["year"] == over_time["year"].max()]
    top2 = list(last.nlargest(2, "index")["region"])

    # grey for all regions, blue for the two fastest growing (their names are
    # written at the line end, so they don't need two different colours),
    # red for the region of the selected municipality
    colors = {region: MUTED for region in over_time["region"].unique()}
    for region in top2:
        colors[region] = DATA_BLUE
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

    for r in top2:
        fig.update_traces(line_width=2.5, selector=dict(name=r))

    if selected_region is not None:
        fig.update_traces(line_width=3.2, selector=dict(name=selected_region))

    priority = set(top2) | ({selected_region} if selected_region else set())
    fig.data = sorted(
        fig.data,
        key=lambda t: (t.name == selected_region, t.name in priority)
    )

    to_label = set(top2)
    if selected_region is not None:
        to_label.add(selected_region)
    # names at the line ends, from the highest line down. If a line ends very
    # close to the one above it, its name is moved one line further down, so the
    # names never lie on top of each other (e.g. Lapland 127 and Åland 124).
    labels = last[last["region"].isin(to_label)].sort_values("index", ascending=False)
    previous_value, shift = None, 0
    for _, row in labels.iterrows():
        if previous_value is not None and previous_value - row["index"] < 5:
            shift -= font + 2
        else:
            shift = 0
        label = row["region"]
        if len(label) > 15:
            label = label.replace(" ", "<br>", 1)
        fig.add_annotation(
            x=row["year"], y=row["index"], text=f"<b>{label}</b>",
            xanchor="left", showarrow=False, xshift=4, yshift=shift,
            font=dict(color=TEXT, size=font),  # text in text colour, the line shows the colour
        )
        previous_value = row["index"]

    fig.add_vline(x=2019.5, line_dash="dot", line_color="#999999",
                  annotation_text="Series break", annotation_position="top left")
    fig = style_figure(fig, "Cottage growth by region since 2005", font)
    # fixed x axis 2005-2025: otherwise Plotly makes room for the region names
    # inside the chart and the axis runs on to 2080. The names go in the right margin.
    fig.update_xaxes(range=[2004.5, 2025.5])
    fig.update_layout(margin=dict(l=4*font, r=9*font, t=2.5*font, b=2*font))
    fig.update_xaxes(title=None, tickvals=[2005, 2015, 2025], tickformat="d")
    fig.update_yaxes(title_standoff=5)
    return fig


# ---------------------------------------------------------------------------
# Start the app and open it in the browser
# ---------------------------------------------------------------------------
def free_port():
    """Port 8050, or another free port if 8050 is already used (e.g. by a dashboard
    that is still running), so the app never fails to start."""
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", 8050)) != 0:  # nobody answers on 8050 -> free
            return 8050
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))  # port 0 = let Windows pick any free port
        return s.getsockname()[1]


if __name__ == "__main__":
    port = free_port()
    print(f"Dashboard: http://127.0.0.1:{port}  (close this window to stop it)")
    Timer(1, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    app.run(debug=False, port=port)
