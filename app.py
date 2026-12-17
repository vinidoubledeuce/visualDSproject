"""
The Great Finnish "Mökki" Migration - interactive dashboard.

Run it with:  python app.py
It opens the dashboard in the browser (http://127.0.0.1:8050).
The data in data/ is created by prepare_data.py.
"""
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
# axis labels for the periods: long ones on two lines, so they fit without turning sideways
PERIOD_TICKS = ["-1920", "1921<br>-39", "1940<br>-59", "'60s", "'70s",
                "'80s", "'90s", "'00s", "'10s", "2020<br>-25"]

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
    return html.Span([square, heat])


def style_figure(fig, title):
    """Same simple look for every chart: white background, light grid, small margins."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        font=dict(family="Arial", size=12, color=TEXT),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=50, r=15, t=35, b=35),
        legend_title_text="",
        dragmode=False,  # dragging the mouse does nothing (no box zoom / box select)
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Arial"),
    )
    # fixedrange=True: the axes cannot be zoomed or moved
    fig.update_xaxes(showgrid=False, linecolor="#999999", fixedrange=True)
    fig.update_yaxes(gridcolor="#eeeeee", linecolor="#999999", fixedrange=True)
    return fig


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
# minHeight 0: lets a card shrink to the space the grid gives it (otherwise a
# chart could push the card taller than its grid row)
CARD = {"background": "white", "border": "1px solid #e3e3e3", "borderRadius": "6px",
        "padding": "6px", "minHeight": "0"}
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
</head>
<body style="margin: 0; background: #f4f5f7">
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
    # flexShrink 0: the filter box keeps its height on a small screen
    style={**CARD, "display": "flex", "gap": "40px", "alignItems": "center",
           "padding": "10px 20px", "flexShrink": "0"},
    children=[
        html.Div(style={"flex": "4"}, children=[
            html.B("Year of construction"),
            dcc.RangeSlider(
                id="years", min=0, max=len(PERIODS) - 1, step=1,
                value=[0, len(PERIODS) - 1],
                # small labels, so the ten periods don't run into each other
                marks={i: {"label": label, "style": {"fontSize": "10px"}}
                       for i, label in enumerate(PERIODS)},
                allow_direct_input=False,
            ),
        ]),
        html.Div(style={"flex": "3"}, children=[
            html.B("Heat source"),
            # each tick box shows the colour of its heat source in the bar chart,
            # so the filter is also the legend (the bar chart needs no legend)
            dcc.Checklist(
                id="heats", value=HEATS, inline=True,
                options=[{"label": color_label(heat), "value": heat} for heat in HEATS],
                inputStyle={"marginRight": "4px", "marginLeft": "12px"},
            ),
        ]),
        html.Div(style={"flex": "2"}, children=[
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
        html.Div(children=[
            html.Div(id="selected-text", style={"marginBottom": "4px"}),
            html.Button("Clear selection", id="reset", style={"display": "none"}),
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
        html.Div(dcc.Graph(id="map", style=FILL, config=MAP_CONFIG),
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
                           style={"fontSize": "13px"}),
            dcc.Graph(id="traffic", style={"flex": "1", "minHeight": "0"},
                      config=CHART_CONFIG),
        ]),
    ],
)

# The page is exactly as high as the browser window (100vh) and is a column:
# title, filters and summary take what they need, the charts get the rest (flex 1).
# So the dashboard always fits on one screen, on a laptop and on a big monitor.
app.layout = html.Div(
    style={"fontFamily": "Arial", "color": TEXT, "background": "#f4f5f7",
           "padding": "8px 16px", "height": "100vh", "boxSizing": "border-box",
           "display": "flex", "flexDirection": "column", "gap": "6px"},
    children=[
        html.Div([
            html.H2("The Great Finnish \"Mökki\" Migration",
                    style={"margin": "0", "display": "inline", "marginRight": "12px"}),
            html.Span("Almost half a million Finnish summer cottages: "
                      "where are they, who are the summer residents, and how did they change?"),
        ]),
        controls,
        html.Div(style={"display": "flex", "justifyContent": "space-between",
                        "fontSize": "14px", "margin": "0 4px"}, children=[
            # one line that says what is shown right now -> every filter change is visible here
            html.Div(id="summary"),
            html.Span("Filters change the cottage map, the bars and the size chart. "
                      "Click a municipality on the map or a dot to compare it with Finland.",
                      style={"color": "#555555"}),
        ]),
        # no loading overlay around the charts: it greyed out ALL charts on every
        # filter change, even the ones that did not change (the charts are fast anyway)
        charts,
        html.P(
            "Data: Statistics Finland (building stock 2025, population 2025, "
            "summer residents 2024 from municipal key figures), "
            "road traffic counts: Fintraffic / Digitraffic (CC BY 4.0), "
            "borders based on National Land Survey of Finland. "
            "Cottages = '02 Free-time residential buildings'. "
            "Cottages with unknown year of construction (0.2 %) are not shown.",
            style={"fontSize": "11px", "color": "#777777", "margin": "0"},
        ),
        dcc.Store(id="selected", data=None),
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
    fig.update_geos(fitbounds="geojson", visible=False, projection_type="mercator")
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
    title = ("Where do many summer residents stay? (2024)" if measure == "summer_per_100"
             else "Where are the cottages?")
    style_figure(fig, f"{title}<br>"
                      "<span style='font-size:11px'>scroll to zoom, drag to move</span>")
    fig.update_layout(margin=dict(l=5, r=5, t=50, b=70), dragmode="pan")
    return fig


@callback(Output("summer", "figure"), Input("selected", "data"))
def draw_summer(selected):
    """Chart 2: residents vs. summer residents per 100 residents (2024)."""
    data = municipalities[municipalities["summer_per_100"].notna()]
    data, colors, sizes = highlight_dots(data, selected)

    fig = px.scatter(
        data, x="population", y="summer_per_100", log_x=True,
        hover_name="municipality",
        hover_data={"region": True, "population": ":,.0f",
                    "summer_residents": ":,.0f", "summer_per_100": ":.0f"},
        labels={"population": "Permanent residents 2025 (log scale)",
                # short axis title (the chart title already says "summer residents")
                "summer_per_100": "per 100 residents",
                "summer_residents": "Summer residents", "region": "Region"},
        custom_data=["code"],
    )
    fig.update_traces(marker=dict(color=colors, size=sizes, opacity=0.85,
                                  line=dict(color="white", width=1)))
    fig.add_hline(y=100, line_dash="dot", line_color="#777777",
                  # 100 = as many summer residents as permanent residents
                  # (we don't know if they are all there at the same time)
                  annotation_text="summer residents = residents",
                  annotation_position="top right")
    return style_figure(fig, "Summer residents (2024 estimate)")


@callback(Output("traffic", "figure"), Input("road", "value"))
def draw_traffic(road):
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
        color_continuous_scale="BrBG",
        color_continuous_midpoint=0,
        range_color=[-biggest, biggest],
    )
    fig.update_traces(
        customdata=np.dstack([leaving.values, returning.values]),
        hovertemplate="Week %{x}, %{y}<br>Leaving Helsinki: %{customdata[0]:,.0f} vehicles"
                      "<br>Coming back: %{customdata[1]:,.0f} vehicles<extra></extra>",
    )
    fig.add_annotation(
        x=25, y=0, yref="paper",
        text="<b>Midsummer</b>",
        showarrow=True, arrowhead=2, arrowsize=0.8, arrowwidth=1.2,
        arrowcolor="#333333",
        ax=0, ay=18,
        font=dict(size=11, color="#333333"),
    )
    fig.update_xaxes(
        side="top",
        tickvals=[1, 5, 9, 14, 18, 22, 27, 31, 36, 40, 44, 49],
                     ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])

    fig.update_layout(coloraxis_colorbar=dict(
        title="More vehicles", len=1, thickness=10,
        # say in words what the two ends of the colour scale mean
        # (the exact numbers are in the hover box of every cell)
        tickvals=[-biggest, biggest], ticktext=["coming<br>back", "leaving"]))
    fig = style_figure(fig, "Vehicles out of and back into Helsinki (average 2023-2025)")
    fig.update_xaxes(title=None)
    # all seven weekday names (Plotly would otherwise skip some when the chart is small)
    fig.update_yaxes(showgrid=False, title=None, tickmode="array", tickvals=WEEKDAYS,
                     tickfont_size=10)
    fig.update_layout(margin=dict(t=60, b=35))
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
    if data.empty:  # e.g. a small municipality has no cottages of this kind
        return empty_figure(f"When were the cottages built? ({name_of(selected)})",
                            "No cottages match these filters")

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
    # no legend: the colours are shown in the heat-source tick boxes at the top
    fig.update_layout(bargap=0.15, barmode="overlay", showlegend=False)
    fig = style_figure(fig, f"When were the cottages built? ({name_of(selected)})")
    # flat (not sideways) period labels, long ones on two lines
    fig.update_xaxes(tickvals=PERIODS, ticktext=PERIOD_TICKS, tickangle=0,
                     tickfont_size=10, title=None)
    return fig


@callback(
    Output("size", "figure"),
    Input("years", "value"),
    Input("heats", "value"),
    Input("selected", "data"),
)
def draw_size(period_range, heats, selected):
    """Chart 4: average floor area of a cottage by year of construction."""
    if not heats:
        return empty_figure("Average cottage size by construction period")
    data = filter_cottages(period_range, heats)
    first, last = period_range
    chosen_periods = PERIODS[first:last + 1]

    def one_line(df, name):
        """Average size per period. A period without cottages stays empty (NaN),
        so the line has a gap there instead of jumping over it."""
        sums = df.groupby("built")[["buildings", "floor_area"]].sum()
        sums = sums.reindex(chosen_periods).reset_index()
        sums["area"] = name
        return sums

    lines = [one_line(data, "Finland")]
    if selected is not None:
        lines.append(one_line(data[data["code"] == selected], name_of(selected)))
    lines = pd.concat(lines, ignore_index=True)
    lines["avg_size"] = lines["floor_area"] / lines["buildings"]
    if lines["avg_size"].isna().all():
        return empty_figure("Average cottage size by construction period",
                            "No cottages match these filters")

    line_colors = {"Finland": DATA_BLUE}
    if selected is not None:
        line_colors[name_of(selected)] = HIGHLIGHT

    fig = px.line(
        lines, x="built", y="avg_size", color="area", markers=True,
        category_orders={"built": PERIODS},
        color_discrete_map=line_colors,
        hover_data={"buildings": ":,.0f", "avg_size": ":.0f"},
        labels={"built": "Year of construction", "avg_size": "Average floor area (m²)",
                "buildings": "Cottages", "area": ""},
    )
    fig.update_traces(line_width=2, marker_size=8)
    # start at 0 and leave room above the highest point for its label
    fig.update_yaxes(range=[0, lines["avg_size"].max() * 1.3])

    # label the smallest and the largest average size of the Finland line.
    # The label hangs on a short line (arrow) below / above the point, so it does
    # not sit on top of the chart line.
    finland = lines[lines["area"] == "Finland"]
    smallest = finland.loc[finland["avg_size"].idxmin()]
    largest = finland.loc[finland["avg_size"].idxmax()]
    if smallest["built"] == largest["built"]:
        # only one period chosen: one label instead of "smallest" and "largest"
        fig.add_annotation(x=largest["built"], y=largest["avg_size"],
                           text=f"{largest['avg_size']:.0f} m²",
                           showarrow=True, arrowhead=0, ax=0, ay=-22)
    else:
        fig.add_annotation(x=smallest["built"], y=smallest["avg_size"],
                           text=f"smallest: {smallest['avg_size']:.0f} m²",
                           showarrow=True, arrowhead=0, ax=0, ay=28)    # 28 px below
        fig.add_annotation(x=largest["built"], y=largest["avg_size"],
                           text=f"largest: {largest['avg_size']:.0f} m²",
                           showarrow=True, arrowhead=0, ax=-30, ay=-22, xanchor="right")

    fig = style_figure(fig, "Average cottage size by construction period")
    fig.update_xaxes(tickvals=PERIODS, ticktext=PERIOD_TICKS, tickangle=0,
                     tickfont_size=10, title=None)
    # a legend only when there are two lines (Finland + the selected municipality)
    fig.update_layout(showlegend=selected is not None,
                      # inside the chart, top left (the empty corner above the line)
                      legend=dict(orientation="h", x=0.01, y=0.99, yanchor="top",
                                  bgcolor="rgba(255,255,255,0.8)"))
    return fig


@callback(Output("growth", "figure"), Input("selected", "data"))
def draw_growth(selected):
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
    # close to the one above it, its name is moved 12 px further down, so the
    # names never lie on top of each other (e.g. Lapland 127 and Åland 124).
    labels = last[last["region"].isin(to_label)].sort_values("index", ascending=False)
    previous_value, shift = None, 0
    for _, row in labels.iterrows():
        if previous_value is not None and previous_value - row["index"] < 5:
            shift -= 12
        else:
            shift = 0
        fig.add_annotation(
            x=row["year"], y=row["index"], text=f"<b>{row['region']}</b>",
            xanchor="left", showarrow=False, xshift=4, yshift=shift,
            font=dict(color=TEXT, size=11),  # text in text colour, the line shows the colour
        )
        previous_value = row["index"]

    fig.add_vline(x=2019.5, line_dash="dot", line_color="#999999",
                  annotation_text="break in statistics", annotation_position="top left")
    fig = style_figure(fig, "Cottage growth by region since 2005")
    # fixed x axis 2005-2025: otherwise Plotly makes room for the region names
    # inside the chart and the axis runs on to 2080. The names go in the right margin.
    fig.update_xaxes(range=[2004.5, 2025.5])
    fig.update_layout(margin=dict(r=115))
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