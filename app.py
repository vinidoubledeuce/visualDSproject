"""
The Great Finnish "Mökki" Migration - interactive dashboard.

Run it with:  python3 app.py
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

# calendar: average of 2023, 2024 and 2025 for every road, week and weekday
traffic = daily.copy()
traffic["week"] = traffic["date"].dt.isocalendar().week  # week of the year, 1-53
traffic["weekday"] = traffic["date"].dt.dayofweek       # 0 = Monday ... 6 = Sunday
traffic = traffic.groupby(["road", "week", "weekday"], as_index=False)[
    ["leaving", "returning"]].mean()
# net flow: positive = more cars leaving Helsinki, negative = more cars coming back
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
PERIODS = ["<1920", "1920-39", "1940-59", "1960s", "1970s",
           "1980s", "1990s", "2000s", "2010s", "2020-25"]

HEATS = ["Wood", "Electricity", "Other heating", "Unknown / none"]
HEAT_COLORS = {
    "Wood": "#f47230",           # orange = fire
    "Electricity": "#257de0",    # blue
    "Other heating": "#00b894",  # aqua
    "Unknown / none": "#9c9c9c", # grey = no information
}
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
    nothing selected = Nordic blue; selected = big red dot, same region = light blue, rest = grey."""
    selected_region = region_of(selected)
    data = data.copy()
    data["draw_order"] = (data["region"] == selected_region) * 1 + (data["code"] == selected) * 2
    data = data.sort_values("draw_order")
    colors, sizes = [], []
    for code, region in zip(data["code"], data["region"]):
        if selected is None:
            colors.append("#3b82c4")  # Nordic blue when nothing is selected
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
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Arial"),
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

app = Dash(__name__, title="Mökki dashboard", assets_folder=os.path.join(BASE, "assets"))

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
                allow_direct_input=False,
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
            html.Button("Clear selection", id="reset", style={"display": "none"}),
        ]),
    ],
)

charts = html.Div(
    style={"display": "grid", "gridTemplateColumns": "1.1fr 1fr 1fr", "gap": "10px",
           "marginTop": "10px"},
    children=[
        # the map is in the first column and spans all three rows
        html.Div(dcc.Graph(id="map", style={"height": MAP_HEIGHT}, config=MAP_CONFIG),
                 style={**CARD, "gridRow": "span 3"}),
        # row 1
        html.Div(dcc.Graph(id="summer", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        html.Div(dcc.Graph(id="bars", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        # row 2
        html.Div(dcc.Graph(id="size", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        html.Div(dcc.Graph(id="growth", style={"height": CHART_HEIGHT}, config=CHART_CONFIG),
                 style=CARD),
        # row 3: the traffic calendar, spanning the two chart columns
        html.Div(style={**CARD, "gridColumn": "span 2"}, children=[
            dcc.RadioItems(id="road", options=ROADS, value=ROADS[0], inline=True,
                           inputStyle={"marginRight": "4px", "marginLeft": "12px"},
                           style={"fontSize": "13px"}),
            dcc.Graph(id="traffic", style={"height": "calc(24vh - 20px)"},
                      config=CHART_CONFIG),
        ]),
    ],
)

app.layout = html.Div(
    style={"fontFamily": "Arial", "color": TEXT, "background": "#f4f5f7",
           "padding": "8px 16px 8px 16px"},
    children=[
        html.H2("The Great Finnish \"Mökki\" Migration", style={"margin": "0"}),
        html.P(
            "Finland has almost half a million summer cottages (mökki). "
            "Where are they, where does the population double in summer, and how did they change?",
            style={"margin": "2px 0 2px 0"},
        ),
        html.P(
            "How to use: the filters below change the cottage charts. "
            "Click a municipality on the map (or a dot in the scatter plot) to compare it with Finland.",
            style={"margin": "0 0 8px 0", "fontSize": "13px", "color": "#777777",
                   "fontStyle": "italic"},
        ),
        controls,
        html.Div(id="summary", style={"margin": "8px 0 0 4px", "fontSize": "15px"}),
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
    if not heats:
        return empty_figure("Where are the cottages?")
    data = count_per_municipality(filter_cottages(period_range, heats))
    data["is_selected"] = data["code"] == selected
    data = data.sort_values("is_selected")
    label = {"buildings": "Cottages",
             "per_100": "Cottages per<br>100 residents",
             "summer_per_100": "Summer residents<br>per 100 residents"}[measure]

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
    fig.update_layout(coloraxis_colorbar=dict(title=dict(text=label, side="top"),
                                              len=0.4, thickness=15, y=0.95, yanchor="top",
                                              x=0.98, xanchor="right"))
    fig.update_layout(uirevision="keep zoom")
    style_figure(fig, "Where are the cottages? (scroll to zoom, drag to move)")
    fig.update_layout(margin=dict(l=5, r=5, t=45, b=5), dragmode="pan")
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
        labels={"population": "Permanent residents (log scale)",
                "summer_per_100": "Summer residents per 100 residents",
                "summer_residents": "Summer residents", "region": "Region"},
        custom_data=["code"],
    )
    fig.update_traces(marker=dict(color=colors, size=sizes, opacity=0.85,
                                  line=dict(color="white", width=1)))
    fig.add_hline(y=100, line_dash="dot", line_color="#777777",
                  annotation_text="population doubles in summer",
                  annotation_position="top right")
    return style_figure(fig, "Summer residents (estimate from cottage owners, 2024)")


@callback(Output("traffic", "figure"), Input("road", "value"))
def draw_traffic(road):
    """Chart 6: calendar heatmap of cars leaving / returning to Helsinki."""
    data = traffic[traffic["road"] == road]
    net = data.pivot(index="weekday", columns="week", values="net")
    leaving = data.pivot(index="weekday", columns="week", values="leaving")
    returning = data.pivot(index="weekday", columns="week", values="returning")

    biggest = np.percentile(net.abs().values, 95)
    fig = px.imshow(
        net, x=list(net.columns), y=WEEKDAYS, aspect="auto",
        color_continuous_scale="RdBu_r",
        range_color=[-biggest, biggest],
    )
    fig.update_traces(
        customdata=np.dstack([leaving.values, returning.values]),
        hovertemplate="Week %{x}, %{y}<br>Leaving Helsinki: %{customdata[0]:,.0f} cars"
                      "<br>Coming back: %{customdata[1]:,.0f} cars<extra></extra>",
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
        title="Cars per day<br>red: leaving<br>blue: coming back", len=1))
    fig = style_figure(fig, "Traffic out of and back into Helsinki (average 2023-2025)")
    fig.update_xaxes(title=None)
    fig.update_yaxes(showgrid=False, title=None)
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
    lines = pd.concat(lines, ignore_index=True)
    lines["avg_size"] = lines["floor_area"] / lines["buildings"]
    lines["order"] = lines["built"].map(PERIODS.index)
    lines = lines.sort_values("order")

    line_colors = {"Finland": "#257de0"}  # deep blue for Finland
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
    fig.update_yaxes(rangemode="tozero")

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
    last = over_time[over_time["year"] == over_time["year"].max()]
    top2 = list(last.nlargest(2, "index")["region"])

    colors = {region: MUTED for region in over_time["region"].unique()}
    if len(top2) >= 1:
        colors[top2[0]] = "#257de0"
    if len(top2) >= 2:
        colors[top2[1]] = "#00a896"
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
    for _, row in last[last["region"].isin(to_label)].iterrows():
        fig.add_annotation(
            x=row["year"], y=row["index"], text=f"<b>{row['region']}</b>",
            xanchor="left", showarrow=False, xshift=4,
            font=dict(color=colors[row["region"]], size=11),
        )

    fig.add_vline(x=2019.5, line_dash="dot", line_color="#999999",
                  annotation_text="break in statistics", annotation_position="top left")
    fig = style_figure(fig, "Regional cottage growth since 2005 (2005 = 100)")
    fig.update_layout(margin=dict(r=115))
    return fig


# ---------------------------------------------------------------------------
# Start the app and open it in the browser
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    Timer(1, lambda: webbrowser.open("http://127.0.0.1:8050")).start()
    app.run(debug=False, port=8050)