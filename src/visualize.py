"""
visualize.py

Build the project's six visualizations with Plotly from the cleaned data.
Each figure is saved as an interactive HTML file and a static PNG in
figures/. build_site.py imports make_figures() to embed them in the web page.

    1. box_rating_groups      box plot        IMDb rating: Oscar winners vs other films
    2. scatter_noms_rating    scatter plot    nominations vs IMDb rating
    3. dumbbell_genres        dumbbell chart  genre mix: Oscar winners vs other films
    4. hist_runtime           histogram       running time: Oscar winners vs other films
    5. line_rating_year       line chart      median rating by year for each group
    6. bar_top_films          bar chart       most-awarded films: nominations and wins

Usage:
    python src/visualize.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
FIGURES = ROOT / "figures"

FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"

# The comparison group is a neutral gray; Oscar winners are blue, and Best
# Picture winners a darker blue, so the same colors mean the same thing on
# every chart.
GROUPS = ["No Oscar", "Other Oscar winner", "Best Picture winner"]
GROUP_COLORS = {"No Oscar": "#9aa1ab", "Other Oscar winner": "#338ced",
                "Best Picture winner": "#0e3d7e"}
WINNER = "#338ced"
OTHER = "#9aa1ab"
NAVY = "#0e3d7e"
LIGHT = "#cce3fd"

MIN_FILMS_PER_GENRE = 8


def base_layout(fig: go.Figure, title: str, height: int = 520) -> go.Figure:
    """Shared look: white surface, quiet grid, left-aligned title."""
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 18, "color": "#191919"}},
        font={"family": FONT, "size": 13, "color": "#444444"},
        paper_bgcolor="white", plot_bgcolor="white",
        height=height, margin={"l": 70, "r": 30, "t": 80, "b": 60},
        hoverlabel={"bgcolor": "white", "font_size": 13, "font_family": FONT},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0,
                "title": None},
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc", ticks="outside", tickcolor="#cccccc")
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False, linecolor="#cccccc")
    return fig


def load():
    compared = pd.read_csv(CLEAN / "films_compared.csv")
    merged = pd.read_csv(CLEAN / "oscars_merged.csv")
    genres = (compared.dropna(subset=["genres"])
                      .assign(genre=lambda d: d["genres"].str.split(","))
                      .explode("genre"))
    return compared, merged, genres


def genre_shares(compared: pd.DataFrame, genres: pd.DataFrame, min_films: int) -> pd.DataFrame:
    """Share of films in each group that carry each genre."""
    counts = genres.groupby(["genre", "oscar_winner"]).size().unstack(fill_value=0)
    totals = compared.groupby("oscar_winner").size()
    shares = counts / totals
    shares = shares[(counts.sum(axis=1) >= min_films)]
    shares.columns = ["others" if not c else "winners" for c in shares.columns]
    shares["gap"] = shares["winners"] - shares["others"]
    return shares.sort_values("gap")


# ---------------------------------------------------------------- charts

def box_rating_groups(compared: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for group in GROUPS:
        d = compared[compared["group"] == group]
        fig.add_trace(go.Box(
            x=[group] * len(d), y=d["imdb_rating"], name=group, text=d["imdb_title"],
            customdata=d["imdb_year"], marker={"color": GROUP_COLORS[group], "size": 5, "opacity": 0.6},
            line={"color": GROUP_COLORS[group], "width": 2}, boxpoints="all", jitter=0.5,
            pointpos=0, showlegend=False,
            hovertemplate="<b>%{text}</b> (%{customdata})<br>IMDb %{y:.1f}<extra></extra>",
        ))
    fig = base_layout(fig, "IMDb rating by Oscar status")
    fig.update_yaxes(title="IMDb rating")
    fig.update_xaxes(title=None)
    return fig


def scatter_noms_rating(merged: pd.DataFrame) -> go.Figure:
    df = merged[merged["title_type"] == "movie"].copy()
    rng = np.random.default_rng(7)  # small sideways jitter so films with equal counts separate
    df["x"] = df["nominations"] + rng.uniform(-0.18, 0.18, len(df))
    size = 8 + 30 * np.sqrt(df["imdb_votes"] / df["imdb_votes"].max())
    fig = go.Figure()
    for is_bp, name, color in [(False, "Other Oscar winner", WINNER), (True, "Best Picture winner", NAVY)]:
        d = df[df["best_picture"] == is_bp]
        fig.add_trace(go.Scatter(
            x=d["x"], y=d["imdb_rating"], mode="markers", name=name,
            marker={"color": color, "size": size[d.index], "opacity": 0.8,
                    "line": {"color": "white", "width": 1.5}},
            text=d["title"], customdata=np.stack([d["nominations"], d["awards"], d["imdb_votes"]], axis=-1),
            hovertemplate="<b>%{text}</b><br>%{customdata[0]} nominations, %{customdata[1]} wins"
                          "<br>IMDb %{y:.1f} from %{customdata[2]:,.0f} votes<extra></extra>",
        ))
    for _, row in df[df["best_picture"]].iterrows():
        fig.add_annotation(x=row["x"], y=row["imdb_rating"], text=row["title"], showarrow=False,
                           yshift=-18, font={"size": 11, "color": "#333333"})
    fig = base_layout(fig, "Oscar nominations vs IMDb rating (bubble size = number of IMDb votes)")
    fig.update_xaxes(title="Oscar nominations", dtick=1, showgrid=True, gridcolor="#f2f2f2")
    fig.update_yaxes(title="IMDb rating", range=[5.5, 9.3])
    return fig


def dumbbell_genres(shares: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(  # connecting lines; None breaks the line between genres
        x=[v for a, b in zip(shares["others"], shares["winners"]) for v in (a, b, None)],
        y=[v for g in shares.index for v in (g, g, None)],
        mode="lines", line={"color": "#d5d9e0", "width": 3}, hoverinfo="skip", showlegend=False))
    for col, name, color in [("others", "Films without an Oscar", OTHER), ("winners", "Oscar winners", WINNER)]:
        fig.add_trace(go.Scatter(
            x=shares[col], y=shares.index, mode="markers", name=name,
            marker={"color": color, "size": 13, "line": {"color": "white", "width": 2}},
            hovertemplate=f"<b>%{{y}}</b><br>{name}: %{{x:.0%}}<extra></extra>"))
    height = max(440, 30 * len(shares) + 140)
    fig = base_layout(fig, "Share of films in each genre", height=height)
    fig.update_xaxes(title="Share of films in the group (a film can have up to 3 genres)",
                     tickformat=".0%", showgrid=True, gridcolor="#f2f2f2", rangemode="tozero")
    fig.update_yaxes(title=None, gridcolor="rgba(0,0,0,0)")
    return fig


def hist_runtime(compared: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for is_winner, name, color in [(False, "Films without an Oscar", OTHER), (True, "Oscar winners", WINNER)]:
        d = compared[(compared["oscar_winner"] == is_winner) & compared["runtime_min"].notna()]
        fig.add_trace(go.Histogram(
            x=d["runtime_min"], name=name, histnorm="percent",
            xbins={"start": 60, "end": 200, "size": 10},
            marker={"color": color, "line": {"color": "white", "width": 1}},
            hovertemplate=f"{name}<br>%{{x}} min: %{{y:.0f}}% of films<extra></extra>"))
    fig = base_layout(fig, "Running time")
    fig.update_layout(barmode="group", bargap=0.15, bargroupgap=0.05)
    fig.update_xaxes(title="Running time (minutes)", dtick=10)
    fig.update_yaxes(title="Share of films (%)")
    return fig


def line_rating_year(compared: pd.DataFrame) -> go.Figure:
    yearly = (compared.groupby(["imdb_year", "oscar_winner"])["imdb_rating"].median()
                      .unstack().sort_index())
    fig = go.Figure()
    for is_winner, name, color in [(True, "Oscar winners", WINNER), (False, "Films without an Oscar", OTHER)]:
        if is_winner not in yearly:
            continue
        fig.add_trace(go.Scatter(
            x=yearly.index, y=yearly[is_winner], name=name, mode="lines+markers",
            line={"color": color, "width": 2.5}, marker={"size": 9, "line": {"color": "white", "width": 2}},
            hovertemplate=f"{name}: %{{y:.1f}}<extra>%{{x}}</extra>"))
    fig = base_layout(fig, "Median IMDb rating by year")
    fig.update_xaxes(title=None, dtick=1)
    fig.update_yaxes(title="Median IMDb rating", range=[5, 9])
    fig.update_layout(hovermode="x unified")
    return fig


def bar_top_films(merged: pd.DataFrame, n: int = 12) -> go.Figure:
    top = (merged.sort_values(["awards", "nominations"], ascending=False).head(n)
                 .iloc[::-1])
    labels = top["title"] + " (" + top["year"].astype(str) + ")"
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=top["nominations"], orientation="h", name="Nominations",
                         marker={"color": LIGHT}, width=0.7,
                         hovertemplate="%{y}<br>%{x} nominations<extra></extra>"))
    fig.add_trace(go.Bar(y=labels, x=top["awards"], orientation="h", name="Wins",
                         marker={"color": WINNER}, width=0.4,
                         text=top["awards"].astype(str) + " of " + top["nominations"].astype(str),
                         textposition="outside", textfont={"size": 11, "color": "#444444"},
                         hovertemplate="%{y}<br>%{x} wins<extra></extra>"))
    height = max(440, 34 * len(top) + 140)
    fig = base_layout(fig, "The most-awarded films", height=height)
    fig.update_layout(barmode="overlay", legend_traceorder="normal")
    fig.update_xaxes(title="Oscars", dtick=2, showgrid=True, gridcolor="#f2f2f2")
    fig.update_yaxes(title=None, gridcolor="rgba(0,0,0,0)")
    return fig


def make_figures() -> dict:
    compared, merged, genres = load()
    min_films = MIN_FILMS_PER_GENRE if compared["oscar_winner"].sum() >= 40 else 4
    return {
        "box_rating_groups": box_rating_groups(compared),
        "scatter_noms_rating": scatter_noms_rating(merged),
        "dumbbell_genres": dumbbell_genres(genre_shares(compared, genres, min_films)),
        "hist_runtime": hist_runtime(compared),
        "line_rating_year": line_rating_year(compared),
        "bar_top_films": bar_top_films(merged),
    }


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    for name, fig in make_figures().items():
        fig.write_html(FIGURES / f"{name}.html", include_plotlyjs="cdn")
        fig.write_image(FIGURES / f"{name}.png", width=1100, height=fig.layout.height, scale=2)
        print(f"saved figures/{name}.html and .png")


if __name__ == "__main__":
    main()
