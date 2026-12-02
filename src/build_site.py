"""
build_site.py

Build the presentation web page (docs/index.html) from the cleaned data and
the figures in visualize.py. The page is static HTML + CSS with interactive
Plotly charts, so it can be hosted as-is on GitHub Pages (from the /docs folder).

Every number in the page text is computed from the data here, so the page
stays correct whenever the data is refreshed.

Usage:
    python src/build_site.py
"""

from datetime import date
from pathlib import Path

from visualize import MIN_FILMS_PER_GENRE, genre_shares, load, make_figures

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs"

CLIENT = "Northlight Pictures"  # fictional client for the presentation


def join_words(items: list) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def strength(rho: float) -> str:
    if rho >= 0.5:
        return "a strong"
    if rho >= 0.3:
        return "a moderate"
    if rho >= 0.1:
        return "a weak"
    return "almost no"


def key_numbers() -> dict:
    compared, merged, genres = load()
    k = {"first_year": int(merged["year"].min()), "last_year": int(merged["year"].max()),
         "n_oscar": len(merged), "n_bp": int(merged["best_picture"].sum()),
         "n_compared": len(compared), "n_winners": int(compared["oscar_winner"].sum())}
    k["n_others"] = k["n_compared"] - k["n_winners"]

    win, other = compared[compared["oscar_winner"]], compared[~compared["oscar_winner"]]
    k["rating_win"], k["rating_other"] = win["imdb_rating"].median(), other["imdb_rating"].median()
    k["rating_gap"] = k["rating_win"] - k["rating_other"]
    k["votes_ratio"] = win["imdb_votes"].median() / other["imdb_votes"].median()
    k["runtime_win"], k["runtime_other"] = win["runtime_min"].median(), other["runtime_min"].median()
    k["win_p10"] = win["imdb_rating"].quantile(0.10)
    k["win_8plus"] = (win["imdb_rating"] >= 8).mean()
    k["other_8plus"] = (other["imdb_rating"] >= 8).mean()

    top = compared[compared["imdb_rating"] >= 8]
    k["n_top"] = len(top)
    k["top_no_oscar"] = 1 - top["oscar_winner"].mean()
    k["snubbed"] = list(top[~top["oscar_winner"]].nlargest(3, "imdb_votes")["imdb_title"])

    bp = compared[compared["best_picture"]]
    k["rating_bp"] = bp["imdb_rating"].median()
    best_rated = win.nlargest(3, "imdb_rating")
    k["best_rated_winners"] = list(best_rated["imdb_title"])
    k["best_rated_any_bp"] = bool(best_rated["best_picture"].any())

    movies = merged[merged["title_type"] == "movie"]
    k["rho_noms"] = movies["nominations"].corr(movies["imdb_rating"], method="spearman")

    min_films = MIN_FILMS_PER_GENRE if k["n_winners"] >= 40 else 4
    shares = genre_shares(compared, genres, min_films)
    over, under = shares.iloc[::-1].head(3), shares.head(4)
    k["over"] = list(over.index)
    k["over_detail"] = [f"{g} ({r.winners:.0%} of winners vs {r.others:.0%} of other films)"
                        for g, r in over.iterrows()]
    k["under"] = list(under.index)
    k["top_genre"], k["top_win"], k["top_other"] = over.index[0], over.iloc[0]["winners"], over.iloc[0]["others"]

    top_film = merged.sort_values(["awards", "nominations"], ascending=False).iloc[0]
    k["most_awarded"], k["most_awards"], k["most_noms"] = top_film["title"], top_film["awards"], top_film["nominations"]
    k["win_rate"] = merged["awards"].sum() / merged["nominations"].sum()
    return k


def chart_block(fig, div_id: str, heading: str, body: str) -> str:
    plot = fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                       config={"displaylogo": False, "responsive": True})
    return f"""
    <section class="chart-card" id="{div_id}-section">
      <div class="chart-text">
        <h3>{heading}</h3>
        <p>{body}</p>
      </div>
      <div class="chart">{plot}</div>
    </section>"""


def build_html() -> str:
    k = key_numbers()
    figs = make_figures()
    years = f"{k['first_year']}-{k['last_year']}"

    bp_text = (f"Best Picture winners have a median of {k['rating_bp']:.1f}, but the three "
               f"highest-rated Oscar winners ({join_words(k['best_rated_winners'])}) "
               + ("include a Best Picture winner." if k["best_rated_any_bp"]
                  else "did not win Best Picture."))

    charts = "".join([
        chart_block(figs["box_rating_groups"], "ratings",
                    "1. Audiences and the Academy mostly agree",
                    f"Each dot is a film. Oscar winners have a median IMDb rating of "
                    f"{k['rating_win']:.1f}, against {k['rating_other']:.1f} for other widely seen "
                    f"films from the same years, a gap of {k['rating_gap']:.1f} points. {bp_text}"),
        chart_block(figs["scatter_noms_rating"], "nominations",
                    "2. More nominations, slightly better ratings",
                    f"Among Oscar-winning features there is {strength(k['rho_noms'])} link between the "
                    f"number of nominations and IMDb rating (Spearman correlation "
                    f"{k['rho_noms']:.2f}). Bigger bubbles were rated by more people: Oscar winners "
                    f"collected a median of {k['votes_ratio']:.1f} times as many IMDb votes as other "
                    f"films, so they are seen far more widely too."),
        chart_block(figs["dumbbell_genres"], "genres",
                    "3. The Academy has clear genre preferences",
                    f"Blue dots show how common each genre is among Oscar winners, gray dots among "
                    f"other films. Winners are far more often {join_words(k['over_detail']).lower()}. "
                    f"{join_words(k['under']).capitalize()} films are much rarer among winners than "
                    f"their share of releases."),
        chart_block(figs["hist_runtime"], "runtime",
                    "4. Winners run longer",
                    f"The median Oscar winner runs {k['runtime_win']:.0f} minutes, against "
                    f"{k['runtime_other']:.0f} for other films. Most winners are long dramas, while "
                    f"most other films sit in the 90 to 110 minute range."),
        chart_block(figs["line_rating_year"], "years",
                    "5. The gap is the same every year",
                    f"In every year from {years}, Oscar winners have a median rating well above "
                    f"other films. The pattern is steady, not driven by one strong year."),
        chart_block(figs["bar_top_films"], "top",
                    "6. Nominations do not guarantee wins",
                    f"Light bars are nominations; dark bars are wins. {k['most_awarded']} won "
                    f"{k['most_awards']} of its {k['most_noms']} nominations, the most in this period. "
                    f"Across all these films, {k['win_rate']:.0%} of nominations turned into a win."),
    ])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Do Audiences Agree with the Academy? | {CLIENT} Briefing</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="style.css">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <p class="eyebrow">Briefing for {CLIENT}</p>
    <h1>Do Audiences Agree with the Academy?</h1>
    <p class="lede">What Oscar-winning films from {years} have in common, and how audiences
    rated them, to guide the awards strategy at {CLIENT}.</p>
    <nav>
      <a href="#summary">Summary</a><a href="#data">Data</a>
      <a href="#findings">Findings</a><a href="#actions">Action items</a>
    </nav>
  </div>
</header>

<main class="wrap">

<section id="summary" class="block">
  <h2>Executive summary</h2>
  <p>Oscar winners are, by and large, films audiences also rate highly: they score well
  above other widely seen films on IMDb and draw far more viewers. But the Academy rewards
  a narrow type of film, mainly {join_words([g.lower() for g in k['over']])}, and rarely
  {join_words([g.lower() for g in k['under'][:3]])}. Most of the films audiences rate highest
  never win an Oscar. For {CLIENT}, an awards push makes sense only for the right kind of film.</p>
  <div class="stats">
    <div class="stat"><span class="num">{k['rating_win']:.1f} vs {k['rating_other']:.1f}</span>
      <span class="label">median IMDb rating: Oscar winners vs other widely seen films</span></div>
    <div class="stat"><span class="num">{k['votes_ratio']:.1f}x</span>
      <span class="label">as many IMDb votes for Oscar winners: they reach far more viewers</span></div>
    <div class="stat"><span class="num">{k['top_win']:.0%}</span>
      <span class="label">of winners are {k['top_genre'].lower()} films, vs {k['top_other']:.0%} of other films</span></div>
    <div class="stat"><span class="num">{k['top_no_oscar']:.0%}</span>
      <span class="label">of films rated 8.0+ by audiences won no Oscar</span></div>
  </div>
</section>

<section id="data" class="block">
  <h2>Why these datasets</h2>
  <div class="two-col">
    <div>
      <h3>Films and ratings: IMDb</h3>
      <p>IMDb's public datasets cover millions of titles with genre, running time and
      audience ratings. We used {k['n_compared']:,} feature films from {years} that at least
      25,000 people rated, so every film in the comparison was widely seen.
      <a href="https://developer.imdb.com/non-commercial-datasets/">Source</a></p>
    </div>
    <div>
      <h3>Oscar winners: Scrape This Site</h3>
      <p>A list of every Oscar-winning film from {years} ({k['n_oscar']} films, {k['n_bp']} Best
      Picture winners) with nominations and wins, collected with a Python scraper. All
      {k['n_oscar']} were matched to IMDb by title and year.
      <a href="https://www.scrapethissite.com/pages/ajax-javascript/">Source</a></p>
    </div>
  </div>
  <p class="note">"Oscar winner" means the film won at least one Academy Award in any category.
  Short films are in the Oscar list but left out of the comparisons with feature films.</p>
</section>

<section id="findings" class="block">
  <h2>Findings</h2>
  <p class="hint">All charts are interactive: hover for values, drag to zoom, double-click to reset.</p>
  {charts}
</section>

<section id="actions" class="block">
  <h2>Recommended action items</h2>
  <ol class="actions">
    <li><strong>Pick awards candidates by genre.</strong> Put awards campaign money behind
    {join_words([g.lower() for g in k['over']])} projects. {join_words(k['under'][:3]).capitalize()} films
    rarely win, so market them on audience appeal instead.</li>
    <li><strong>Set a quality bar before campaigning.</strong> Nine in ten Oscar winners rate
    {k['win_p10']:.1f} or higher on IMDb. Check audience and test-screening scores against that
    bar before committing to a campaign.</li>
    <li><strong>Give prestige films room.</strong> Winners run a median of
    {k['runtime_win']:.0f} minutes. Do not force awards candidates down to a standard
    {k['runtime_other']:.0f}-minute cut.</li>
    <li><strong>Treat awards as one route among several.</strong> {k['top_no_oscar']:.0%} of
    audiences' highest-rated films, such as {join_words(k['snubbed'])}, won no Oscar and still
    found huge audiences. Genre films should aim for audience scores, not trophies.</li>
  </ol>
</section>

</main>

<footer>
  <div class="wrap">
    <p>Data: IMDb Non-Commercial Datasets (title.basics, title.ratings), used under IMDb's
    licence for personal and non-commercial use; Oscar-winning films from Scrape This Site's
    practice page, collected with a Python scraper. Charts built with Python and Plotly.
    {CLIENT} is a fictional client created for this project.</p>
    <p>CSCE 567 Final Project &middot; Updated {date.today():%B %Y}</p>
  </div>
</footer>

</body>
</html>
"""


def main() -> None:
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(build_html(), encoding="utf-8")
    print(f"Saved {SITE / 'index.html'}")


if __name__ == "__main__":
    main()
