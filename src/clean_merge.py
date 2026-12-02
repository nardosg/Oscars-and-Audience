"""
clean_merge.py

Clean the downloaded IMDb data and the scraped Oscar data, match each Oscar
film to its IMDb entry by title and year, and save the results.

Inputs (data/raw/)
    title.basics.tsv.gz     IMDb non-commercial dataset (downloaded)
    title.ratings.tsv.gz    IMDb non-commercial dataset (downloaded)
    oscars_scraped.csv      produced by scrape_oscars.py

Outputs (data/clean/)
    imdb_movies_clean.csv   IMDb films around the Oscar years, with ratings
    oscars_clean.csv        one row per Oscar-winning film
    oscars_merged.csv       Oscar films joined to their IMDb data
    films_compared.csv      widely seen IMDb feature films (25,000+ votes) from the
                            Oscar years, flagged as Oscar winner / Best Picture or not
    unmatched_oscars.csv    Oscar films with no IMDb match, for review
    cleaning_report.txt     counts for every cleaning and matching step

Usage:
    python src/clean_merge.py
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

# Oscar categories include short films, so shorts are kept for matching.
MATCH_TITLE_TYPES = {"movie", "short", "tvMovie"}

# IMDb titles with very few votes are mostly obscure; dropping them keeps the
# cleaned file small without losing any Oscar winner.
MIN_IMDB_VOTES = 100

# The comparison group: feature films from the same years that many people
# have seen and rated, i.e. the films an Oscar winner competes with for
# attention. 25,000 votes is roughly the level of a wide or notable release.
MIN_VOTES_COMPARISON = 25_000


def normalize_title(title: str) -> str:
    """Lower-case, strip accents and punctuation, and drop a leading 'the'."""
    if not isinstance(title, str):
        return ""
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^the ", "", text)


def short_title(title: str) -> str:
    """The part of a title before a subtitle, e.g.
    'Birdman or (The Unexpected Virtue of Ignorance)' -> 'birdman'."""
    if not isinstance(title, str):
        return ""
    main = re.split(r"\s+or\s+\(|:|\s+\(|\s+-\s+", title, maxsplit=1)[0]
    return normalize_title(main)


# ---------------------------------------------------------------- Oscars

def clean_oscars(report: list) -> pd.DataFrame:
    df = pd.read_csv(RAW / "oscars_scraped.csv")
    report.append(f"Oscars raw: {len(df)} films, years {df['year'].min()}-{df['year'].max()}")

    df["title"] = df["title"].astype(str).str.strip()
    report.append("  trimmed spaces around titles")

    # The site only sends best_picture for the winner, so it is missing
    # (blank) for every other film. Blank means False.
    missing_bp = df["best_picture"].isna().sum()
    df["best_picture"] = df["best_picture"].fillna(False).astype(str).str.lower().eq("true")
    report.append(f"  filled {missing_bp} blank best_picture values with False; "
                  f"{df['best_picture'].sum()} Best Picture winners")

    for col in ["year", "awards", "nominations"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad = df[["year", "awards", "nominations"]].isna().any(axis=1)
    df = df[~bad]
    report.append(f"  removed {bad.sum()} rows with a non-numeric year, award or nomination count")

    impossible = df["awards"] > df["nominations"]
    df = df[~impossible]
    report.append(f"  removed {impossible.sum()} rows with more awards than nominations")

    dupes = df.duplicated(["title", "year"]).sum()
    df = df.drop_duplicates(["title", "year"])
    report.append(f"  removed {dupes} duplicate films")

    df[["year", "awards", "nominations"]] = df[["year", "awards", "nominations"]].astype(int)
    df["win_rate"] = df["awards"] / df["nominations"]
    report.append(f"Oscars clean: {len(df)} films")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- IMDb

def clean_imdb(first_year: int, last_year: int, report: list) -> pd.DataFrame:
    # IMDb marks missing values with \N, and titles can contain quote marks,
    # so quoting is turned off (quoting=3).
    basics = pd.read_csv(RAW / "title.basics.tsv.gz", sep="\t", dtype=str, na_values=["\\N"],
                         keep_default_na=False, quoting=3,
                         usecols=["tconst", "titleType", "primaryTitle", "originalTitle",
                                  "isAdult", "startYear", "runtimeMinutes", "genres"])
    report.append(f"IMDb raw: {len(basics):,} titles of every type")

    basics = basics[basics["titleType"].isin(MATCH_TITLE_TYPES) & (basics["isAdult"] == "0")]
    report.append(f"  kept {len(basics):,} films and short films (dropped TV series, "
                  f"episodes, games and adult titles)")

    basics["startYear"] = pd.to_numeric(basics["startYear"], errors="coerce")
    basics = basics[basics["startYear"].between(first_year - 2, last_year + 2)]
    report.append(f"  kept {len(basics):,} from {first_year - 2}-{last_year + 2}, "
                  f"the Oscar years plus two either side")

    ratings = pd.read_csv(RAW / "title.ratings.tsv.gz", sep="\t", dtype={"tconst": str})
    movies = basics.merge(ratings, on="tconst", how="inner")
    report.append(f"  {len(movies):,} of them have IMDb ratings")

    movies = movies[movies["numVotes"] >= MIN_IMDB_VOTES]
    report.append(f"  kept {len(movies):,} with at least {MIN_IMDB_VOTES} votes")

    movies["runtimeMinutes"] = pd.to_numeric(movies["runtimeMinutes"], errors="coerce")
    report.append(f"  {movies['runtimeMinutes'].isna().sum()} have no runtime and "
                  f"{movies['genres'].isna().sum()} no genre (left as missing)")

    movies = movies.drop(columns="isAdult").rename(columns={
        "titleType": "title_type", "primaryTitle": "imdb_title",
        "originalTitle": "imdb_original_title", "startYear": "imdb_year",
        "runtimeMinutes": "runtime_min", "averageRating": "imdb_rating", "numVotes": "imdb_votes"})
    movies["imdb_year"] = movies["imdb_year"].astype(int)
    report.append(f"IMDb clean: {len(movies):,} titles")
    return movies.reset_index(drop=True)


# ---------------------------------------------------------------- matching

def match(oscars: pd.DataFrame, imdb: pd.DataFrame, report: list):
    """Match each Oscar film to an IMDb title with the same normalized title,
    released within a year either side (IMDb uses the premiere year, which can
    differ from the awards year). Pass 1 uses full titles; pass 2 compares the
    main title before any subtitle. If several IMDb titles qualify, the one
    with the most votes wins."""
    base = imdb[["tconst", "imdb_year", "imdb_votes"]]
    passes = {
        "full title": (normalize_title, pd.concat([
            base.assign(key=imdb["imdb_title"].map(normalize_title)),
            base.assign(key=imdb["imdb_original_title"].map(normalize_title))])),
        "main title": (short_title, pd.concat([
            base.assign(key=imdb["imdb_title"].map(short_title)),
            base.assign(key=imdb["imdb_original_title"].map(short_title))])),
    }

    oscars = oscars.copy()
    oscars["tconst"] = pd.Series(pd.NA, index=oscars.index, dtype="object")
    for name, (keyfunc, keys) in passes.items():
        todo = oscars[oscars["tconst"].isna()]
        cand = (todo[["title", "year"]].assign(key=todo["title"].map(keyfunc))
                .reset_index().merge(keys.drop_duplicates(), on="key"))
        gap = (cand["year"] - cand["imdb_year"]).abs()
        cand = cand[gap <= 1].assign(gap=gap)
        best = (cand.sort_values(["imdb_votes", "gap"], ascending=[False, True])
                    .drop_duplicates("index").set_index("index")["tconst"])
        oscars.loc[best.index, "tconst"] = best
        report.append(f"Matching, {name}: {len(best)} films matched")

    matched = oscars["tconst"].notna()
    report.append(f"  total {matched.sum()} of {len(oscars)} Oscar films matched ({matched.mean():.0%})")

    unmatched = oscars[~matched]
    merged = oscars[matched].merge(imdb, on="tconst", how="left", validate="one_to_one")
    report.append(f"Merged: {len(merged)} Oscar films with IMDb data "
                  f"({(merged['title_type'] == 'short').sum()} are short films)")
    return merged, unmatched


def comparison_group(imdb: pd.DataFrame, merged: pd.DataFrame, report: list) -> pd.DataFrame:
    """Widely rated feature films from the Oscar years, flagged by Oscar status."""
    years = merged["year"]
    films = imdb[(imdb["title_type"] == "movie")
                 & imdb["imdb_year"].between(years.min(), years.max())
                 & (imdb["imdb_votes"] >= MIN_VOTES_COMPARISON)].copy()
    winners = merged.set_index("tconst")
    films["oscar_winner"] = films["tconst"].isin(winners.index)
    films["best_picture"] = films["tconst"].map(winners["best_picture"]).fillna(False).astype(bool)
    films["oscars_won"] = films["tconst"].map(winners["awards"]).fillna(0).astype(int)

    films["group"] = np.select([films["best_picture"], films["oscar_winner"]],
                               ["Best Picture winner", "Other Oscar winner"], "No Oscar")
    left_out = merged[(merged["title_type"] == "movie") & ~merged["tconst"].isin(films["tconst"])]
    report.append(f"Comparison group: {len(films):,} feature films from {years.min()}-{years.max()} "
                  f"with {MIN_VOTES_COMPARISON:,}+ IMDb votes, {films['oscar_winner'].sum()} of them "
                  f"Oscar winners. The same vote rule applies to both groups, so "
                  f"{len(left_out)} lesser-known winning features ({', '.join(left_out['title'])}) are "
                  f"not in this comparison; short films are not either.")
    return films


def main() -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    oscars = clean_oscars(report)
    imdb = clean_imdb(int(oscars["year"].min()), int(oscars["year"].max()), report)
    merged, unmatched = match(oscars, imdb, report)
    compared = comparison_group(imdb, merged, report)

    imdb.to_csv(CLEAN / "imdb_movies_clean.csv", index=False)
    oscars.drop(columns="tconst", errors="ignore").to_csv(CLEAN / "oscars_clean.csv", index=False)
    merged.to_csv(CLEAN / "oscars_merged.csv", index=False)
    compared.to_csv(CLEAN / "films_compared.csv", index=False)
    unmatched[["title", "year", "awards", "nominations"]].to_csv(CLEAN / "unmatched_oscars.csv", index=False)
    (CLEAN / "cleaning_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
