"""
scrape_oscars.py

Scrape the "Oscar Winning Films: AJAX and Javascript" page on Scrape This Site
(https://www.scrapethissite.com/pages/ajax-javascript/), a sandbox site built
for practising web scraping, and save the films to data/raw/oscars_scraped.csv.

The page does not contain the films in its HTML. When a visitor clicks a year,
JavaScript requests that year's films from the server as JSON and draws the
table. This scraper:

  1. checks robots.txt before requesting anything
  2. downloads the page and reads which years it offers (the year links)
  3. requests each year's JSON the same way the page's JavaScript does,
     with ?ajax=true&year=<year>
  4. waits between requests and saves every film to a CSV

Usage:
    python src/scrape_oscars.py
"""

import re
import sys
import time
from pathlib import Path
from urllib import robotparser

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.scrapethissite.com"
PAGE_URL = BASE_URL + "/pages/ajax-javascript/"
USER_AGENT = "CSCE567-FinalProject/1.0 (student data visualization project)"
DELAY_SECONDS = 2

# Used only if the year links cannot be read from the page.
FALLBACK_YEARS = list(range(2010, 2016))

EXPECTED_FIELDS = {"title", "year", "nominations", "awards", "best_picture"}

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "oscars_scraped.csv"


def allowed_by_robots(url: str, session: requests.Session) -> bool:
    """Return True if robots.txt allows our User-Agent to fetch this URL."""
    try:
        response = session.get(BASE_URL + "/robots.txt", timeout=30)
    except requests.RequestException:
        print("Could not read robots.txt; continuing carefully.")
        return True
    if response.status_code != 200:
        print(f"robots.txt returned HTTP {response.status_code}; no rules to follow.")
        return True
    parser = robotparser.RobotFileParser()
    parser.parse(response.text.splitlines())
    return parser.can_fetch(USER_AGENT, url)


def find_years(html: str) -> list[int]:
    """Read the years offered by the page's year links."""
    soup = BeautifulSoup(html, "lxml")
    years = set()
    for link in soup.select("a.year-link"):
        text = link.get("id") or link.get_text(strip=True)
        if re.fullmatch(r"\d{4}", text or ""):
            years.add(int(text))
    return sorted(years)


def parse_year_json(data: list) -> pd.DataFrame:
    """Turn one year's JSON list into a DataFrame, checking its fields."""
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty JSON list of films.")
    missing = EXPECTED_FIELDS - set(data[0])
    if missing:
        raise ValueError(f"JSON is missing fields: {sorted(missing)}")
    return pd.DataFrame(data)[sorted(EXPECTED_FIELDS)]


def main() -> int:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    if not allowed_by_robots(PAGE_URL, session):
        print("robots.txt does not allow this page to be scraped. Stopping.")
        return 1

    print(f"Downloading {PAGE_URL}")
    page = session.get(PAGE_URL, timeout=30)
    page.raise_for_status()
    years = find_years(page.text)
    if not years:
        print("Could not read the year links; using the default years.")
        years = FALLBACK_YEARS
    print(f"Years on the page: {years}")

    frames = []
    for year in years:
        time.sleep(DELAY_SECONDS)
        response = session.get(PAGE_URL, params={"ajax": "true", "year": year}, timeout=30)
        response.raise_for_status()
        frame = parse_year_json(response.json())
        print(f"  {year}: {len(frame)} films")
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(data)} films to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
