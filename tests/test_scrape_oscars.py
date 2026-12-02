"""
Offline tests for the Oscar scraper's parsing steps. They use small samples
shaped like the real page and its JSON, so they run without a network.

Run with:  python -m pytest tests
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scrape_oscars import find_years, parse_year_json  # noqa: E402

PAGE_HTML = """
<html><body>
<a href="#" class="year-link" id="2015">2015</a>
<a href="#" class="year-link" id="2014">2014</a>
<a href="#" class="year-link" id="2010">2010</a>
<a href="/pages/">Back</a>
<table class="table"><tbody id="table-body"></tbody></table>
</body></html>
"""

YEAR_JSON = [
    {"title": "Spotlight ", "year": 2015, "awards": 2, "nominations": 6, "best_picture": True},
    {"title": "Mad Max: Fury Road", "year": 2015, "awards": 6, "nominations": 10},
]


def test_find_years_reads_year_links_only():
    assert find_years(PAGE_HTML) == [2010, 2014, 2015]


def test_parse_year_json_keeps_expected_columns():
    df = parse_year_json(YEAR_JSON)
    assert list(df.columns) == ["awards", "best_picture", "nominations", "title", "year"]
    assert len(df) == 2


def test_parse_year_json_rejects_wrong_shape():
    with pytest.raises(ValueError):
        parse_year_json({"error": "bad request"})
    with pytest.raises(ValueError):
        parse_year_json([{"title": "x"}])
