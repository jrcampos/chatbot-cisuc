"""Unit tests for the funders' own call pages source (no network)."""

from datetime import UTC, datetime

from external_sources.core.http_cache import FetchResult
from external_sources.projects.pt_funders.calls import FunderCalls

LISTING = """<nav><a href="https://mitportugal.org/calls/menu-call">Menu</a></nav><main>
<a href="/index%2ephp/calls/2027-call-visiting">2027 Call</a><a href="/calls/2027-call-visiting">2027 Call</a>
<a href="/calls/2025-seed-grants">2025 Seed</a><a href="/about">About</a></main>"""
PAGES = {
    "2027-call-visiting": """<h1>2027 Call for Visiting Scholars</h1><main><p>Applications open: December 7, 2026</p>
        <p>All submissions due by: January 20, 2027</p><a href="/files/notice.pdf">Notice of the Call</a></main>""",
    "2025-seed-grants": """<h1>2025 Call for Seed Grants</h1><main><p>Deadline: May 25, 2025.
        Results: July 2025.</p></main>""",
}


class Fetcher:
    def __init__(self):
        self.urls = []

    def get(self, url):
        self.urls.append(url)
        if url.endswith("/index.php/calls"):
            return FetchResult("fresh", LISTING.encode())
        page = PAGES.get(url.rsplit("/", 1)[-1])
        return FetchResult("fresh", page.encode()) if page else FetchResult("error", error="HTTP 404")


SITE = {"label": "MIT Portugal Program", "language": "en", "listing": "https://mitportugal.org/index.php/calls",
        "links": "/calls/[^/?#]+$"}


def plugin(fetcher, site=SITE):
    funders = FunderCalls(fetcher=fetcher, now=datetime(2026, 12, 9, tzinfo=UTC))
    funders.sites = {"mit_portugal": site}
    return funders


def test_pages_naming_a_coming_day_become_calls_with_their_dates_in_the_text():
    fetcher = Fetcher()
    [record] = plugin(fetcher).fetch()
    assert record.natural_key == "PTF-mit_portugal-2027-call-visiting" and record.status == "open"
    assert record.programme == "MIT Portugal Program" and record.title == "2027 Call for Visiting Scholars"
    assert record.deadline_date is None and "due by: January 20, 2027" in record.description
    assert record.details["document_links"] == [{"text": "Notice of the Call", "url": "https://mitportugal.org/files/notice.pdf"}]
    assert record.details["language"] == "en" and record.data_gaps == []
    assert sum(url.endswith("2027-call-visiting") for url in fetcher.urls) == 1  # one fetch per page slug
    assert not any("menu-call" in url for url in fetcher.urls)  # navigation links are not calls


def test_a_listing_without_call_links_is_a_layout_failure():
    funders = plugin(Fetcher(), {**SITE, "links": "/no-such-path/"})
    assert funders.fetch() == []
    assert funders.failures[0].stage == "parse" and funders.partial_reasons


def test_every_shipped_site_names_its_pages_or_its_listing():
    for site_id, site in FunderCalls(fetcher=None).sites.items():
        assert site["label"] and site["language"] in ("en", "pt"), site_id
        assert site.get("pages") or (site.get("listing") and site.get("links")), site_id


def test_pages_naming_only_past_dates_are_closures_that_never_make_the_run_partial():
    """Between call cycles every page may name only past dates: that is closed calls, not an outdated rule"""
    pages = {f"old-{i}": f"<h1>Call {i}</h1><main><p>Deadline: May 25, 2025.</p></main>" for i in range(6)}

    class ClosedFetcher(Fetcher):
        def get(self, url):
            slug = url.rsplit("/", 1)[-1]
            if url.endswith("/index.php/calls"):
                return FetchResult("fresh", ("<main>" + "".join(f'<a href="/calls/{s}">c</a>' for s in pages) + "</main>").encode())
            return FetchResult("fresh", pages[slug].encode())

    outcome = plugin(ClosedFetcher()).collect()
    assert outcome.records == [] and outcome.complete
    assert outcome.skipped == {"status:closed (names no date from today on)": 6}


def test_a_failed_refresh_served_from_the_stored_copy_is_reported():
    class StaleFetcher(Fetcher):
        def get(self, url):
            fresh = super().get(url)
            return FetchResult("error", fresh.body, error="HTTP 503") if fresh.body else fresh

    funders = plugin(StaleFetcher())
    [record] = funders.fetch()  # the stored copies are still read
    assert record.title == "2027 Call for Visiting Scholars"
    assert funders.partial_reasons and any("HTTP 503; the stored copy is used" in f.error for f in funders.failures)
