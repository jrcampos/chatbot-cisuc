"""Unit tests for the ERA-LEARN joint calls source: calendar and joint call page (no network)."""

from datetime import UTC, datetime

from external_sources.core.http_cache import FetchResult
from external_sources.projects.era_learn.calls import BASE_URL
from external_sources.projects.era_learn.calls import EraLearnCalls

NETWORKS = BASE_URL + "/network-information/networks/"


def page(title, events, targets="Higher Education Institutions (HEIs)", countries=("Portugal", "Spain")):
    rows = "".join(f"<tr><td>{label}</td><td>{day}</td></tr>" for label, day in events.items())
    orgs = "".join(f"<tr><td>{country}</td><td><a>Funder of {country}</a></td></tr>" for country in countries)
    return f"""<h1>{title}</h1><table class="uk-table el-table-info"><tbody>
<tr><td>Network</td><td><a>EP PerMed</a></td></tr>
<tr><td>Website</td><td><a>https://www.eppermed.eu/call</a></td></tr>
<tr><td>Aim of the joint call</td><td><span>Cell and gene therapies.</span></td></tr>
<tr><td>Events</td><td><table class="uk-table">{rows}</table></td></tr>
<tr><td>Target groups</td><td>{targets}</td></tr></tbody></table>
<table class="uk-table"><tr><th>Country</th><th>Organisation</th></tr>{orgs}</table>"""


PAGES = {
    "permed/cgt4pm": page("CGT4PM2027", {"Launch date": "04/11/2026", "Deadline Pre-Proposal": "20/01/2027",
                                         "Deadline Full-Proposal": "25/05/2027"}),
    "permed/pre-passed": page("Two-stage call", {"Launch date": "04/03/2026", "Deadline Pre-Proposal": "12/05/2026",
                                                 "Deadline Full-Proposal": "18/11/2027"}),
    "permed/no-portugal": page("Without Portugal", {"Deadline": "20/01/2027"}, countries=("Spain",)),
    "permed/companies": page("For companies", {"Deadline": "20/01/2027"}, targets="Large Corporations"),
    "permed/announced": page("Pre-announcement", {"Launch date": "15/01/2027"}, countries=()),
    "batteries/horizon": page("HORIZON-CL5-2027-02 - BATTERIES", {"Deadline": "31/03/2027"}),
}


class Fetcher:
    def get(self, url):
        if url.endswith("/call-calendar"):
            return FetchResult("fresh", "".join(f'<a href="{NETWORKS}{p}">x</a>' for p in PAGES).encode())
        return FetchResult("fresh", PAGES[url.removeprefix(NETWORKS)].encode())


def test_joint_calls_open_to_research_organisations_with_portuguese_funding_are_kept():
    records = {r.title: r for r in EraLearnCalls(fetcher=Fetcher(), now=datetime(2026, 12, 9, tzinfo=UTC)).fetch()}
    assert set(records) == {"CGT4PM2027", "Pre-announcement"}
    call = records["CGT4PM2027"]
    assert call.natural_key == "ERALEARN-permed-cgt4pm" and call.status == "open" and call.programme == "EP PerMed"
    assert call.start_date == "2026-11-04" and call.deadline_date == "2027-01-20"
    assert call.details["portuguese_funders"] == ["Funder of Portugal"]
    assert call.details["apply_url"] == "https://www.eppermed.eu/call"
    assert "Aim of the joint call: Cell and gene therapies." in call.description and call.data_gaps == []
    assert records["Pre-announcement"].status == "forthcoming"


def test_a_page_that_cannot_be_parsed_is_a_failure_and_the_others_are_kept():
    broken = '<h1>Broken</h1><table class="el-table-info"><tbody><tr><td>Only one cell</td></tr></tbody></table>'

    class BrokenFetcher(Fetcher):
        def get(self, url):
            if url.endswith("/call-calendar"):
                links = [*PAGES, "broken/one-cell"]
                return FetchResult("fresh", "".join(f'<a href="{NETWORKS}{p}">x</a>' for p in links).encode())
            return FetchResult("fresh", broken.encode()) if url.endswith("one-cell") else super().get(url)

    source = EraLearnCalls(fetcher=BrokenFetcher(), now=datetime(2026, 12, 9, tzinfo=UTC))
    assert {r.title for r in source.fetch()} == {"CGT4PM2027", "Pre-announcement"}
    assert [(f.stage, f.key) for f in source.failures] == [("parse", NETWORKS + "broken/one-cell")]
