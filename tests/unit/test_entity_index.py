"""Unit tests for the structured entity index (preprocessing/structured/entity_index.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preprocessing"))

from structured.entity_index import _bib, _iso_date, build_index

USERS = [
    {"id": 1, "name": "Ana  Silva", "category": "Integrated Researcher<br>SSE - Group Leader",
     "research_groups": [{"name": "Software and Systems Engineering", "acronym": "sse"}],
     "research_interests": ["- Fault injection", "- AI"], "laboratories": [], "email": "ana@x.pt"},
    {"id": 2, "name": "Bruno Costa", "category": "Collaborator",
     "research_groups": [{"name": "Adaptive Computation", "acronym": "ac"}], "research_interests": []},
    {"id": 3, "name": "Carla Dias", "category": "Integrated Researcher<br>RAIL - Group Leader",
     "research_groups": [{"name": "Adaptive Computation", "acronym": "ac"}]},
]
PROJECTS = [
    {"id": 1, "projects": [{"data": [{"id": 10, "title": "P10", "keywords": "a, b; c", "founded_by": "FCT",
                                      "start_date": "2020-01-01", "end_date": "2022-12-31",
                                      "members": [{"id": 1}, {"id": 2}]}]}]},
    {"id": 3, "projects": [{"data": [{"id": 11, "title": "P11", "members": []}]}]},
]
PUBS = [
    {"id": 1, "publications": [{"data": [{"id": 100, "headline": "x, 2019",
                                          "bibtexData": "@article{k,\nauthor={Ana Silva and Bruno Costa},\n"
                                                        "title={On {Faults}},\njournal={J},\nyear=2019,\n}"}]}]},
    {"id": 2, "publications": [{"data": [{"id": 100, "headline": "x", "bibtexData": ""}]}]},
    {"id": 99, "publications": [{"data": [{"id": 101, "headline": "unknown user 2020"}]}]},
]
NEWS = [{"title": "Award", "date": "17th Jul 26", "url": "u1"}, {"title": "", "date": "x"}]


def idx():
    return build_index(USERS, PROJECTS, PUBS, NEWS)


def test_people_groups_and_leaders():
    d = idx()
    assert d["people"]["person:1"]["name"] == "Ana Silva"
    assert d["people"]["person:1"]["leads"] == ["sse"]
    assert d["people"]["person:3"]["leads"] == []          # a lab, not a research group
    assert d["groups"]["group:ac"]["members"] == ["person:2", "person:3"]
    assert d["groups"]["group:sse"]["leaders"] == ["person:1"]
    assert d["people"]["person:1"]["interests"] == ["Fault injection", "AI"]


def test_projects_members_groups_and_fields():
    d = idx()
    p = d["projects"]["project:10"]
    assert p["members"] == ["person:1", "person:2"]
    assert p["groups"] == ["ac", "sse"]
    assert p["keywords"] == ["a", "b", "c"]
    assert (p["funder"], p["start"], p["end"]) == ("FCT", "2020-01-01", "2022-12-31")
    assert d["projects"]["project:11"]["members"] == ["person:3"]   # listed under the user
    assert d["groups"]["group:sse"]["projects"] == ["project:10"]
    assert d["people"]["person:2"]["projects"] == ["project:10"]


def test_publications_years_and_coauthors():
    d = idx()
    pub = d["publications"]["publication:100"]
    assert (pub["title"], pub["year"], pub["venue"]) == ("On Faults", 2019, "J")
    assert pub["cisuc_authors"] == ["person:1", "person:2"]
    assert "publication:101" not in d["publications"]        # author not a CISUC user
    assert d["people"]["person:1"]["coauthors"] == ["person:2"]
    assert d["people"]["person:2"]["coauthors"] == ["person:1"]


def test_news_dates_and_empty_titles():
    d = idx()
    assert [(n["title"], n["date"]) for n in d["news"]] == [("Award", "2026-07-17")]


def test_helpers():
    assert _bib("year=2021,", "year") == "2021"
    assert _bib("title={A {B} C},", "title") == "A B C"
    assert _iso_date("2nd Mar 25") == "2025-03-02"
    assert _iso_date("garbage") is None


def test_deterministic():
    assert idx() == idx()


def test_merge_areas():
    from structured.entity_index import merge_areas
    d = idx()
    n = merge_areas(d, [{"id": "person:1", "main_areas": ["ai"], "other_areas": ["health"], "topics": ["x"]},
                        {"id": "project:10", "main_areas": ["dependability"]}, {"id": "person:999", "main_areas": ["ai"]}])
    assert n == 2
    assert d["people"]["person:1"]["areas"] == ["ai", "health"]
    assert d["projects"]["project:10"]["areas"] == ["dependability"]
    assert d["counts"]["with_areas"] == 2
