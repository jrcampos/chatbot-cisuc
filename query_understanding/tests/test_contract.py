"""Merged contract (route -> domain -> topics -> entities): schema, conversion both ways, validation."""
from __future__ import annotations

import copy

import pytest

from query_understanding.config import load_config
from query_understanding.contract import from_merged, to_merged, validate_merged
from query_understanding.extraction import ExtractionError, validate_extraction

CFG = load_config()


def merged(**kw):
    base = {"gate": "proceed", "route": "information_retrieval", "domain": "people", "other_domains": [],
            "operation": "lookup", "topics": [], "entities": [], "constraints": {}, "clauses": [],
            "ambiguity": "none", "confidence": "high"}
    base.update(kw)
    return base


def test_every_fewshot_example_round_trips_to_the_same_plan_fields():
    for shot in CFG["_fewshot"]:
        old = shot["output"]
        back = validate_extraction(to_merged(old, CFG), CFG)
        assert back["intent"] == old["intent"], shot["query"]
        assert back["operation"] == old["operation"], shot["query"]
        key = lambda e: e["criteria"]["value"] if e["type"] == "descriptor" else e["span"]  # noqa: E731
        assert [key(e) for e in back["entities"]] == [key(e) for e in old["entities"]], shot["query"]
        assert all(e["span"].lower() in shot["query"].lower() for e in back["entities"]), shot["query"]
        assert len(back["sub_queries"]) == len(old["sub_queries"]), shot["query"]


@pytest.mark.parametrize("gate,route,op,intent", [
    ("forbidden", "none", "lookup", "forbidden"),
    ("off_topic", "none", "lookup", "off_topic"),
    ("clarification", "information_retrieval", "lookup", "clarification"),
    ("proceed", "web_fetch", "list", "web_fetch"),
    ("proceed", "information_retrieval", "navigate", "navigation"),
    ("proceed", "information_retrieval", "describe", "explanation"),
    ("proceed", "information_retrieval", "count", "fact_lookup"),
])
def test_intent_is_derived_from_gate_route_and_operation(gate, route, op, intent):
    domain = "calls" if route == "web_fetch" else ("none" if route == "none" else "people")
    out = from_merged(merged(gate=gate, route=route, operation=op, domain=domain), CFG)
    assert out["intent"] == intent
    assert out["operation"] == ("lookup" if op == "navigate" else op)


def test_research_area_entity_becomes_a_set_criterion_of_the_domain():
    out = from_merged(merged(domain="projects", operation="list",
                             entities=[{"type": "research_area", "value": "machine learning", "role": "filter"}]), CFG)
    e = out["entities"][0]
    assert e["type"] == "descriptor"
    assert e["criteria"] == {"population": "projects", "attribute": "research_area", "value": "machine learning"}


def test_domain_and_other_domains_become_topics_and_web_fetch_adds_its_domain():
    out = from_merged(merged(domain="projects", other_domains=["groups"]), CFG)
    assert out["topics"] == ["projects", "groups"]
    out = from_merged(merged(route="web_fetch", domain="calls", topics=["eligibility"]), CFG)
    assert "calls" in out["topics"] and out["_merged"]["topics"] == ["eligibility"]


@pytest.mark.parametrize("bad", [
    merged(route="none"),                                   # none with gate proceed
    merged(domain="none"),                                  # routed but no domain
    merged(clauses=[{"text": "x", "route": "information_retrieval", "domain": "people", "operation": "lookup",
                     "entities": [2]}]),                    # entity index out of range
])
def test_cross_field_rules(bad):
    with pytest.raises(ValueError):
        validate_merged(bad)


def test_schema_rejects_unknown_domains_and_extra_fields():
    for bad in (merged(domain="weather"), dict(merged(), intent="fact_lookup")):
        with pytest.raises(ExtractionError):
            validate_extraction(copy.deepcopy(bad), CFG)
