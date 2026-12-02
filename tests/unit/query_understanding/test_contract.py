"""Model contract (gate -> route -> domain -> entities -> clauses -> map): schema, parsing, conversion, prompt."""
from __future__ import annotations

import hashlib
import json

import pytest

from query_understanding.config import load_config
from query_understanding.contract import (
    ExtractionError,
    build_messages,
    from_merged,
    parse_extraction,
    path_target,
    schema,
    validate_merged,
)

CFG = load_config()
# fingerprint of the prompt + schema sent to the model (same bytes as before the config was reorganised)
PROMPT_SHA = "e8a23fb22c376b8c"


def merged(**kw):
    base = {"gate": "proceed", "route": "information_retrieval", "domain": "people", "other_domains": [],
            "operation": "lookup", "topics": [], "entities": [], "constraints": {}, "clauses": [],
            "retrieval": [], "combine": "separate", "ambiguity": "none", "confidence": "high"}
    base.update(kw)
    return base


def test_every_fewshot_example_is_a_valid_model_output():
    for shot in CFG["examples"]:
        out = parse_extraction(json.dumps(shot["output"], ensure_ascii=False), CFG)
        assert all(e["span"].lower() in shot["query"].lower() for e in out["entities"]
                   if e["type"] != "descriptor"), shot["query"]


def test_prompt_and_schema_are_stable():
    """The prompt is a cached prefix on the model server; a change here must be deliberate."""
    msgs = build_messages(CFG, "Which projects of Nuno Laranjeiro are about web services?")
    blob = json.dumps({"messages": msgs, "schema": schema(CFG)}, ensure_ascii=False, sort_keys=True)
    assert len(msgs) == 2 * len(CFG["examples"]) + 2
    assert hashlib.sha256(blob.encode()).hexdigest()[:16] == PROMPT_SHA


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", "x" * 9000, 42])
def test_unparseable_output_is_rejected(raw):
    with pytest.raises(ExtractionError):
        parse_extraction(raw, CFG)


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
            parse_extraction(json.dumps(bad), CFG)


def test_map_paths_are_checked_against_the_entity_type():
    assert path_target("group", ["people", "projects"]) == "project"
    assert path_target("project", ["coauthors"]) is None


def test_the_map_reaches_the_planner_extraction():
    obj = merged(domain="projects", operation="list",
                 entities=[{"type": "person", "value": "Ana Silva", "role": "filter"}],
                 retrieval=[{"from": 0, "path": ["projects"], "filters": {"programme": ["fct"]}, "keywords": []}],
                 combine="separate")
    out = parse_extraction(json.dumps(obj), CFG)
    assert out["_merged"]["retrieval"][0]["path"] == ["projects"] and out["_merged"]["combine"] == "separate"
