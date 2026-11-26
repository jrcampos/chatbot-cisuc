from datetime import date

import pytest

from query_understanding.config import load_config
from query_understanding.inventory import generate_person_aliases
from query_understanding.linker import EntityLinker
from query_understanding.plan import validate_plan
from query_understanding.planner import Planner
from query_understanding.rules import classify_intent, classify_topics

NAMES = [("João Carlos Cunha", "sse"), ("João Miguel Cunha", "cms"), ("João Barata", "is"), ("João Correia", "ac"),
         ("João Bicker", "cms"), ("João Gabriel Silva", "sse"), ("João Rodrigues Campos", "sse"),
         ("Alberto Cardoso", "ac"), ("Jorge Cardoso", "cms"), ("Jorge C. S. Cardoso", "cms"),
         ("F. Amilcar Cardoso", "cms"), ("Henrique Madeira", "sse"), ("Jorge Sá Silva", "ncs")]


def person(i, name, group, known=()):
    return {"id": f"person:{i}", "type": "person", "name": name, "entity_name": name, "group": group,
            "aliases": generate_person_aliases(name, list(known))}


@pytest.fixture(scope="module")
def planner():
    cfg = load_config()
    known = {"João Gabriel Silva": ["J. Silva"], "Jorge Sá Silva": ["J. Silva"]}
    inv = {"people": [person(i, n, g, known.get(n, ())) for i, (n, g) in enumerate(NAMES, 1)],
           "groups": [], "projects": [], "programmes": []}
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy="v2")
    return Planner(cfg, linker, lambda q, h: classify_intent(q, cfg, h)[:2], lambda q, t: classify_topics(q, t),
                   today=date(2026, 10, 14))


@pytest.mark.parametrize("q", ["who is joão", "Who is João?", "quem e o joao", "Quem é o João?"])
def test_who_is_joao_asks_with_group_hint(planner, q):
    p = planner.plan(q)
    validate_plan(p, planner.cfg)
    assert p["intent"] == "clarification" and p["sub_queries"] == []
    assert "7" in p["clarify"]["question"] and p["clarify"]["options"] == []      # > 5 -> ask surname/group
    assert ("CMS 2" in p["clarify"]["question"]) and ("SSE 3" in p["clarify"]["question"])


def test_first_name_plus_initial_lists_candidates(planner):
    p = planner.plan("Projetos do João C.")
    assert p["intent"] == "clarification"
    ids = {o["id"] for o in p["clarify"]["options"]}
    assert ids == {"person:1", "person:2", "person:4", "person:7"}
    assert any("(SSE)" in o["label"] for o in p["clarify"]["options"])


@pytest.mark.parametrize("q", ["Publicações do Cardoso", "publicações do prof. cardoso", "J. Silva papers"])
def test_low_information_surname_or_initials_ask(planner, q):
    p = planner.plan(q)
    assert p["intent"] == "clarification" and 2 <= len(p["clarify"]["options"]) <= 5


def test_full_information_collision_is_candidate_set_never_first(planner):
    for q in ("Que projetos tem o João Cunha?", "Que projetos tem o Joao Cunha?"):
        p = planner.plan(q)
        assert p["intent"] != "clarification"
        assert {e["id"] for e in p["entities"]} == {"person:1", "person:2"} and all(e["ambiguous"] for e in p["entities"])


def test_margin_over_runner_up(planner):
    # 'jorge cardoso' = full name of person 9 (1.0) AND first+last of person 10 (0.95): gap 0.05 < min_margin
    p = planner.plan("Jorge Cardoso research interests")
    assert {e["id"] for e in p["entities"]} == {"person:9", "person:10"}
    p = planner.plan("Henrique Madeira research interests")
    assert [e["id"] for e in p["entities"]] == ["person:12"] and not p["entities"][0]["ambiguous"]


def test_accent_insensitive_and_canonical_ids(planner):
    a = planner.plan("Quem é o João Barata?")
    b = planner.plan("quem e o joao barata")
    assert [e["id"] for e in a["entities"]] == [e["id"] for e in b["entities"]] == ["person:3"]
