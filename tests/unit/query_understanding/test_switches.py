"""The opt-in corrections of the QU path (query_understanding/switches.py).

Every switch has the same two tests: OFF behaves exactly as before (the regression guard), ON changes
only what it says it changes. Synthetic data, no models, no network."""
import copy
import json

import pytest

from query_understanding.config import load_config
from query_understanding.contract import ExtractionError, parse_extraction
from query_understanding.entity_store import EntityStore
from query_understanding.extractor import CircuitBreaker, ExtractorError, OllamaExtractor
from query_understanding.planner import plan_failure
from query_understanding.structured import ClauseResult, StructuredPlan, compile_plan
from query_understanding.switches import SWITCHES, enabled

from .fixtures import FakeExtractor, ent, ext, make_planner


@pytest.fixture(autouse=True)
def all_off(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)


# ------------------------------------------------------------------ the switch itself
def test_a_switch_is_off_unless_it_is_exactly_true(monkeypatch):
    assert not enabled("QU_REQUIRE_CUE")
    for valor in ("1", "yes", "on", "", "false"):
        monkeypatch.setenv("QU_REQUIRE_CUE", valor)
        assert not enabled("QU_REQUIRE_CUE")
    monkeypatch.setenv("QU_REQUIRE_CUE", " TRUE ")
    assert enabled("QU_REQUIRE_CUE")


# ------------------------------------------------------------------ QU_REQUIRE_CUE (planner)
OFF_TOPIC_Q = "Which company announced a 200 million dollar Series D investment round led by KKR?"
REFERENT_Q = "What is the full name of CISUC mentioned in the text?"


def test_model_only_off_topic_is_declined_by_default():
    p = make_planner(FakeExtractor({OFF_TOPIC_Q: ext(intent="off_topic")})).plan(OFF_TOPIC_Q)
    assert p["intent"] == "off_topic"


def test_model_only_off_topic_is_searched_with_require_cue(monkeypatch):
    monkeypatch.setenv("QU_REQUIRE_CUE", "true")
    p = make_planner(FakeExtractor({OFF_TOPIC_Q: ext(intent="off_topic")})).plan(OFF_TOPIC_Q)
    assert p["intent"] == "fact_lookup" and "off_topic_without_cue_retrieved" in p["notes"]


def test_missing_referent_without_a_cue_is_asked_by_default():
    p = make_planner(FakeExtractor({REFERENT_Q: ext(intent="clarification", ambiguity="missing_referent")})).plan(REFERENT_Q)
    assert p["intent"] == "clarification" and p["clarify"]["kind"] == "referent"


def test_missing_referent_without_a_cue_is_searched_with_require_cue(monkeypatch):
    monkeypatch.setenv("QU_REQUIRE_CUE", "true")
    p = make_planner(FakeExtractor({REFERENT_Q: ext(intent="clarification", ambiguity="missing_referent")})).plan(REFERENT_Q)
    assert p["intent"] != "clarification" and "clarification_without_cue_retrieved" in p["notes"]


def test_flag_alone_without_a_cue_is_not_enough_to_ask_with_require_cue(monkeypatch):
    monkeypatch.setenv("QU_REQUIRE_CUE", "true")
    q = "Does the text provided mention any specific CISUC laboratory?"
    p = make_planner(FakeExtractor({q: ext(ambiguity="missing_referent")})).plan(q)
    assert p["intent"] != "clarification"


@pytest.mark.parametrize("q", ["E os projetos dele?", "Quem coordena esse grupo?"])
def test_a_real_referent_is_still_asked_with_require_cue(monkeypatch, q):
    monkeypatch.setenv("QU_REQUIRE_CUE", "true")
    p = make_planner(FakeExtractor({q: ext(intent="clarification", ambiguity="missing_referent")})).plan(q)
    assert p["intent"] == "clarification" and p["clarify"]["kind"] == "referent"


# ------------------------------------------------------------------ QU_ENTITY_PRECEDENCE (compiler)
TAXONOMY = {"areas": {"health": {"name": "health", "aliases": ["health"]}}}
INDEX = {
    "version": 1,
    "people": {"person:1": {"id": "person:1", "name": "Ana Silva", "groups": ["is"], "areas": [], "projects": ["project:20"],
                            "publications": [], "coauthors": [], "interests": []}},
    "projects": {
        "project:20": {"id": "project:20", "title": "Health Mining", "start": "2006-01-01", "end": "2006-06-08",
                       "members": ["person:1"], "groups": ["is"], "areas": ["health"]},
        "project:21": {"id": "project:21", "title": "Other", "start": "2010-01-01", "end": None,
                       "members": [], "groups": [], "areas": []}},
    "groups": {"group:is": {"id": "group:is", "acronym": "IS", "name": "Information Systems", "members": ["person:1"],
                            "leaders": [], "projects": ["project:20"]}},
    "publications": {},
    "news": [],
}
STORE = EntityStore(INDEX, TAXONOMY)


def plan_for(text, operation, entities, topics=("projects",)):
    ents = [{"ref": f"e{i}", "id": e, "type": e.split(":")[0], "name": e, "ambiguous": False}
            for i, e in enumerate(entities, 1)]
    return {"query": text, "intent": "explanation", "operation": operation, "topics": list(topics), "entities": ents,
            "constraints": {}, "descriptors": [],
            "clauses": [{"id": "c1", "text": text, "operation": operation, "topics": list(topics),
                         "entity_refs": [e["ref"] for e in ents], "descriptor_refs": []}]}


NAMED = "What was the main objective of the Health Mining project?"


def modes(plan):
    return [c.mode for c in compile_plan(plan, STORE).clauses]


def test_a_named_project_with_an_area_word_in_its_name_becomes_a_set_by_default():
    assert modes(plan_for(NAMED, "describe", ["project:20"])) == ["set"]


def test_a_named_project_is_looked_up_with_entity_precedence(monkeypatch):
    monkeypatch.setenv("QU_ENTITY_PRECEDENCE", "true")
    assert modes(plan_for(NAMED, "describe", ["project:20"])) == ["entity"]


def test_entity_precedence_keeps_sets_the_user_asks_for(monkeypatch):
    monkeypatch.setenv("QU_ENTITY_PRECEDENCE", "true")
    assert modes(plan_for("List the health projects of Ana Silva", "list", ["person:1"])) == ["set"]   # list + other type
    assert modes(plan_for("List the projects like the Health Mining project", "list", ["project:20"])) == ["set"]


# ------------------------------------------------------------------ QU_BREAKER_TRANSPORT_ONLY (extractor)
class Relogio:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_breaker_without_half_open_lets_everything_through_after_the_cooldown():
    r = Relogio()
    b = CircuitBreaker(2, 10.0, clock=r)
    b.record(False), b.record(False)
    assert not b.allow()
    r.t = 11.0
    assert b.allow() and b.allow()          # the original behaviour: no single probe


def test_half_open_breaker_lets_one_probe_through_and_closes_on_success():
    r = Relogio()
    b = CircuitBreaker(2, 10.0, clock=r, half_open=True)
    b.record(False), b.record(False)
    assert not b.allow()
    r.t = 11.0
    assert b.allow()                        # the probe
    assert not b.allow()                    # others wait for its verdict
    b.record(True)
    assert b.allow() and b.allow()          # closed


def test_half_open_breaker_reopens_for_a_full_cooldown_when_the_probe_fails():
    r = Relogio()
    b = CircuitBreaker(2, 10.0, clock=r, half_open=True)
    b.record(False), b.record(False)
    r.t = 11.0
    assert b.allow()
    b.record(False)
    assert not b.allow()
    r.t = 20.0
    assert not b.allow()                    # 11 + 10 = 21
    r.t = 21.5
    assert b.allow()


class Resposta:
    status_code = 200

    def __init__(self, content):
        self._p = {"message": {"content": content}, "done_reason": "stop"}

    def json(self):
        return self._p


class Sessao:
    def __init__(self, resposta):
        self.resposta = resposta

    def post(self, url, json, timeout):
        return self.resposta


def extrator(content):
    return OllamaExtractor(load_config(), "m", url="http://x.invalid", session=Sessao(Resposta(content)), timeout_s=1.0)


def test_unusable_model_output_opens_the_breaker_by_default():
    e = extrator("not json")
    n = int(e.cfg["extraction"]["llm"]["breaker_failures"])
    for _ in range(n):
        with pytest.raises(ExtractorError) as exc:
            e.extract("q")
        assert exc.value.kind == "invalid_json"
    with pytest.raises(ExtractorError) as exc:
        e.extract("q")
    assert exc.value.kind == "breaker_open"


def test_unusable_model_output_never_opens_the_breaker_with_transport_only(monkeypatch):
    monkeypatch.setenv("QU_BREAKER_TRANSPORT_ONLY", "true")
    e = extrator("not json")
    for _ in range(int(e.cfg["extraction"]["llm"]["breaker_failures"]) + 3):
        with pytest.raises(ExtractorError) as exc:
            e.extract("q")
        assert exc.value.kind == "invalid_json"


def test_a_schema_error_names_the_field_and_never_quotes_the_model():
    e = extrator('{"gate": "SECRET-MODEL-WORDS"}')
    with pytest.raises(ExtractorError) as exc:
        e.extract("q")
    assert exc.value.kind == "schema" and exc.value.detail.startswith("schema ")
    assert "SECRET" not in exc.value.detail


# ------------------------------------------------------------------ QU_SCHEMA_RELAX (contract)
BROKEN_Q = "Which groups work on machine learning?"


def saida_partida():
    """A model output with both cross-field errors: a descriptor without criteria, a clause index out of range."""
    return json.dumps({
        "gate": "proceed", "route": "information_retrieval", "domain": "groups", "other_domains": [],
        "operation": "list", "topics": [], "constraints": {}, "retrieval": [], "combine": "separate",
        "ambiguity": "none", "confidence": "high",
        "entities": [{"value": "machine learning", "type": "descriptor", "role": "subject"}],
        "clauses": [{"text": BROKEN_Q, "route": "information_retrieval", "operation": "list", "domain": "groups",
                     "entities": [0, 1]}]})


def test_a_broken_cross_field_rule_fails_the_whole_output_by_default():
    with pytest.raises(ExtractionError):
        parse_extraction(saida_partida(), load_config())


def test_schema_relax_keeps_the_rest_of_the_plan(monkeypatch):
    monkeypatch.setenv("QU_SCHEMA_RELAX", "true")
    saida = parse_extraction(saida_partida(), load_config())
    assert [e["type"] for e in saida["entities"]] == ["unknown_name"]
    assert saida["sub_queries"][0]["entities"] == [0]
    assert make_planner(FakeExtractor({BROKEN_Q: saida})).plan(BROKEN_Q) is not None


# ------------------------------------------------------------------ QU_FACTS_SKIP_EMPTY (structured)
def test_an_empty_set_block_is_shown_by_default_and_skipped_with_the_switch(monkeypatch):
    plano = StructuredPlan([
        ClauseResult(mode="set", facts="0 projects"),
        ClauseResult(mode="set", ids=["person:1"], facts="1 researcher"),
        ClauseResult(mode="set", facts="counts by group", notes=["breakdown:SSE 3"])])
    assert plano.facts == "0 projects\n\n1 researcher\n\ncounts by group"
    monkeypatch.setenv("QU_FACTS_SKIP_EMPTY", "true")
    assert plano.facts == "1 researcher\n\ncounts by group"


# ------------------------------------------------------------------ QU_INTERSECT (structured)
BOTH = "Which researcher of the Information Systems group, led by Ana Silva, participates in the Health Mining project?"


def shared_store():
    """Group IS has persons 1, 2, 3; project 20 has persons 1 and 2. Person 1 is the one the question names."""
    index = copy.deepcopy(INDEX)
    for i in (2, 3):
        index["people"][f"person:{i}"] = dict(index["people"]["person:1"], id=f"person:{i}", name=f"Person {i}")
    index["groups"]["group:is"]["members"] = ["person:1", "person:2", "person:3"]
    index["projects"]["project:20"]["members"] = ["person:1", "person:2"]
    return EntityStore(index, TAXONOMY)


def test_a_group_and_a_project_give_the_shared_members_with_intersect(monkeypatch):
    plan = plan_for(BOTH, "lookup", ["group:is", "person:1", "project:20"], topics=("people",))
    before = compile_plan(plan, shared_store()).clauses[0].ids
    assert before != ["person:2"]
    monkeypatch.setenv("QU_INTERSECT", "true")
    clause = compile_plan(plan, shared_store()).clauses[0]
    assert (clause.mode, clause.ids, clause.exact) == ("set", ["person:2"], True)


def test_intersect_needs_two_different_types(monkeypatch):
    plan = plan_for("List the projects of Ana Silva", "list", ["person:1"])
    before = compile_plan(plan, STORE).clauses[0].ids
    monkeypatch.setenv("QU_INTERSECT", "true")
    assert compile_plan(plan, STORE).clauses[0].ids == before


# ------------------------------------------------------------------ path / reason / tokens (always on)
def test_the_reason_of_a_failed_plan_is_recorded_and_reset():
    q = "Quem lidera o grupo SSE?"
    assert make_planner(FakeExtractor(error=ExtractorError("timeout"))).plan(q) is None
    assert plan_failure.get() == "timeout"
    assert make_planner(FakeExtractor({q: ext(topics=["groups"], entities=[ent("SSE", "group")])})).plan(q) is not None
    assert plan_failure.get() == ""


def test_the_plan_keeps_the_token_counts_of_the_model_call():
    class ComTokens(FakeExtractor):
        def extract(self, q):
            e, meta = super().extract(q)
            return e, dict(meta, prompt_tokens=4300, output_tokens=120)

    q = "Quem lidera o grupo SSE?"
    p = make_planner(ComTokens({q: ext(topics=["groups"], entities=[ent("SSE", "group")])})).plan(q)
    assert p["extractor"]["prompt_tokens"] == 4300 and p["extractor"]["output_tokens"] == 120
