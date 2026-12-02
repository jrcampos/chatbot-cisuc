"""Entity store operations and plan compilation into structured operations."""
from __future__ import annotations

from query_understanding.entity_store import EntityStore, estimate_tokens
from query_understanding.structured import Budget, compile_plan

TAXONOMY = {"areas": {
    "ai": {"name": "artificial intelligence", "aliases": ["ai", "inteligencia artificial"]},
    "machine_learning": {"name": "machine learning", "aliases": ["ml"], "parent": "ai"},
    "networks_iot": {"name": "communication networks and iot", "aliases": ["iot", "redes"]},
}}


def person(i, name, groups, areas=(), projects=(), pubs=(), coauthors=(), interests=()):
    return {"id": f"person:{i}", "name": name, "groups": list(groups), "areas": list(areas), "projects": list(projects),
            "publications": list(pubs), "coauthors": list(coauthors), "interests": list(interests)}


INDEX = {
    "version": 1,
    "people": {p["id"]: p for p in [
        person(1, "Ana Silva", ["is"], ["machine_learning"], ["project:10"], ["publication:100", "publication:101"],
               ["person:2"], ["Digital transformation", "Process mining"]),
        person(2, "Bruno Costa", ["ac"], ["ai"], ["project:10", "project:11"], ["publication:100"], ["person:1"]),
        person(3, "Carla Dias", ["ac"], ["networks_iot"], [], [], [], ["IoT security"]),
    ]},
    "projects": {
        "project:10": {"id": "project:10", "title": "P10", "start": "2019-01-01", "end": "2021-12-31",
                       "members": ["person:1", "person:2"], "groups": ["ac", "is"], "areas": ["ai"], "funder": "FCT"},
        "project:11": {"id": "project:11", "title": "P11", "start": "2023-01-01", "end": None,
                       "members": ["person:2"], "groups": ["ac"], "areas": ["networks_iot"]},
    },
    "groups": {
        "group:is": {"id": "group:is", "acronym": "IS", "name": "Information Systems", "members": ["person:1"],
                     "leaders": ["person:1"], "projects": ["project:10"]},
        "group:ac": {"id": "group:ac", "acronym": "AC", "name": "Adaptive Computation",
                     "members": ["person:2", "person:3"], "leaders": [], "projects": ["project:10", "project:11"]},
    },
    "publications": {
        "publication:100": {"id": "publication:100", "title": "T100", "year": 2020, "cisuc_authors": ["person:1", "person:2"]},
        "publication:101": {"id": "publication:101", "title": "T101", "year": 2015, "cisuc_authors": ["person:1"]},
    },
    "news": [],
}
STORE = EntityStore(INDEX, TAXONOMY)


def plan(text, topics, operation="lookup", entities=(), constraints=None, intent="fact_lookup"):
    ents = [{"ref": f"e{i}", "id": e, "type": e.split(":")[0], "name": e, "ambiguous": False}
            for i, e in enumerate(entities, 1)]
    return {"query": text, "intent": intent, "operation": operation, "topics": list(topics), "entities": ents,
            "constraints": constraints or {}, "descriptors": [],
            "clauses": [{"id": "c1", "text": text, "operation": operation, "topics": list(topics),
                         "entity_refs": [e["ref"] for e in ents], "descriptor_refs": []}]}


def test_area_resolution_and_hierarchy():
    assert STORE.resolve_areas("Who works on Inteligência Artificial?") == ["ai"]
    assert STORE.resolve_areas("projects about IoT and ML") == ["networks_iot", "machine_learning"]
    assert STORE.resolve_areas("details about the dbench project") == []          # no partial words
    assert STORE.members("ai", "person") == ["person:1", "person:2"]                # ml is a child of ai
    assert STORE.members("machine_learning", "person") == ["person:1"]


def test_relations_and_year_filter():
    assert STORE.follow(["group:ac"], "person") == ["person:2", "person:3"]
    assert STORE.follow(["person:1"], "group") == ["group:is"]
    assert STORE.follow(["group:is"], "leader") == ["person:1"]
    assert STORE.filter_years(["project:10", "project:11"], 2022, None) == ["project:11"]
    assert STORE.filter_years(["publication:100", "publication:101"], 2018, 2020) == ["publication:100"]


def test_rows_respect_both_limits():
    ids = ["person:1", "person:2", "person:3"]
    lines, left = STORE.rows(ids, max_rows=2, max_tokens=10_000)
    assert len(lines) == 2 and left == 1
    lines, left = STORE.rows(ids, max_rows=30, max_tokens=estimate_tokens(STORE.row("person:1")) + 1)
    assert len(lines) == 1 and left == 2


def test_who_works_on_area_is_a_set_with_counts_and_bounded_evidence():
    sp = compile_plan(plan("Who works on AI?", ["people"]), STORE, Budget(evidence_entities=1))
    c = sp.clauses[0]
    assert (c.mode, c.target, c.ids, c.exact) == ("set", "person", ["person:1", "person:2"], False)
    assert "2 researchers" in sp.facts and "By research group: AC 1, IS 1." in sp.facts
    assert "1 researchers have no area classification" not in sp.facts
    # one match search over every candidate (labels are only a bonus), evidence for at most 1 of them
    q = sp.queries[0]
    assert (q.where, q.top_k, q.diversify, q.match) == (
        {"entity_id": ["person:1", "person:2", "person:3"]}, 1, "entity_id", True)
    assert c.bonus == {"person:1", "person:2"}
    assert sp.queries[-1].where is None                                            # unfiltered search always kept


def test_relation_from_named_entity():
    sp = compile_plan(plan("Which projects does the AC group have?", ["projects", "groups"], "list", ["group:ac"]),
                      STORE, Budget())
    assert sp.clauses[0].ids == ["project:10", "project:11"] and sp.clauses[0].exact


def test_relation_combined_with_area_and_years():
    p = plan("AI projects of the AC group since 2022", ["projects"], "list", ["group:ac"], {"year_from": 2022})
    assert compile_plan(p, STORE, Budget()).clauses[0].ids == []
    p = plan("AI projects of the AC group", ["projects"], "list", ["group:ac"])
    assert compile_plan(p, STORE, Budget()).clauses[0].ids == ["project:10"]


def test_leader_question():
    sp = compile_plan(plan("Who leads the IS group?", ["people", "groups"], "lookup", ["group:is"]), STORE, Budget())
    assert sp.clauses[0].ids == ["person:1"]
    assert "leaders of Information Systems" in sp.facts


def test_publications_of_a_person_get_section_evidence():
    p = plan("Ana Silva publications since 2018", ["publications"], "list", ["person:1"], {"year_from": 2018})
    sp = compile_plan(p, STORE, Budget())
    assert sp.clauses[0].ids == ["publication:100"]
    assert {"entity_id": ["person:1"], "Section": "Publications"} in [q.where for q in sp.queries]


def test_describe_entity_is_entity_mode():
    sp = compile_plan(plan("Tell me about Bruno Costa", ["people"], "describe", ["person:2"], intent="explanation"),
                      STORE, Budget())
    assert sp.clauses[0].mode == "entity"
    assert sp.queries[0].where == {"entity_id": "person:2"}
    assert "Bruno Costa" in sp.facts


def test_open_question_keeps_only_the_unfiltered_search():
    sp = compile_plan(plan("What is CISUC?", ["about"]), STORE, Budget())
    assert sp.clauses[0].mode == "open" and [q.where for q in sp.queries] == [None]


def test_calls_for_a_group_use_its_research_profile():
    p = plan("Which calls fit the IS group?", ["groups", "calls"], "list", ["group:is"])
    sp = compile_plan(p, STORE, Budget(), calls_enabled=True)
    assert sp.clauses[0].mode == "entity"
    assert sp.calls_query == "Digital transformation; Process mining"
    assert compile_plan(p, STORE, Budget(), calls_enabled=False).calls_query is None


def test_budget_caps_large_sets():
    big = {"version": 1, "groups": {}, "projects": {}, "publications": {}, "news": [],
           "people": {f"person:{i}": person(i, f"Person {i}", ["ac"], ["ai"], interests=["x" * 200]) for i in range(200)}}
    sp = compile_plan(plan("Who works on AI?", ["people"], "list"), EntityStore(big, TAXONOMY),
                      Budget(max_rows=30, max_fact_tokens=600))
    assert estimate_tokens(sp.facts) < 800
    assert "200 researchers" in sp.facts and "more not listed here" in sp.facts


def test_coauthors_of_a_person_even_when_phrased_as_lookup():
    sp = compile_plan(plan("Who has co-authored papers with Ana Silva?", ["people"], "lookup", ["person:1"]), STORE, Budget())
    assert sp.clauses[0].ids == ["person:2"]
    assert "co-authors of Ana Silva" in sp.facts


def test_coauthors_restricted_to_a_group():
    p = plan("Which AC researchers co-authored with Ana Silva?", ["people"], "list", ["group:ac", "person:1"])
    assert compile_plan(p, STORE, Budget()).clauses[0].ids == ["person:2"]
    p = plan("Which IS researchers co-authored with Ana Silva?", ["people"], "list", ["group:is", "person:1"])
    assert compile_plan(p, STORE, Budget()).clauses[0].ids == []


def test_project_partners_are_two_hops_without_the_person():
    sp = compile_plan(plan("Com que investigadores trabalhou Bruno Costa em projetos?", ["people"], "lookup",
                           ["person:2"]), STORE, Budget())
    assert sp.clauses[0].ids == ["person:1"]


def test_target_is_the_first_population_noun():
    p = plan("Which research groups do the members of project P10 belong to?", ["people", "projects"], "list",
             ["project:10"])
    sp = compile_plan(p, STORE, Budget())
    assert (sp.clauses[0].target, sp.clauses[0].ids) == ("group", ["group:ac", "group:is"])


def test_in_common_is_an_intersection():
    p = plan("Which projects do Ana Silva and Bruno Costa have in common?", ["projects"], "list", ["person:1", "person:2"])
    assert compile_plan(p, STORE, Budget()).clauses[0].ids == ["project:10"]
    p = plan("Which projects do Ana Silva and Bruno Costa work on?", ["projects"], "list", ["person:1", "person:2"])
    assert compile_plan(p, STORE, Budget()).clauses[0].ids == ["project:10", "project:11"]


def test_groups_ranked_by_researchers_in_an_area():
    sp = compile_plan(plan("Which group has the most researchers working on AI?", ["groups"]), STORE, Budget())
    assert sp.clauses[0].target == "group"
    assert sp.clauses[0].ids == ["group:ac", "group:is"]
    assert "By research group: AC 1, IS 1." in sp.facts


def test_criterion_outside_the_taxonomy_matches_keywords():
    p = plan("Who works on process mining?", ["people"])
    p["descriptors"] = [{"ref": "d1", "population": "people", "attribute": "research_area", "value": "process mining"}]
    sp = compile_plan(p, STORE, Budget())
    assert sp.clauses[0].ids == ["person:1"] and not sp.clauses[0].exact
    assert "matched by keywords" in sp.facts


def test_a_criterion_outside_the_labels_is_matched_by_similarity_and_lists_nothing_before_it():
    p = plan("Who works on quantum gravity?", ["people"])
    p["descriptors"] = [{"ref": "d1", "population": "people", "attribute": "research_area", "value": "quantum gravity"}]
    sp = compile_plan(p, STORE, Budget())
    c = sp.clauses[0]
    assert c.mode == "set" and c.ids == [] and c.candidates == ["person:1", "person:2", "person:3"]
    assert sp.queries[0].text == "quantum gravity" and sp.queries[0].match


def test_published_with_is_coauthorship():
    sp = compile_plan(plan("Quem já publicou com Ana Silva?", ["people"], "lookup", ["person:1"]), STORE, Budget())
    assert sp.clauses[0].ids == ["person:2"]


def test_area_question_about_publications_is_not_everything():
    sp = compile_plan(plan("Publications about AI by Ana Silva", ["publications"], "lookup", ["person:1"]), STORE, Budget())
    assert set(sp.clauses[0].ids) <= {"publication:100", "publication:101"}


def test_named_person_with_a_group_is_about_the_person():
    p = plan("What research areas are associated with Ana Silva in the IS group?", ["groups", "people"], "lookup",
             ["person:1", "group:is"])
    sp = compile_plan(p, STORE, Budget())
    assert sp.clauses[0].mode == "entity"
    assert {"entity_id": "person:1"} in [q.where for q in sp.queries]


def test_named_person_with_explicit_list_still_follows():
    p = plan("Which projects of the IS group does Ana Silva work on?", ["projects"], "list", ["person:1", "group:is"])
    assert compile_plan(p, STORE, Budget()).clauses[0].mode == "set"


def test_rank_puts_the_entities_matching_the_question_first_and_is_stable_otherwise():
    assert STORE.rank(["project:11", "project:10"], "the project funded by FCT") == ["project:10", "project:11"]
    assert STORE.rank(["project:11", "project:10"], "projects running in 2019") == ["project:10", "project:11"]
    assert STORE.rank(["project:11", "project:10"], "tell me about them") == ["project:11", "project:10"]
    # words of the anchoring names do not count
    assert STORE.rank(["project:11", "project:10"], "FCT", ignore={"fct"}) == ["project:11", "project:10"]


def test_set_evidence_follows_relevance_not_id_order():
    sp = compile_plan(plan("Which project of Bruno Costa was funded by FCT?", ["projects"], "lookup", ["person:2"]),
                      STORE, Budget(evidence_entities=1))
    clause = sp.clauses[0]
    assert clause.mode == "set" and clause.ids[0] == "project:10"
    # the set search covers every member, so retrieval (not the first ids) picks the evidence
    assert sp.queries[0].where == {"entity_id": ["project:10", "project:11"]} and sp.queries[0].clause == 0
    clause.prefer(["project:11"])                                     # the set search ranked P11 first
    assert clause.ids == ["project:11", "project:10"]
    assert clause.facts.index("P11") < clause.facts.index("P10") and "2 projects" in clause.facts


def test_named_entities_get_their_own_search_also_in_a_set_and_are_not_duplicated():
    p = plan("Which researchers of the AC group work with P10?", ["people"], "list", ["group:ac", "project:10"])
    p["entities"].append(dict(p["entities"][0], ref="e3"))           # the same entity linked twice
    p["clauses"][0]["entity_refs"].append("e3")
    sp = compile_plan(p, STORE)
    own = [q.where for q in sp.queries if q.where and isinstance(q.where.get("entity_id"), str)]
    assert own == [{"entity_id": "group:ac"}, {"entity_id": "project:10"}]


def test_an_unmatched_criterion_still_searches_the_named_entities():
    sp = compile_plan(plan("Which projects besides P10 do zzqx?", ["projects"], "list", ["project:10"]), STORE)
    wheres = [q.where for q in sp.queries]
    assert {"entity_id": "project:10"} in wheres and wheres[-1] is None


PROGRAMMES = [{"id": "fct", "patterns": [" fct "]}, {"id": "h2020", "patterns": [" h2020 "]}]
MAP_STORE = EntityStore(INDEX, TAXONOMY, programmes=PROGRAMMES)


def mapped(text, entities, branches, combine="separate", operation="list", topics=("projects",)):
    p = plan(text, topics, operation, entities)
    p["retrieval"] = [dict({"filters": {}, "keywords": []}, **b) for b in branches]
    p["combine"] = combine
    return p


def test_programme_and_status_filters_on_projects():
    assert MAP_STORE.filter_programme(["project:10", "project:11"], ["fct"]) == ["project:10"]
    assert MAP_STORE.filter_status(["project:10", "project:11"], "ongoing", "2026-11-30") == ["project:11"]
    assert MAP_STORE.filter_status(["project:10", "project:11"], "finished", "2026-11-30") == ["project:10"]


def test_map_branch_follows_its_path_and_filter_and_ranks_with_its_keywords():
    p = mapped("Which FCT projects of Bruno Costa?", ["person:2"],
               [{"refs": ["e1"], "path": ["projects"], "target": "project", "filters": {"programme": ["fct"]},
                 "keywords": ["networks"]}])
    sp = compile_plan(p, MAP_STORE)
    c = sp.clauses[0]
    assert c.ids == ["project:10"] and "map" in c.notes and "programme fct" in c.facts
    q = sp.queries[0]                     # the branch keywords alone are matched against its members
    assert (q.text, q.where, q.match, q.pool) == ("networks", {"entity_id": ["project:10"]}, True, 40)


def test_a_filter_that_empties_the_set_is_relaxed():
    p = mapped("Which H2020 projects of Bruno Costa?", ["person:2"],
               [{"refs": ["e1"], "path": ["projects"], "target": "project", "filters": {"programme": ["h2020"]}}])
    c = compile_plan(p, MAP_STORE).clauses[0]
    assert c.ids == ["project:10", "project:11"] and "programme_filter_relaxed" in c.notes


def test_map_two_steps_and_intersection():
    two = mapped("In which groups are the members of P10?", ["project:10"],
                 [{"refs": ["e1"], "path": ["people", "groups"], "target": "group"}], topics=("groups",))
    assert compile_plan(two, MAP_STORE).clauses[0].ids == ["group:ac", "group:is"]
    both = mapped("Projects Ana Silva and Bruno Costa have in common", ["person:1", "person:2"],
                  [{"refs": ["e1"], "path": ["projects"], "target": "project"},
                   {"refs": ["e2"], "path": ["projects"], "target": "project"}], combine="intersect")
    sp = compile_plan(both, MAP_STORE)
    assert len(sp.clauses) == 1 and sp.clauses[0].ids == ["project:10"] and "in common" in sp.clauses[0].facts


def test_a_clause_about_entities_outside_the_map_is_still_compiled():
    p = mapped("Projects of Bruno Costa and what does the IS group study?", ["person:2", "group:is"],
               [{"refs": ["e1"], "path": ["projects"], "target": "project"}])
    sp = compile_plan(p, MAP_STORE)
    assert sp.clauses[0].notes[0] == "map" and len(sp.clauses) == 2


def test_an_empty_intersection_shows_each_branch_and_says_nothing_is_shared():
    p = mapped("Compare the projects of Ana Silva and Carla Dias", ["person:1", "person:3"],
               [{"refs": ["e1"], "path": ["projects"], "target": "project"},
                {"refs": ["e2"], "path": ["coauthors"], "target": "person"}], combine="intersect")
    p["retrieval"][1] = {"refs": ["e2"], "path": ["projects"], "target": "project", "filters": {}, "keywords": []}
    sp = compile_plan(p, MAP_STORE)
    sets = [c for c in sp.clauses if "map" in c.notes]
    assert [c.ids for c in sets] == [["project:10"], []]
    assert all("map_intersect_empty" in c.notes for c in sets) and "none of them shared" in sets[0].facts


def test_a_derived_set_the_map_does_not_reach_is_kept():
    # the question asks for researchers; the map only follows the group's projects
    p = mapped("Which researcher of the AC group works on project P11?", ["group:ac"],
               [{"refs": ["e1"], "path": ["projects"], "target": "project"}], topics=("people",))
    targets = [c.target for c in compile_plan(p, MAP_STORE).clauses]
    assert targets == ["project", "person"]


def test_a_person_profile_names_their_projects_most_recent_first():
    sp = compile_plan(plan("Tell me about Bruno Costa", ["people"], "describe", ["person:2"], intent="explanation"),
                      STORE, Budget())
    assert sp.facts.index("project: P11") < sp.facts.index("project: P10")


def test_a_long_project_list_is_cut_with_a_count():
    from query_understanding.structured import PROFILE_PROJECTS
    many = {f"project:{n}": {"id": f"project:{n}", "title": f"Q{n}", "start": f"20{n}-01-01", "members": ["person:9"],
                             "groups": []} for n in range(10, 10 + PROFILE_PROJECTS + 2)}
    index = {**INDEX, "people": {**INDEX["people"], "person:9": person(9, "Dora Reis", ["ac"], projects=list(many))},
             "projects": {**INDEX["projects"], **many}}
    store = EntityStore(index, TAXONOMY)
    sp = compile_plan(plan("Tell me about Dora Reis", ["people"], "describe", ["person:9"], intent="explanation"),
                      store, Budget())
    assert sp.facts.count("project: Q") == PROFILE_PROJECTS
    assert "and 2 older projects" in sp.facts and "project: Q16" in sp.facts and "project: Q10" not in sp.facts


def test_a_map_branch_ending_at_a_type_the_question_does_not_ask_for_is_dropped():
    p = mapped("Which researcher of the AC group works on P10?", ["group:ac", "project:10"],
               [{"refs": ["e1"], "path": ["people", "groups"], "target": "group"},
                {"refs": ["e2"], "path": ["people"], "target": "person"}])
    targets = [c.target for c in compile_plan(p, MAP_STORE).clauses if "map" in c.notes]
    assert targets == ["person"]


def _matched_clause(ids, bonus=()):
    from query_understanding.structured import ClauseResult
    seen = {}

    def bands(matched, possible, rest):
        seen.update(matched=matched, possible=possible, rest=rest)
        return "banded"
    return ClauseResult(mode="set", target="project", ids=list(ids), bonus=set(bonus), candidates=list(ids),
                        render_bands=bands, budget=Budget()), seen


def test_match_bands_members_relative_to_the_best_with_floors():
    c, seen = _matched_clause(["p1", "p2", "p3", "p4", "p5"])
    c.match({"p1": 8.0, "p2": 5.3, "p3": 4.1, "p4": -9.0})        # p5 never reached the reranked pool
    assert (seen["matched"], seen["possible"], seen["rest"]) == (["p1", "p2"], ["p3"], 2)
    assert c.ids == ["p1", "p2", "p3"] and c.facts == "banded" and "match:2/1/2" in c.notes


def test_match_with_a_weak_best_has_no_match_but_keeps_the_close_ones_as_possible():
    c, seen = _matched_clause(["p1", "p2", "p3"])
    c.match({"p1": 0.5, "p2": -2.0, "p3": -8.0})
    assert (seen["matched"], seen["possible"], seen["rest"]) == ([], ["p1", "p2"], 1)


def test_a_labelled_member_counts_as_a_match_from_the_possible_band():
    c, seen = _matched_clause(["p1", "p2", "p3"], bonus={"p2", "p3"})
    c.match({"p1": 6.0, "p2": 1.5})                                 # p3 labelled but not scored
    assert seen["matched"] == ["p1", "p2"] and seen["possible"] == ["p3"]


def test_no_scores_leave_the_set_as_built():
    c, seen = _matched_clause(["p1", "p2"])
    c.match({})
    assert c.ids == ["p1", "p2"] and not seen


def test_topic_terms_drop_the_anchor_names_and_need_a_marker_for_a_map_branch():
    from query_understanding.structured import _topic_terms
    q = "Which projects of Bruno Costa are about health informatics?"
    assert _topic_terms(q, ["person:2"], MAP_STORE) == ["health", "informatics"]
    assert _topic_terms(q, ["person:2"], MAP_STORE, after_marker=True) == ["health", "informatics"]
    assert _topic_terms("Which FCT projects has Bruno Costa led?", ["person:2"], MAP_STORE, after_marker=True) == []


def test_a_relation_set_with_a_stated_topic_is_matched_on_it():
    sp = compile_plan(plan("Which projects of Bruno Costa are about web networks?", ["projects"], "list", ["person:2"]),
                      MAP_STORE)
    q = sp.queries[0]
    assert q.match and q.text == "web networks"
