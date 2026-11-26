"""Compile a query-understanding plan into structured operations over the entity index.

Each clause of the plan becomes one of:

    set      the answer is a set of entities: follow a relation from the named entities
             (group -> members, person -> projects, ...), and/or take the members of a research
             area (with its sub-areas), then filter by years. The set is exact; it is rendered as
             compact rows under a token budget (count + per-group breakdown + first rows), and
             evidence is retrieved only for the first rows (one chunk per entity).
    entity   the answer is about named entities: retrieval filtered to each entity's chunks
             (narrowed to a section when the question targets publications or projects), plus a
             short structured profile of each entity.
    open     nothing structured to use: the unfiltered search on the whole question.

The unfiltered search on the whole question is always kept as an extra sub-query, so a wrong
compilation can narrow the context but never empty it. When the plan routes to the funding calls
and names a CISUC group or person, the calls are searched with that entity's research profile
(declared interests, topics, keywords) instead of the question text.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .entity_store import EntityStore, estimate_tokens, type_of

TOPIC_TO_TYPE = {"people": "person", "projects": "project", "publications": "publication", "groups": "group"}
POPULATION_TO_TYPE = {"people": "person", "researchers": "person", "projects": "project",
                      "publications": "publication", "groups": "group"}
LABEL = {"person": "researchers", "project": "projects", "publication": "publications", "group": "research groups"}
SECTION_FOR_TARGET = {"publication": "Publications", "project": "Projects"}
LEADER_WORDS = {"leader", "leaders", "lead", "leads", "head", "coordinator", "coordinates", "director",
                "lider", "lidera", "lideres", "coordenador", "coordenadora", "coordena", "responsavel", "diretor"}
COAUTHOR_WORDS = {"coauthor", "coauthors", "coauthored", "coautor", "coautores", "coautora", "coautoria"}
PARTNER_WORDS = {"collaborated", "collaborates", "collaborators", "collaborator", "colaborou", "colaboradores",
                 "colabora", "trabalhou", "worked", "partners", "parceiros"}
SET_OPERATIONS = {"list", "count"}


def _words(text: str) -> set[str]:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return set(re.findall(r"\w+", s))


@dataclass
class Budget:
    max_rows: int = 30
    max_fact_tokens: int = 1200
    evidence_entities: int = 8
    top_k: int = 15


@dataclass
class SubQuery:
    text: str
    where: dict[str, Any] | None
    top_k: int
    source: str = "cisuc"
    diversify: str | None = None


@dataclass
class ClauseResult:
    mode: str
    target: str | None = None
    ids: list[str] = field(default_factory=list)
    facts: str = ""
    queries: list[SubQuery] = field(default_factory=list)
    exact: bool = True
    notes: list[str] = field(default_factory=list)


@dataclass
class StructuredPlan:
    clauses: list[ClauseResult]
    calls_query: str | None = None

    @property
    def facts(self) -> str:
        return "\n\n".join(c.facts for c in self.clauses if c.facts)

    @property
    def queries(self) -> list[SubQuery]:
        return [q for c in self.clauses for q in c.queries]


def _target(clause: dict[str, Any], plan: dict[str, Any]) -> str | None:
    for d in plan.get("descriptors") or []:
        if d.get("ref") in clause.get("descriptor_refs", []) and d.get("population") in POPULATION_TO_TYPE:
            return POPULATION_TO_TYPE[d["population"]]
    for t in clause.get("topics") or plan.get("topics") or []:
        if t in TOPIC_TO_TYPE:
            return TOPIC_TO_TYPE[t]
    return None


def _anchors(clause: dict[str, Any], plan: dict[str, Any], store: EntityStore) -> list[str]:
    refs = set(clause.get("entity_refs") or [])
    out = []
    for e in plan.get("entities") or []:
        if (not refs or e.get("ref") in refs) and not e.get("ambiguous") and store.get(e.get("id", "")):
            out.append(e["id"])
    return out


def _years(plan: dict[str, Any]) -> tuple[int | None, int | None]:
    c = plan.get("constraints") or {}
    return c.get("year_from"), c.get("year_to")


def compile_clause(clause: dict[str, Any], plan: dict[str, Any], store: EntityStore, budget: Budget) -> ClauseResult:
    text = clause.get("text") or plan.get("query", "")
    target = _target(clause, plan)
    anchors = _anchors(clause, plan, store)
    areas = store.resolve_areas(text)
    lo, hi = _years(plan)
    operation = clause.get("operation") or plan.get("operation")
    words = _words(text)

    if anchors and "calls" in (clause.get("topics") or plan.get("topics") or []):
        return _render_entities(text, anchors, None, store, budget)
    cross = [a for a in anchors if target and type_of(a) != target]
    person_relation = None
    if target == "person" and any(type_of(a) == "person" for a in anchors):
        if words & COAUTHOR_WORDS or "co-author" in text.lower() or "co-autor" in text.lower():
            person_relation = "coauthor"
        elif words & PARTNER_WORDS:
            person_relation = "partner"
        elif operation in SET_OPERATIONS:
            person_relation = "coauthor"
    cross = [a for a in cross if not (person_relation and type_of(a) == "person")]
    want_set = target in ("person", "project", "publication", "group") and (
        operation in SET_OPERATIONS or bool(cross) or bool(person_relation)
        or (bool(areas) and target in ("person", "project")))

    if want_set and target:
        ids: list[str] | None = None
        desc: list[str] = []
        exact = True
        notes: list[str] = []
        if cross:
            rel_target = "leader" if target == "person" and words & LEADER_WORDS and any(
                type_of(a) == "group" for a in cross) else target
            ids = store.follow(cross, rel_target)
            desc.append(("leaders of " if rel_target == "leader" else "related to ") + ", ".join(store.name(a) for a in cross))
        elif person_relation == "partner":
            people = [a for a in anchors if type_of(a) == "person"]
            ids = sorted(set(store.follow(store.follow(people, "project"), "person")) - set(people))
            desc.append("project partners of " + ", ".join(store.name(a) for a in people))
        elif person_relation == "coauthor":
            people = [a for a in anchors if type_of(a) == "person"]
            ids = store.follow(people, "person")
            desc.append("co-authors of " + ", ".join(store.name(a) for a in people))
        if cross and person_relation and ids is not None:
            people = [a for a in anchors if type_of(a) == "person"]
            groups = [a for a in anchors if type_of(a) == "group"]
            rel = store.follow(store.follow(people, "project"), "person") if person_relation == "partner" \
                else store.follow(people, "person")
            members = set(store.follow(groups, "person")) if groups else set(ids)
            ids = sorted((set(rel) - set(people)) & members)
            desc = [f"{'project partners' if person_relation == 'partner' else 'co-authors'} of "
                    + ", ".join(store.name(a) for a in people)] + ([f"in {', '.join(store.name(g) for g in groups)}"] if groups else [])
        if areas and target in ("person", "project"):
            by_area = set().union(*(store.members(a, target) for a in areas))
            ids = sorted(by_area if ids is None else set(ids) & by_area)
            desc.append("research area " + " / ".join(store.areas[a]["name"] for a in areas))
            notes.append("areas_automatic")
            exact = False
            unlabelled = store.unlabelled(target)
            if unlabelled:
                notes.append(f"unlabelled:{unlabelled}")
        if ids is None:
            ids = store.all_of(target)
            desc.append("all")
        ids = store.filter_years(ids, lo, hi)
        if lo is not None or hi is not None:
            desc.append(f"years {lo or '...'}-{hi or '...'}")
        return _render_set(text, target, ids, desc, exact, notes, store, budget, anchors)

    if anchors:
        return _render_entities(text, anchors, target, store, budget)
    return ClauseResult(mode="open", queries=[SubQuery(text, None, budget.top_k)])


def _render_set(text: str, target: str, ids: list[str], desc: list[str], exact: bool, notes: list[str],
                store: EntityStore, budget: Budget, anchors: list[str]) -> ClauseResult:
    lines, left_out = store.rows(ids, budget.max_rows, budget.max_fact_tokens)
    kind = "Exact result" if exact else "Result (research areas classified automatically from profile text)"
    head = f"{kind} from the CISUC structured index: {len(ids)} {LABEL[target]} ({'; '.join(desc)})."
    parts = [head]
    if target in ("person", "project") and ids:
        breakdown = store.group_breakdown(ids)
        if breakdown:
            parts.append("By research group: " + ", ".join(f"{k} {v}" for k, v in breakdown.items()) + ".")
    missing = next((n.split(":", 1)[1] for n in notes if n.startswith("unlabelled:")), None)
    if missing:
        parts.append(f"{missing} {LABEL[target]} have no area classification and may be missing from this list.")
    if lines:
        parts.append("\n".join(f"- {line}" for line in lines))
    if left_out:
        parts.append(f"... and {left_out} more not listed here; offer to narrow by group, area or years.")
    if not ids:
        parts.append("The structured index has no matching entries.")
    shown = ids[: min(len(lines), budget.evidence_entities)]
    queries = []
    if shown and target in ("person", "project", "group"):
        queries.append(SubQuery(text, {"entity_id": shown}, len(shown), diversify="entity_id"))
    owners = [a for a in anchors if type_of(a) == "person"]
    if target in SECTION_FOR_TARGET and owners:
        queries.append(SubQuery(text, {"entity_id": owners, "Section": SECTION_FOR_TARGET[target]}, budget.evidence_entities))
    queries.append(SubQuery(text, None, budget.top_k))
    return ClauseResult(mode="set", target=target, ids=ids, facts="\n".join(parts), queries=queries,
                        exact=exact, notes=notes)


def _render_entities(text: str, anchors: list[str], target: str | None, store: EntityStore,
                     budget: Budget) -> ClauseResult:
    share = max(3, budget.top_k // max(1, len(anchors)))
    queries: list[SubQuery] = []
    facts = []
    for a in anchors:
        e = store.get(a) or {}
        where: dict[str, Any] = {"entity_id": a}
        if type_of(a) == "person" and target in SECTION_FOR_TARGET:
            where["Section"] = SECTION_FOR_TARGET[target]
        queries.append(SubQuery(text, where, share))
        if type_of(a) == "person":
            facts.append(f"- {store.row(a)} | {len(e.get('projects') or [])} projects, "
                         f"{len(e.get('publications') or [])} publications in the index")
        elif type_of(a) in ("project", "group"):
            facts.append(f"- {store.row(a)}")
    queries.append(SubQuery(text, None, budget.top_k))
    block = "Structured profile from the CISUC index:\n" + "\n".join(facts) if facts else ""
    if block and estimate_tokens(block) > budget.max_fact_tokens:
        block = block[: int(budget.max_fact_tokens * 3.5)]
    return ClauseResult(mode="entity", target=target, ids=anchors, facts=block, queries=queries)


def compile_plan(plan: dict[str, Any], store: EntityStore, budget: Budget | None = None,
                 calls_enabled: bool = False) -> StructuredPlan:
    budget = budget or Budget()
    clauses = plan.get("clauses") or [{"text": plan.get("query", ""), "entity_refs": [], "topics": plan.get("topics", []),
                                        "operation": plan.get("operation")}]
    results = [compile_clause(c, plan, store, budget) for c in clauses]
    calls_query = None
    if calls_enabled and ("calls" in (plan.get("topics") or []) or plan.get("intent") == "web_fetch"):
        anchors = [a for c in clauses for a in _anchors(c, plan, store)]
        people = [a for a in anchors if type_of(a) == "person"]
        people += store.follow([a for a in anchors if type_of(a) == "group"], "person")
        profile = store.interests_profile(people + [a for a in anchors if type_of(a) == "project"])
        calls_query = "; ".join(profile) if profile else plan.get("query", "")
    return StructuredPlan(results, calls_query)
