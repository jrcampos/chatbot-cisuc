"""Compile a query-understanding plan into structured operations over the entity index.

Each clause of the plan becomes one of:

    set      the answer is a set of entities: follow a relation from the named entities
             (group -> members, person -> projects, ...), and/or take the members of a research
             area (with its sub-areas), then filter by years. The set is exact; it is ordered by
             relevance to the question (funder, dates, topics it names) and rendered as compact rows
             under a token budget (count + per-group breakdown + first rows). Evidence is retrieved for
             the first rows (one chunk per entity) and for each named entity (its own chunks).
    entity   the answer is about named entities: retrieval filtered to each entity's chunks
             (narrowed to a section when the question targets publications or projects), plus a
             short structured profile of each entity.
    open     nothing structured to use: the unfiltered search on the whole question, plus a search
             restricted to each named entity's chunks when the message names any.

The unfiltered search on the whole question is always kept as an extra sub-query, so a wrong
compilation can narrow the context but never empty it. When the plan routes to the funding calls
and names a CISUC group or person, the calls are searched with that entity's research profile
(declared interests, topics, keywords) instead of the question text.
"""
from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .entity_store import EntityStore, estimate_tokens, type_of
from .switches import enabled

TOPIC_TO_TYPE = {"people": "person", "projects": "project", "publications": "publication", "groups": "group"}
POPULATION_TO_TYPE = {"people": "person", "researchers": "person", "projects": "project",
                      "publications": "publication", "groups": "group"}
LABEL = {"person": "researchers", "project": "projects", "publication": "publications", "group": "research groups"}
SECTION_FOR_TARGET = {"publication": "Publications", "project": "Projects"}
LEADER_WORDS = {"leader", "leaders", "lead", "leads", "head", "coordinator", "coordinates", "director",
                "lider", "lidera", "lideres", "coordenador", "coordenadora", "coordena", "responsavel", "diretor"}
COAUTHOR_WORDS = {"coauthor", "coauthors", "coauthored", "coautor", "coautores", "coautora", "coautoria",
                  "published", "publicou", "publicaram", "publicado"}
COMMON_WORDS = {"common", "comum", "both", "ambos", "ambas", "shared", "share", "partilham", "partilhados",
                "together", "juntos", "juntas"}
# Population nouns: the first one in the question names what is asked for ("which GROUPS do the
# members of project X belong to" asks for groups, although it also mentions members).
POPULATION_WORDS: list[tuple[str, str]] = [
    (r"\b(who|quem|researchers?|investigador(?:a|es|as)?|people|pessoas|members|membros)\b", "person"),
    (r"\b(projects?|projetos?|projectos?)\b", "project"),
    (r"\b(groups?|grupos?)\b", "group"),
    (r"\b(publications?|publica[cç](?:ao|oes|ão|ões)|papers?|artigos?|articles?)\b", "publication"),
]
STOP = {"which", "what", "who", "whom", "with", "that", "this", "there", "their", "about", "works", "work", "working",
        "does", "have", "has", "from", "cisuc", "centre", "center", "research", "researchers", "projects", "people",
        "quais", "qual", "quem", "como", "trabalha", "trabalham", "sobre", "temos", "existem", "investigadores",
        "projetos", "projectos", "grupo", "grupos", "group", "groups", "area", "areas", "field", "topic", "topics",
        "list", "lista", "many", "quantos", "quantas", "todos", "todas", "all", "the", "and", "for", "are", "sao",
        "dos", "das", "nos", "nas", "uma", "um", "do", "da", "de", "em", "no", "na", "os", "as", "on", "in", "of", "at",
        "researcher", "project", "person", "investigador", "investigadora", "projeto", "projecto", "pessoas"}
SHORT_STOP = {"has", "had", "did", "was", "who", "how", "why", "any", "can", "its", "per", "not", "but", "our", "you",
              "his", "her", "use", "com", "por", "que", "foi", "tem", "ser", "sua", "seu", "sem", "mais", "pela", "pelo"}
PARTNER_WORDS = {"collaborated", "collaborates", "collaborators", "collaborator", "colaborou", "colaboradores",
                 "colabora", "trabalhou", "worked", "partners", "parceiros"}
SET_OPERATIONS = {"list", "count"}


TOPIC_MARKERS = re.compile(r"\b(?:about|on the topic of|related to|in the (?:area|field) of|focus(?:ed|ing)? on|"
                           r"sobre|relacionad[oa]s? com|na area de|focad[oa]s? em)\b\s+(.*)$")


def _topic_terms(text: str, anchors: list[str], store: EntityStore, after_marker: bool = False) -> list[str]:
    """The topic words of a question: its content words without the names of the entities it starts from
    (a name is a relation, not a topic). With after_marker, only the words after 'about', 'related to'...,
    so that a pure relation question ('Which FCT projects has X led?') has no topic."""
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    if after_marker:
        m = TOPIC_MARKERS.search(s)
        if not m:
            return []
        s = m.group(1)
    names = {w for a in anchors for w in _words(store.name(a))}
    return [w for w in re.findall(r"\w+", s)
            if len(w) > 2 and not w.isdigit() and w not in STOP and w not in SHORT_STOP and w not in names]


def _words_ordered(text: str) -> list[str]:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.findall(r"\w+", s)


def _criterion(clause: dict[str, Any], plan: dict[str, Any]) -> str | None:
    """The free-text criterion of a set question ('people who work on X' -> X), from the plan."""
    for d in plan.get("descriptors") or []:
        refs = clause.get("descriptor_refs") or []
        if (not refs or d.get("ref") in refs) and d.get("attribute") == "research_area" and d.get("value"):
            return str(d["value"])
    return None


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
    anchor_chunks: int = 3
    max_anchor_queries: int = 4
    max_set_filter: int = 400       # ids in one filtered search over a set (the RAG accepts up to 400)
    # Matching a set's members against a topic (the reranker's score of each member's best chunk):
    # match if score >= max(match_floor, best - match_margin), possible if >= max(possible_floor,
    # best - possible_margin), no match below. Relative to the best because scores are not calibrated
    # across queries; the floors stop the best of a bad lot from counting as a match.
    match_k: int = 40               # chunks a match search returns (its reranked pool is 3x)
    match_floor: float = 1.0
    match_margin: float = 3.0
    possible_floor: float = -3.0
    possible_margin: float = 6.0
    max_possible_rows: int = 5


@dataclass
class SubQuery:
    text: str
    where: dict[str, Any] | None
    top_k: int
    source: str = "cisuc"
    diversify: str | None = None
    clause: int | None = None       # index of the clause whose set this search ranks (None: not a set search)
    pool: int | None = None         # chunks to request when more are needed than kept (a match search)
    match: bool = False             # a match search: its scores band the clause's set (ClauseResult.match)


@dataclass
class ClauseResult:
    mode: str
    target: str | None = None
    ids: list[str] = field(default_factory=list)
    facts: str = ""
    queries: list[SubQuery] = field(default_factory=list)
    exact: bool = True
    notes: list[str] = field(default_factory=list)
    render: Callable[[list[str]], str] | None = field(default=None, repr=False)
    bonus: set[str] = field(default_factory=set)        # members a label already marks as matching
    candidates: list[str] = field(default_factory=list)  # what a match search scores (ids: the list before it)
    render_bands: Callable[[list[str], list[str], int], str] | None = field(default=None, repr=False)
    budget: Budget | None = field(default=None, repr=False)

    def match(self, scores: dict[str, float]) -> None:
        """Band the set by each member's best reranker score for the match terms: match / possible / no
        match (see Budget). A labelled member counts as a match from the possible band. With no score at
        all (the search failed) the set stays as it was built."""
        if self.render_bands is None or self.budget is None:
            return
        members = set(self.candidates or self.ids)
        scored = {i: s for i, s in scores.items() if i in members}
        if not scored:
            return
        b = self.budget
        best = max(scored.values())
        hi = max(b.match_floor, best - b.match_margin)
        lo = max(b.possible_floor, best - b.possible_margin)
        order = sorted(scored, key=lambda i: -scored[i])
        matched = [i for i in order if scored[i] >= hi or (i in self.bonus and scored[i] >= lo)]
        chosen = set(matched)
        possible = [i for i in order if i not in chosen and scored[i] >= lo]
        possible += [i for i in (self.candidates or self.ids) if i in self.bonus and i not in scored]
        rest = len(members) - len(matched) - len(possible)
        self.facts = self.render_bands(matched, possible, rest)
        self.ids = matched + possible
        self.notes.append(f"match:{len(matched)}/{len(possible)}/{rest}")

    def prefer(self, first: list[str]) -> None:
        """Re-render a set with these ids first (in this order), the rest after in their current order:
        the set search's ranking of the members decides which rows are shown and in what order."""
        if self.render is None:
            return
        known = set(self.ids)
        head = [i for i in dict.fromkeys(first) if i in known]
        chosen = set(head)
        self.ids = head + [i for i in self.ids if i not in chosen]
        self.facts = self.render(self.ids)


@dataclass
class StructuredPlan:
    clauses: list[ClauseResult]
    calls_query: str | None = None

    @property
    def facts(self) -> str:
        # QU_FACTS_SKIP_EMPTY: a set with no rows says nothing reliable ("no entry in the index" is not "it does
        # not exist"), so it is neither shown to the generator nor counted as a context
        skip = enabled("QU_FACTS_SKIP_EMPTY")
        return "\n\n".join(c.facts for c in self.clauses if c.facts and not (
            skip and c.mode == "set" and not c.ids and not any(n.startswith("breakdown:") for n in c.notes)))

    @property
    def queries(self) -> list[SubQuery]:
        return [q for c in self.clauses for q in c.queries]


def _target(clause: dict[str, Any], plan: dict[str, Any]) -> str | None:
    text = " ".join(_words_ordered(clause.get("text") or plan.get("query", "")))
    first = None
    for pattern, kind in POPULATION_WORDS:
        m = re.search(pattern, text)
        if m and (first is None or m.start() < first[0]):
            first = (m.start(), kind)
    if first:
        return first[1]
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
        if (not refs or e.get("ref") in refs) and not e.get("ambiguous") and store.get(e.get("id", "")) \
                and e["id"] not in out:
            out.append(e["id"])
    return out


def _anchor_queries(text: str, anchors: list[str], budget: Budget) -> list[SubQuery]:
    """One search restricted to each named entity's own chunks, so a named entity always has evidence
    even when the clause's set is about other entities."""
    return [SubQuery(text, {"entity_id": a}, budget.anchor_chunks) for a in anchors[: budget.max_anchor_queries]]


def _years(plan: dict[str, Any]) -> tuple[int | None, int | None]:
    c = plan.get("constraints") or {}
    return c.get("year_from"), c.get("year_to")


def _intersection(target: str | None, anchors: list[str], words: set[str],
                  store: EntityStore) -> tuple[list[str], list[str]] | None:
    """QU_INTERSECT: asked for people with a group AND a project linked, answer with those in both. A person named
    alongside them only describes ("the group led by X") and is left out. Returns (ids, entities used), or None to
    keep the usual compilation (also when the intersection is empty: it never produces a "0 results" block)."""
    linked = [a for a in anchors if type_of(a) in ("group", "project")]
    if target != "person" or len({type_of(a) for a in linked}) < 2:
        return None
    if words & LEADER_WORDS and not any(type_of(a) == "person" for a in anchors):
        return None                                    # "who leads ...": a leader question, not a membership one
    ids = sorted(set.intersection(*(set(store.follow([a], target)) for a in linked)) - set(anchors))
    return (ids, linked) if ids else None


def compile_clause(clause: dict[str, Any], plan: dict[str, Any], store: EntityStore, budget: Budget) -> ClauseResult:
    text = clause.get("text") or plan.get("query", "")
    target = _target(clause, plan)
    anchors = _anchors(clause, plan, store)
    criterion = _criterion(clause, plan)
    areas = store.resolve_areas(criterion) if criterion else []
    areas = areas or store.resolve_areas(text)
    lo, hi = _years(plan)
    operation = clause.get("operation") or plan.get("operation")
    words = _words(text)

    if anchors and "calls" in (clause.get("topics") or plan.get("topics") or []):
        return _render_entities(text, anchors, None, store, budget)
    if enabled("QU_INTERSECT"):
        shared = _intersection(target, anchors, words, store)
        if shared:
            ids, linked = shared
            return _render_set(text, target, ids, ["both in " + " and ".join(store.name(a) for a in linked)],
                               True, [], store, budget, anchors)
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
    # "X in the bAI group": a named person plus a named entity of the asked-for type makes that entity
    # context, not a set to enumerate, unless a list/count or an explicit relation is asked for.
    if (any(type_of(a) == "person" for a in anchors) and any(type_of(a) == target for a in anchors)
            and not person_relation and operation not in SET_OPERATIONS and not words & LEADER_WORDS):
        cross = []
    want_set = target in ("person", "project", "publication", "group") and (
        operation in SET_OPERATIONS or bool(cross) or bool(person_relation)
        or (bool(areas) and target in ("person", "project", "group"))
        or (bool(criterion) and target in ("person", "project")))
    # QU_ENTITY_PRECEDENCE: a linked entity of the asked-for type is looked up, not turned into a set over
    # every entity of that type ("the objective of the Health Mining project": the area word 'health' is in
    # the project's own name, and 'main objective' became a topic filter over all 394 projects).
    if (enabled("QU_ENTITY_PRECEDENCE") and want_set and not cross and not person_relation
            and operation not in SET_OPERATIONS and any(type_of(a) == target for a in anchors)):
        want_set = False

    if want_set and target:
        ids: list[str] | None = None
        desc: list[str] = []
        exact = True
        notes: list[str] = []
        if cross:
            rel_target = "leader" if target == "person" and words & LEADER_WORDS and any(
                type_of(a) == "group" for a in cross) else target
            if len(cross) > 1 and words & COMMON_WORDS:
                ids = sorted(set.intersection(*(set(store.follow([a], rel_target)) for a in cross)))
                desc.append("shared by " + " and ".join(store.name(a) for a in cross))
            else:
                ids = store.follow(cross, rel_target)
                desc.append(("leaders of " if rel_target == "leader" else "related to ")
                            + ", ".join(store.name(a) for a in cross))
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
        if areas and target == "group":
            people = set().union(*(store.members(a, "person") for a in areas))
            counts = store.group_breakdown(sorted(people))
            ranked = [f"group:{acr.lower()}" for acr in counts]
            ids = ranked if ids is None else [g for g in ranked if g in set(ids)]
            desc.append("with researchers in " + " / ".join(store.areas[a]["name"] for a in areas))
            notes.append("breakdown:" + ", ".join(f"{k} {v}" for k, v in counts.items()))
            notes.append("areas_automatic")
            exact = False
        match_terms: str | None = None
        bonus: set[str] = set()
        stated = _topic_terms(text, anchors, store, after_marker=True) if ids is not None else []
        if target in ("person", "project") and (areas or criterion or ids is None or stated):
            # A topic is decided by text similarity over the candidates (the relation's set, else every
            # person/project): the area labels and the keyword matches in the index fields only count as a
            # bonus, so an unlabelled or differently worded member can still match.
            terms = stated or _topic_terms(criterion or text, anchors, store)
            if areas:
                bonus |= set().union(*(store.members(a, target) for a in areas))
                notes.append("areas_automatic")
            elif terms:
                bonus |= set(store.match_terms(terms, target))
                notes.append("keyword_match")
            if areas or criterion or terms:
                match_terms = criterion or " ".join(terms) or " / ".join(store.areas[a]["name"] for a in areas)
                if ids is None:
                    ids = store.all_of(target)
                    desc.append("all")
                desc.append(f"about '{match_terms}'")
                exact = False
        if ids is None:
            ids = store.all_of(target)
            desc.append("all")
        ids = store.filter_years(ids, lo, hi)
        if lo is not None or hi is not None:
            desc.append(f"years {lo or '...'}-{hi or '...'}")
        if target == "project":
            c = plan.get("constraints") or {}
            ids = _hard_filters(ids, {"programme": c.get("programme"), "status": c.get("status")}, store, desc, notes)
        candidates = None
        if match_terms:
            # Until the match search answers (or if it fails), the set shows only the labelled members.
            candidates = ids
            ids = [i for i in candidates if i in bonus]
        return _render_set(text, target, ids, desc, exact, notes, store, budget, anchors,
                           match_terms=match_terms, bonus=bonus, candidates=candidates)

    if anchors:
        return _render_entities(text, anchors, target, store, budget)
    return ClauseResult(mode="open", queries=[SubQuery(text, None, budget.top_k)])


def _render_set(text: str, target: str, ids: list[str], desc: list[str], exact: bool, notes: list[str],
                store: EntityStore, budget: Budget, anchors: list[str], match_terms: str | None = None,
                bonus: set[str] | None = None, candidates: list[str] | None = None) -> ClauseResult:
    # Before retrieval, order the set by the question's words found in the index fields (funder, dates,
    # topics); the set search below then re-orders it by the members' own chunks (ClauseResult.prefer).
    # A breakdown order (most researchers first) is the answer itself and is kept.
    keep_order = any(n.startswith("breakdown:") for n in notes)
    if not keep_order:
        ids = store.rank(ids, text, ignore={w for a in anchors for w in _words(store.name(a))})
    if exact:
        kind = "Exact result"
    elif "keyword_match" in notes:
        kind = "Partial result (matched by keywords; others may exist)"
    else:
        kind = "Result (research areas classified automatically from profile text)"
    override = next((n.split(":", 1)[1] for n in notes if n.startswith("breakdown:")), None)

    def render(ordered: list[str]) -> str:
        lines, left_out = store.rows(ordered, budget.max_rows, budget.max_fact_tokens)
        parts = [f"{kind} from the CISUC structured index: {len(ordered)} {LABEL[target]} ({'; '.join(desc)})."]
        if override:
            parts.append(f"By research group: {override}.")
        elif target in ("person", "project") and ordered:
            breakdown = store.group_breakdown(ordered)
            if breakdown:
                parts.append("By research group: " + ", ".join(f"{k} {v}" for k, v in breakdown.items()) + ".")
        if lines:
            parts.append("\n".join(f"- {line}" for line in lines))
        if left_out:
            parts.append(f"... and {left_out} more not listed here; offer to narrow by group, area or years.")
        if not ordered:
            parts.append("The structured index has no matching entries.")
        return "\n".join(parts)

    def render_bands(matched: list[str], possible: list[str], rest: int) -> str:
        total = len(matched) + len(possible) + rest
        parts = [(f"Result from the CISUC structured index and text similarity: of {total} {LABEL[target]} "
                  f"({'; '.join(desc)}), {len(matched)} match '{match_terms}'.")]
        if matched:
            breakdown = store.group_breakdown(matched) if target in ("person", "project") else {}
            if breakdown:
                parts.append("By research group: " + ", ".join(f"{k} {v}" for k, v in breakdown.items()) + ".")
            lines, left_out = store.rows(matched, budget.max_rows, budget.max_fact_tokens)
            parts.append("\n".join(f"- {line}" for line in lines))
            if left_out:
                parts.append(f"... and {left_out} more matching, not listed here.")
        else:
            parts.append(f"None of them clearly matches '{match_terms}'.")
        if possible:
            lines, _ = store.rows(possible, budget.max_possible_rows, budget.max_fact_tokens // 3)
            parts.append(f"Possibly related (weaker match; check the evidence before stating it), {len(possible)}:\n"
                         + "\n".join(f"- {line}" for line in lines))
        if rest:
            parts.append(f"The other {rest} do not match.")
        parts.append("Matching is by text similarity of their descriptions: it can miss or include borderline items.")
        return "\n".join(parts)

    queries = []
    if (candidates or ids) and match_terms and target in ("person", "project"):
        # Match: the full retrieval over the members' chunks with the match terms only; each member's best
        # reranker score bands the set (ClauseResult.match), its best chunks are the evidence.
        pool = candidates or ids
        queries.append(SubQuery(match_terms, {"entity_id": pool[: budget.max_set_filter]}, budget.evidence_entities,
                                diversify="entity_id", clause=-1, pool=budget.match_k, match=True))
    elif ids and target in ("person", "project", "group"):
        # The full retrieval (BM25 + vectors + reranker) with the question, restricted to the chunks of the
        # set's members: it picks the members the question describes (funder, topic, dates), one chunk each.
        queries.append(SubQuery(text, {"entity_id": ids[: budget.max_set_filter]}, budget.evidence_entities,
                                diversify="entity_id", clause=-1))
    queries += _anchor_queries(text, [a for a in anchors if a not in set(ids)], budget)
    owners = [a for a in anchors if type_of(a) == "person"]
    if target in SECTION_FOR_TARGET and owners:
        queries.append(SubQuery(text, {"entity_id": owners, "Section": SECTION_FOR_TARGET[target]}, budget.evidence_entities))
    queries.append(SubQuery(text, None, budget.top_k))
    matching = bool(match_terms) and target in ("person", "project")
    return ClauseResult(mode="set", target=target, ids=ids, facts=render(ids), queries=queries, exact=exact,
                        notes=notes, render=None if keep_order or matching else render, bonus=set(bonus or ()),
                        render_bands=render_bands if matching else None, budget=budget,
                        candidates=list(candidates or ids) if matching else [])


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
            facts.extend(_project_lines(e.get("projects") or [], store))
        elif type_of(a) in ("project", "group"):
            facts.append(f"- {store.row(a)}")
    queries.append(SubQuery(text, None, budget.top_k))
    block = "Structured profile from the CISUC index:\n" + "\n".join(facts) if facts else ""
    if block and estimate_tokens(block) > budget.max_fact_tokens:
        block = block[: int(budget.max_fact_tokens * 3.5)]
    return ClauseResult(mode="entity", target=target, ids=anchors, facts=block, queries=queries)


PROFILE_PROJECTS = 5


def _project_lines(project_ids: list[str], store: EntityStore) -> list[str]:
    """A person's projects by name, most recent first: all of them up to PROFILE_PROJECTS, else the most
    recent ones and how many more (a count alone does not let the answer name them)."""
    ids = [p for p in project_ids if store.get(p)]
    ids.sort(key=lambda p: (store.get(p) or {}).get("start") or "", reverse=True)
    lines = [f"  - project: {store.row(p)}" for p in ids[:PROFILE_PROJECTS]]
    if len(ids) > PROFILE_PROJECTS:
        lines.append(f"  - ... and {len(ids) - PROFILE_PROJECTS} older projects")
    return lines


# relation name of the retrieval map -> relation target in the entity store
MAP_STEP = {"projects": "project", "publications": "publication", "coauthors": "person", "groups": "group",
            "people": "person", "leaders": "leader"}
STEP_LABEL = {"projects": "projects", "publications": "publications", "coauthors": "co-authors",
              "groups": "groups", "people": "members", "leaders": "leaders"}


def _hard_filters(ids: list[str], filters: dict[str, Any], store: EntityStore, desc: list[str],
                  notes: list[str]) -> list[str]:
    """Programme and status filters on a set of projects. A filter that would empty the set is not applied
    (a funder written differently, or not in the programme list): the set search still ranks the members."""
    for name, apply in (("programme", lambda x, v: store.filter_programme(x, v)),
                        ("status", lambda x, v: store.filter_status(x, v, date.today().isoformat()))):
        value = filters.get(name)
        if not value:
            continue
        kept = apply(ids, value)
        label = ", ".join(value) if isinstance(value, list) else value
        if kept:
            ids = kept
            desc.append(f"{name} {label}")
        else:
            notes.append(f"{name}_filter_relaxed")
    return ids


def compile_map(plan: dict[str, Any], store: EntityStore, budget: Budget) -> tuple[list[ClauseResult], set[str]]:
    """The sets of the model's retrieval map (checked by the planner): each branch follows its path from its
    entity, then its filters; `combine` joins the branches that reach the same type (intersect / union) or
    keeps them apart. Each set is ranked by the retrieval over its members with the branch keywords and the
    question. Returns the clause results and the entity ids the map starts from."""
    by_ref = {e["ref"]: e["id"] for e in plan.get("entities") or [] if store.get(e.get("id", ""))}
    query = plan.get("query", "")
    lo, hi = _years(plan)
    built = []
    for b in plan.get("retrieval") or []:
        anchor = by_ref.get(b["refs"][0])
        if not anchor:
            continue
        ids, desc, notes = [anchor], [], ["map"]
        for step in b["path"]:
            ids = [i for i in store.follow(ids, MAP_STEP[step]) if i != anchor]
        desc.append(" of ".join(STEP_LABEL[s] for s in reversed(b["path"])) + " of " + store.name(anchor))
        f = b.get("filters") or {}
        yl, yh = f.get("year_from", lo), f.get("year_to", hi)
        if yl is not None or yh is not None:
            ids = store.filter_years(ids, yl, yh) or ids
            desc.append(f"years {yl or '...'}-{yh or '...'}")
        ids = _hard_filters(ids, f, store, desc, notes)
        built.append({"anchor": anchor, "target": b["target"], "ids": ids, "desc": desc, "notes": notes,
                      "keywords": list(b.get("keywords") or [])})
    if not built:
        return [], set()
    # The types the question asks for: when some branch reaches one of them, a branch that ends elsewhere
    # (e.g. "groups of the members of IS" for "which researcher of IS ...") is a wrong path and is dropped.
    asked = {t for t in (_target(c, plan) for c in plan.get("clauses") or []) if t}
    if asked and any(x["target"] in asked for x in built):
        built = [x for x in built if x["target"] in asked]
    combine = plan.get("combine", "separate")
    if combine in ("intersect", "union"):
        joined = []
        for target in dict.fromkeys(x["target"] for x in built):
            same = [x for x in built if x["target"] == target]
            sets = [set(x["ids"]) for x in same]
            members = set.intersection(*sets) if combine == "intersect" else set.union(*sets)
            if not members and len(same) > 1:
                # nothing in common (or a comparison read as an intersection): each branch's set is shown,
                # with the fact that none of their items is shared
                for x in same:
                    joined.append(dict(x, desc=x["desc"] + ["none of them shared with the other branches"],
                                       notes=x["notes"] + ["map_intersect_empty"]))
                continue
            first = [i for x in same for i in x["ids"]]
            joined.append({"anchor": None, "anchors": [x["anchor"] for x in same], "target": target,
                           "ids": [i for i in dict.fromkeys(first) if i in members],
                           "desc": [(" and " if combine == "intersect" else " or ").join("; ".join(x["desc"]) for x in same)]
                           + (["in common"] if combine == "intersect" and len(same) > 1 else []),
                           "notes": ["map", f"map_{combine}"],
                           "keywords": list(dict.fromkeys(k for x in same for k in x["keywords"]))})
        built = joined
    share = len(built)
    part = dataclasses.replace(budget, max_rows=max(8, budget.max_rows // share),
                               max_fact_tokens=max(300, budget.max_fact_tokens // share),
                               evidence_entities=max(4, budget.evidence_entities // share))
    results = []
    for x in built:
        anchors = x.get("anchors") or [x["anchor"]]
        # The branch's keywords are matched against its members (match / possible / no match). Without
        # keywords, a topic the question states ('... about X') is matched; else it is a plain relation.
        stated = " ".join(_topic_terms(query, anchors, store, after_marker=True))
        keywords = [k for k in x["keywords"] if not stated or not set(_words(k)) <= set(_words(stated))]
        terms = ", ".join(([stated] if stated else []) + keywords) or None
        results.append(_render_set(query, x["target"], x["ids"], x["desc"], True, x["notes"], store, part, anchors,
                                   match_terms=terms))
    return results, {a for x in built for a in (x.get("anchors") or [x["anchor"]])}


def compile_plan(plan: dict[str, Any], store: EntityStore, budget: Budget | None = None,
                 calls_enabled: bool = False) -> StructuredPlan:
    budget = budget or Budget()
    clauses = plan.get("clauses") or [{"text": plan.get("query", ""), "entity_refs": [], "topics": plan.get("topics", []),
                                        "operation": plan.get("operation")}]
    # The model's retrieval map adds to the relations derived from the entities' types: a derived set whose
    # target the map does not reach, or a clause about entities the map does not start from, is kept too
    # (the map can cover only part of a question, or aim at the wrong type).
    results, mapped = compile_map(plan, store, budget)
    reached = {r.target for r in results}
    for c in clauses:
        derived = compile_clause(c, plan, store, budget)
        if not results or not set(_anchors(c, plan, store)) <= mapped \
                or (derived.mode == "set" and derived.target not in reached):
            results.append(derived)
    for n, result in enumerate(results):
        for q in result.queries:
            if q.clause is not None:
                q.clause = n
    calls_query = None
    if calls_enabled and ("calls" in (plan.get("topics") or []) or plan.get("intent") == "web_fetch"):
        anchors = [a for c in clauses for a in _anchors(c, plan, store)]
        people = [a for a in anchors if type_of(a) == "person"]
        people += store.follow([a for a in anchors if type_of(a) == "group"], "person")
        profile = store.interests_profile(people + [a for a in anchors if type_of(a) == "project"])
        calls_query = "; ".join(profile) if profile else plan.get("query", "")
    return StructuredPlan(results, calls_query)
