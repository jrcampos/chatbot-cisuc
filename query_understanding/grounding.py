"""Deterministic grounding of the single-call extraction (no model call).

The model returns entity SPANS with a type and a role. Here each span is
  1. checked against the message: a span that does not occur in the message (rapidfuzz
     partial_ratio on normalised text below ``span_min_similarity``) is DROPPED, so the model
     cannot inject entities that the user never wrote;
  2. linked to canonical ids with the same gazetteer linker and margin/ambiguity rules as the
     rules path (exact alias n-grams, then fuzzy for typos, margin over the runner-up);
  3. merged with gazetteer mentions the model missed (the gazetteer is high-precision).
Descriptors (criteria-defined sets) are kept unresolved BY DESIGN; their value is grounded later
by the aggregator when it names a group or a programme.

Every output record has the shape of ``EntityLinker.resolve`` plus provenance fields, so the
plan builder treats both paths the same way.
"""
from __future__ import annotations

from typing import Any

from rapidfuzz import fuzz, process

from .linker import EntityLinker
from .text import normalize

_STOP_TEXT = "o a os as de do da dos das e em no na the of and in on for to who is quem"
_STOP = frozenset(_STOP_TEXT.split())


def _overlap(a: set[str], b: set[str]) -> bool:
    return bool((a & b) - _STOP)


def _long_title(span_n: str, linker: EntityLinker) -> list[dict[str, Any]]:
    """Exact or near-exact (rapidfuzz ratio >= 92) match of a long span against aliases of more than
    8 tokens (full project titles), which the n-gram linker cannot see."""
    if len(span_n.split()) <= 8:
        return []
    longs = getattr(linker, "_long_aliases", None)
    if longs is None:
        longs = [a for a in linker.alias_index if len(a.split()) > 8]
        linker._long_aliases = longs
    hit = process.extractOne(span_n, longs, scorer=fuzz.ratio, score_cutoff=92)
    if not hit:
        return []
    ids = {eid for eid, _ in linker.alias_index[hit[0]]}
    if len(ids) != 1:
        return []
    e = linker.entities[next(iter(ids))]
    return [{"mention": span_n[:120], "resolved": e["id"], "ambiguous": False, "low_info": False,
             "candidates": [{"id": e["id"], "type": e["type"], "name": e["name"], "score": round(hit[1] / 100, 3),
                             "kind": "full", "group": e.get("group")}],
             "score": round(hit[1] / 100, 3), "margin": 1.0}]


def ground_entities(extraction: dict[str, Any], query: str, linker: EntityLinker,
                    cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return (mentions, descriptors, notes).

    mentions: linker-style records (resolved / ambiguous / weak) with extra keys
      ``llm_index`` (index in extraction.entities, or None for gazetteer-only), ``role``,
      ``llm_type``; descriptors: criteria-defined sets with their ``llm_index``.
    """
    ex = cfg["extraction"]
    qn = normalize(query)
    min_sim = float(ex["span_min_similarity"])
    notes: list[str] = []
    linked = linker.resolve(query)
    used: set[int] = set()
    mentions: list[dict[str, Any]] = []
    descriptors: list[dict[str, Any]] = []
    for i, ent in enumerate(extraction.get("entities", [])):
        span_n = normalize(ent["span"])
        if not span_n or fuzz.partial_ratio(span_n, qn) < min_sim:
            notes.append(f"span_not_in_message:{i}")
            continue
        if ent["type"] == "descriptor":
            c = ent.get("criteria", {})
            descriptors.append({"llm_index": i, "span": ent["span"][:120], "role": ent["role"],
                                "population": c.get("population"), "attribute": c.get("attribute"),
                                "value": (c.get("value") or "")[:80]})
            continue
        toks = set(span_n.split())
        hits = [k for k, m in enumerate(linked) if k not in used and _overlap(toks, set(m["mention"].split()))]
        if not hits:
            alone = linker.resolve(ent["span"])          # typo / spelling variant of the span itself
            if not alone and len(ent["span"].split()) == 1 and len(ent["span"]) <= 6:
                # an acronym typed in lower case ("cms"): the model tagging it as an entity is the
                # evidence the linker's casing guard normally asks for
                alone = linker.resolve(ent["span"].upper())
            if not alone:
                alone = _long_title(span_n, linker)     # titles longer than the linker's 8-token n-grams
            if alone:
                rec = dict(alone[0], llm_index=i, role=ent["role"], llm_type=ent["type"], source="span")
                mentions.append(rec)
            else:
                mentions.append({"mention": span_n[:120], "resolved": None, "candidates": [], "ambiguous": False,
                                 "low_info": False, "llm_index": i, "role": ent["role"], "llm_type": ent["type"],
                                 "source": "unresolved"})
            continue
        for k in hits:
            used.add(k)
            mentions.append(dict(linked[k], llm_index=i, role=ent["role"], llm_type=ent["type"], source="span+gazetteer"))
    programme_words = {normalize(w) for p in cfg.get("_lists", {}).get("programme", [])
                       for w in [p["id"], p["name"]] + [x.strip() for x in p.get("patterns", [])] if w}
    for k, m in enumerate(linked):
        if k not in used and m["mention"] in programme_words and all(
                c["type"] == "project" for c in m["candidates"]):
            used.add(k)                 # "H2020" names a programme here, not the project titled "H2020 - ..."
            notes.append("programme_not_project")
    desc_text = " ".join(normalize(d["span"]) + " " + normalize(d["value"]) for d in descriptors)
    for k, m in enumerate(linked):
        if k not in used and m["mention"] and f" {m['mention']} " in f" {desc_text} ":
            used.add(k)                 # "redes 5G" in a research-area descriptor is not the project "5G"
            notes.append("mention_inside_descriptor")
    for k, m in enumerate(linked):
        if k not in used:
            mentions.append(dict(m, llm_index=None, role="subject", llm_type=None, source="gazetteer"))
            notes.append("gazetteer_only_mention")
    # one record per canonical resolution: the model may split or repeat a name
    seen: set[tuple[str, ...]] = set()
    unique = []
    for m in mentions:
        key = tuple(sorted(c["id"] for c in m["candidates"])) or ("~" + m["mention"],)
        if key in seen:
            continue
        seen.add(key)
        unique.append(m)
    return unique, descriptors, notes
