"""In-memory structured index of CISUC entities and the operations over it.

Built from the entity index file (preprocessing/structured/entity_index.py). Every operation is
exact and deterministic; text retrieval only supplies evidence for entities found here.

    resolve_areas(text)          taxonomy areas named in a message (aliases, whole words)
    members(area, population)    people/projects labelled with an area or any of its sub-areas
    follow(ids, relation)        one hop over a typed relation (see RELATIONS)
    filter_years(ids, lo, hi)    projects active / publications published in a year range
    rank(ids, text)              the same ids, most relevant to a text first (funder, dates, topics...)
    filter_programme / filter_status   projects funded by a programme / ongoing or finished on a date
    rows(ids, budget)            one compact line per entity, cut to a token budget
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from .text import normalize

CONFIG_DIR = Path(__file__).resolve().parent / "config"

# (source type, target type) -> field of the source entity holding the target ids
RELATIONS: dict[tuple[str, str], str] = {
    ("person", "project"): "projects",
    ("person", "publication"): "publications",
    ("person", "person"): "coauthors",
    ("person", "group"): "groups",
    ("project", "person"): "members",
    ("project", "group"): "groups",
    ("group", "person"): "members",
    ("group", "project"): "projects",
    ("group", "leader"): "leaders",
}
COLLECTION = {"person": "people", "project": "projects", "group": "groups", "publication": "publications"}


def _norm(text: Any) -> str:
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w]+", " ", s.lower()).split())


def type_of(entity_id: str) -> str:
    return entity_id.split(":", 1)[0]


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for mixed PT/EN text (about 3.5 characters per token)."""
    return int(len(text) / 3.5) + 1


class EntityStore:
    def __init__(self, index: dict[str, Any], taxonomy: dict[str, Any],
                 programmes: list[dict[str, Any]] | None = None) -> None:
        self.index = index
        # funding programmes (id + regexes on normalised, space-padded text), matched against a project's funder
        self._programmes = [(p["id"], [re.compile(x) for x in p.get("patterns", [])]) for p in programmes or []]
        self._programmes_of: dict[str, set[str]] = {}
        self.areas: dict[str, dict[str, Any]] = taxonomy.get("areas", {})
        self._children: dict[str, set[str]] = {}
        for key, spec in self.areas.items():
            if spec.get("parent"):
                self._children.setdefault(spec["parent"], set()).add(key)
        self._alias: list[tuple[str, str]] = sorted(
            ((_norm(a), key) for key, spec in self.areas.items() for a in [spec["name"], *spec.get("aliases", [])]),
            key=lambda pair: -len(pair[0]))
        self.version = index.get("version")
        self._idf_cache: dict[str, dict[str, float]] = {}

    @classmethod
    def load(cls, index_path: Path, taxonomy_path: Path | None = None) -> EntityStore:
        with index_path.open(encoding="utf-8") as fh:
            index = json.load(fh)
        with (taxonomy_path or CONFIG_DIR / "taxonomy.yaml").open(encoding="utf-8") as fh:
            taxonomy = yaml.safe_load(fh)
        return cls(index, taxonomy)

    # ------------------------------------------------------------------ lookup
    def get(self, entity_id: str) -> dict[str, Any] | None:
        coll = COLLECTION.get(type_of(entity_id))
        return self.index.get(coll, {}).get(entity_id) if coll else None

    def name(self, entity_id: str) -> str:
        e = self.get(entity_id) or {}
        return e.get("name") or e.get("title") or (e.get("acronym") and f"{e['acronym']} ({e.get('name', '')})") or entity_id

    # ------------------------------------------------------------------ areas
    def resolve_areas(self, text: str) -> list[str]:
        """Areas whose name or alias occurs in the text as whole words (longest match first)."""
        t = f" {_norm(text)} "
        found: list[str] = []
        for alias, key in self._alias:
            if alias and f" {alias} " in t and key not in found:
                found.append(key)
                t = t.replace(f" {alias} ", " ")
        return found

    def expand(self, area: str) -> set[str]:
        out, todo = {area}, [area]
        while todo:
            for child in self._children.get(todo.pop(), ()):
                if child not in out:
                    out.add(child)
                    todo.append(child)
        return out

    def members(self, area: str, population: str) -> list[str]:
        wanted = self.expand(area)
        coll = self.index.get(COLLECTION[population], {})
        return sorted(i for i, e in coll.items() if wanted & set(e.get("areas") or []))

    def unlabelled(self, population: str) -> int:
        """How many entities of the population carry no research-area label."""
        return sum(1 for e in self.index.get(COLLECTION[population], {}).values() if not e.get("areas"))

    # ------------------------------------------------------------------ relations
    def follow(self, ids: list[str], target: str) -> list[str]:
        out: set[str] = set()
        for i in ids:
            field = RELATIONS.get((type_of(i), target))
            e = self.get(i)
            if field and e:
                vals = e.get(field) or []
                out.update(v if ":" in str(v) else f"group:{v}" for v in vals)
        return sorted(out)

    def match_terms(self, terms: list[str], population: str) -> list[str]:
        """Entities whose interests, extracted topics, keywords or title contain the terms (a 5-letter
        prefix match per term, so PT/EN inflections still match), best matches first; an entity must
        match at least half of the terms."""
        stems = sorted({_norm(t)[:5] for t in terms if t})
        if not stems:
            return []
        need = max(1, (len(stems) + 1) // 2)
        scored = []
        for i, e in self.index.get(COLLECTION[population], {}).items():
            words = set(_norm(" ".join([*(e.get("interests") or []), *(e.get("topics") or []),
                                        *(e.get("keywords") or []), e.get("title") or ""])).split())
            hits = sum(1 for st in stems if any(w.startswith(st) for w in words))
            if hits >= need:
                scored.append((-hits, i))
        return [i for _, i in sorted(scored)]

    def _descriptive_words(self, entity_id: str) -> set[str]:
        e = self.get(entity_id) or {}
        parts = [e.get("name"), e.get("title"), e.get("acronym"), e.get("funder"), e.get("start"), e.get("end"),
                 e.get("venue"), str(e.get("year") or ""),
                 *(e.get("keywords") or []), *(e.get("topics") or []), *(e.get("interests") or [])]
        return set(_norm(" ".join(str(p) for p in parts if p)).split())

    def _idf(self, population: str) -> dict[str, float]:
        cache = self._idf_cache
        if population not in cache:
            ids = list(self.index.get(COLLECTION.get(population, ""), {}))
            df: Counter[str] = Counter()
            for i in ids:
                df.update(self._descriptive_words(i))
            n = max(1, len(ids))
            cache[population] = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}
        return cache[population]

    def rank(self, ids: list[str], text: str, ignore: set[str] | None = None) -> list[str]:
        """The same ids, most relevant to the text first: the sum of the inverse document frequency of the
        text's words found in each entity's title/name, funder, dates, keywords, topics and interests.
        Words in `ignore` (the names of the entities the text is anchored on) do not count. Stable: equal
        scores keep the given order, so a text with no matching word leaves the order unchanged."""
        if len(ids) < 2:
            return list(ids)
        words = {w for w in _norm(text).split() if (len(w) > 2 or w.isdigit()) and w not in (ignore or set())}
        if not words:
            return list(ids)
        scored = []
        for pos, i in enumerate(ids):
            idf = self._idf(type_of(i))
            score = sum(idf.get(w, 0.0) for w in words & self._descriptive_words(i))
            scored.append((-score, pos, i))
        return [i for _, _, i in sorted(scored)]

    def all_of(self, population: str) -> list[str]:
        return sorted(self.index.get(COLLECTION[population], {}))

    def filter_years(self, ids: list[str], lo: int | None, hi: int | None) -> list[str]:
        if lo is None and hi is None:
            return ids
        lo = lo if lo is not None else -10**6
        hi = hi if hi is not None else 10**6
        out = []
        for i in ids:
            e = self.get(i) or {}
            if type_of(i) == "publication":
                y = e.get("year")
                if y is not None and lo <= y <= hi:
                    out.append(i)
            elif type_of(i) == "project":
                start = int(e["start"][:4]) if e.get("start") else None
                end = int(e["end"][:4]) if e.get("end") else None
                if start is not None and start <= hi and (end is None or end >= lo):
                    out.append(i)
            else:
                out.append(i)
        return out

    def programmes_of(self, entity_id: str) -> set[str]:
        """Funding programmes a project's funder matches (empty for other entities or an unknown funder)."""
        if entity_id not in self._programmes_of:
            funder = (self.get(entity_id) or {}).get("funder") if type_of(entity_id) == "project" else None
            padded = f" {normalize(funder)} " if funder else ""
            self._programmes_of[entity_id] = {pid for pid, pats in self._programmes
                                              if padded and any(p.search(padded) for p in pats)}
        return self._programmes_of[entity_id]

    def filter_programme(self, ids: list[str], programmes: list[str]) -> list[str]:
        """Projects funded by any of the programmes; other entity types are kept."""
        wanted = set(programmes)
        return [i for i in ids if type_of(i) != "project" or self.programmes_of(i) & wanted]

    def filter_status(self, ids: list[str], status: str, today: str) -> list[str]:
        """Projects ongoing (started, not ended) or finished (ended) on `today` (YYYY-MM-DD); others are kept."""
        out = []
        for i in ids:
            e = self.get(i) or {}
            if type_of(i) != "project":
                out.append(i)
                continue
            start, end = (e.get("start") or "")[:10], (e.get("end") or "")[:10]
            ongoing = (not start or start <= today) and (not end or end >= today)
            if (status == "ongoing" and ongoing) or (status == "finished" and end and end < today):
                out.append(i)
        return out

    # ------------------------------------------------------------------ rendering
    def row(self, entity_id: str) -> str:
        e = self.get(entity_id) or {}
        t = type_of(entity_id)
        if t == "person":
            groups = ", ".join(g.upper() for g in e.get("groups") or []) or "-"
            focus = "; ".join((e.get("interests") or e.get("topics") or [])[:3])
            return f"{e.get('name')} [{groups}]" + (f": {focus}" if focus else "")
        if t == "project":
            years = f"{(e.get('start') or '?')[:4]}-{(e.get('end') or '?')[:4]}"
            groups = ", ".join(g.upper() for g in e.get("groups") or []) or "-"
            funder = f", {e['funder'][:60]}" if e.get("funder") else ""
            return f"{e.get('title')} ({years}{funder}) [{groups}]"
        if t == "publication":
            return f"{e.get('title')} ({e.get('year') or '?'}{', ' + e['venue'][:60] if e.get('venue') else ''})"
        if t == "group":
            return f"{e.get('acronym')} - {e.get('name')} ({len(e.get('members') or [])} members, " \
                   f"{len(e.get('projects') or [])} projects)"
        return self.name(entity_id)

    def rows(self, ids: list[str], max_rows: int, max_tokens: int) -> tuple[list[str], int]:
        """Lines for the first ids that fit both limits; returns (lines, how many were left out)."""
        lines: list[str] = []
        used = 0
        for i in ids:
            line = self.row(i)
            cost = estimate_tokens(line) + 1
            if len(lines) >= max_rows or used + cost > max_tokens:
                break
            lines.append(line)
            used += cost
        return lines, len(ids) - len(lines)

    def group_breakdown(self, ids: list[str]) -> dict[str, int]:
        c: Counter[str] = Counter()
        for i in ids:
            for g in (self.get(i) or {}).get("groups") or []:
                c[g.upper()] += 1
        return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))

    def interests_profile(self, ids: list[str], limit: int = 8) -> list[str]:
        """Most frequent declared interests / extracted topics over a set of people or projects."""
        c: Counter[str] = Counter()
        for i in ids:
            e = self.get(i) or {}
            for item in (e.get("interests") or []) + (e.get("topics") or []) + (e.get("keywords") or []):
                c[item.strip()] += 1
        return [k for k, _ in c.most_common(limit)]
