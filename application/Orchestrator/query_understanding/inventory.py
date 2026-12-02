"""The linker's inventory: every person, project and group of the entity index with its name aliases.

Alias kinds and their prior weight (heuristic, NOT a probability):
  full 1.0 | no_particles 1.0 | known 0.95 | first_last 0.95 | first_other 0.85
  initials_last 0.85 | initial_last 0.8 | surname 0.55 | acronym 1.0 | long_name 1.0
"""
from __future__ import annotations

import re
from itertools import combinations
from typing import Any

from .constraints import match_programmes
from .text import NAME_PARTICLES, normalize

ALIAS_WEIGHTS: dict[str, float] = {
    "full": 1.0,
    "no_particles": 1.0,
    "known": 0.95,
    "first_last": 0.95,
    "first_other": 0.85,
    "initials_last": 0.85,
    "initial_last": 0.8,
    "surname": 0.55,
    "acronym": 1.0,
    "long_name": 1.0,
    "group_name": 1.0,
}

# Words that are also people's surnames/first names in the data but are common
# words in queries; surname-only aliases equal to these are not generated.
_SURNAME_STOP = frozenset({"costa", "silva", "santos", "pereira", "martins", "cruz", "rocha", "neves",
                           "lopes", "gomes", "gil", "rodrigues", "ribeiro"})


def _content_tokens(name: str) -> list[str]:
    return [t for t in normalize(name).replace("-", " ").split() if t not in NAME_PARTICLES]


def generate_person_aliases(name: str, known: list[str] | None = None) -> list[tuple[str, str]]:
    """Return (normalised alias, kind) pairs for a person name.

    Covers accents (via ``normalize``), particles, first+last, first+any other
    name, initials + last name (``J. C. Cunha`` -> ``j c cunha``), surname alone.
    """
    out: dict[str, str] = {}

    def add(alias: str, kind: str) -> None:
        alias = " ".join(alias.split())
        if not alias:
            return
        # keep the strongest kind for an alias
        if alias not in out or ALIAS_WEIGHTS[kind] > ALIAS_WEIGHTS[out[alias]]:
            out[alias] = kind

    full = normalize(name)
    add(full, "full")
    toks = _content_tokens(name)
    if not toks:
        return list(out.items())
    add(" ".join(toks), "no_particles")
    if len(toks) >= 2:
        first, last = toks[0], toks[-1]
        add(f"{first} {last}", "first_last")
        for other in toks[1:-1]:
            add(f"{first} {other}", "first_other")
        # consecutive middle+last (compound surnames, e.g. "henriques abreu")
        for i, j in combinations(range(1, len(toks)), 2):
            add(f"{first} {toks[i]} {toks[j]}", "first_other")
        add(f"{first[0]} {last}", "initial_last")
        if len(toks) > 2:
            add(" ".join(t[0] for t in toks[:-1]) + f" {last}", "initials_last")
        if len(last) >= 4 and last not in _SURNAME_STOP:
            add(last, "surname")
    for k in known or []:
        k_norm = normalize(k)
        if k_norm and k_norm != full:
            add(k_norm, "known")
    return list(out.items())


_PROJECT_SPLIT = re.compile(r"\s*:\s+|\s*[-–]\s+|\s+[-–]\s*|\s{2,}")
_ACRONYM_LIKE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9+\-.&@']{1,19}$")
# Programme or call words that often precede a project's own short name ("ICT FP7 GINSENG", "COST Action TD1105").
_PROGRAMME_WORDS = {"fp6", "fp7", "ict", "ist", "h2020", "eu", "cost", "action", "fct", "eureka", "erasmus", "interreg",
                    "horizon", "europe", "project", "projeto", "qren", "p2020", "compete", "prr", "ani", "msca"}
_TRAILING_ACRONYM = re.compile(r"\(([A-Za-z0-9][A-Za-z0-9 +\-.&@']{1,24})\)\s*$")


def _short_names(head: str) -> list[str]:
    """Short names in the part before a title's separator: the part itself when it looks like a name (up to
    three words, one capitalised or with a digit), without bracketed notes ("HeartWays (FP7)"), and without
    leading programme words ("ICT FP7 GINSENG" -> "GINSENG")."""
    head = re.sub(r"\([^)]*\)", " ", head).strip()
    words = head.split()
    if not words or len(words) > 4:
        return []
    out = []
    if len(words) <= 3 and all(_ACRONYM_LIKE.match(w) for w in words) and any(
            any(c.isupper() or c.isdigit() for c in w) for w in words):
        out.append(head)
    rest = list(words)
    while rest and rest[0].lower() in _PROGRAMME_WORDS:
        rest.pop(0)
    if rest and rest != words and len(rest) <= 2 and all(_ACRONYM_LIKE.match(w) for w in rest):
        out.append(" ".join(rest))
    return out


def generate_project_aliases(title: str) -> list[tuple[str, str]]:
    out: dict[str, str] = {normalize(title): "full"}
    parts = [p.strip() for p in _PROJECT_SPLIT.split(title, maxsplit=1) if p.strip()]
    heads = [parts[0]] if len(parts) == 2 else ([title] if len(title.split()) <= 4 else [])
    for short in (x for h in heads for x in _short_names(h)):
        n = normalize(short)
        if n != normalize(title) and n not in _PROGRAMME_WORDS and any(c.isalpha() for c in n):
            out.setdefault(n, "acronym")
    if len(parts) == 2 and len(normalize(parts[1]).split()) >= 2:
        out.setdefault(normalize(parts[1]), "long_name")
    m = _TRAILING_ACRONYM.search(title)
    if m and any(c.isupper() for c in m.group(1)) and normalize(m.group(1)) not in _PROGRAMME_WORDS:
        out.setdefault(normalize(m.group(1)), "acronym")
    return [(a, k) for a, k in out.items() if a]


def inventory_from_index(index: dict[str, Any], cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """People, projects and groups of the entity index as linker records (id, type, name, aliases...)."""
    extra = cfg["entity_types"]["group"].get("extra_aliases") or {}
    people = [{"id": p["id"], "type": "person", "name": p["name"], "group": (p.get("groups") or [None])[0],
               "aliases": generate_person_aliases(p["name"])}
              for p in index.get("people", {}).values()]
    projects = [{"id": p["id"], "type": "project", "name": p["title"],
                 "programmes": match_programmes(p.get("funder") or "", cfg["programmes"]),
                 "aliases": generate_project_aliases(p["title"])}
                for p in index.get("projects", {}).values()]
    groups = []
    for g in index.get("groups", {}).values():
        key = g["acronym"].lower()
        aliases = [(normalize(g["name"]), "group_name"), (key, "acronym")]
        aliases += [(normalize(a), "group_name") for a in extra.get(key, [])]
        groups.append({"id": g["id"], "type": "group", "name": g["name"], "acronym": g["acronym"].upper(),
                       "aliases": list(dict.fromkeys(aliases))})
    return {"people": people, "projects": projects, "groups": groups}
