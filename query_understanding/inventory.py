"""Closed entity inventory built from the CISUC data that feeds Chroma.

Sources (all produced by preprocessing, gitignored under ``.local/``):
- people:   ``enriched/enriched_api-users.md``  (``##`` = one researcher, same
            string as Chroma ``Entity_Name``) + ``raw/api/api-users.json`` (group)
- projects: ``enriched/enriched_projects_full.md`` (``##`` = one project)
- groups:   ``raw/api/api-users.json`` research_groups (6 groups)
- programmes: canonical list in ``config/programmes.yaml`` matched against the
            projects' ``Funded By`` field.

Alias kinds and their prior weight (heuristic, NOT a probability):
  full 1.0 | no_particles 1.0 | known 0.95 | first_last 0.95 | first_other 0.85
  initials_last 0.85 | initial_last 0.8 | surname 0.55 | acronym 1.0 | long_name 1.0
"""
from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import yaml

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


# --------------------------------------------------------------------------- parsing

_H2 = re.compile(r"^## (.+?)\s*$", re.MULTILINE)


def _blocks(md: str) -> list[tuple[str, str]]:
    heads = list(_H2.finditer(md))
    res = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(md)
        res.append((m.group(1).strip(), md[m.end():end]))
    return res


def _field(body: str, label: str) -> str | None:
    m = re.search(rf"\*\*{re.escape(label)}:\*\*\s*(.*)", body)
    return m.group(1).strip() if m else None


GROUP_PT_NAMES = {
    "ac": ["computacao adaptativa"],
    "bai": ["sistemas evolucionarios e complexos", "ecos"],
    "cms": ["sistemas cognitivos e de media", "sistemas cognitivos e media"],
    "is": ["sistemas de informacao"],
    "ncs": ["laboratorio de comunicacoes e telematica", "comunicacoes e telematica", "lct"],
    "sse": ["engenharia de software e sistemas", "engenharia de sistemas e software"],
}


def load_programmes(config_dir: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load((config_dir / "programmes.yaml").read_text(encoding="utf-8"))
    return data["programmes"]


def match_programmes(text: str, programmes: list[dict[str, Any]]) -> list[str]:
    norm = f" {normalize(text)} "
    found = []
    for p in programmes:
        for pat in p["patterns"]:
            if re.search(pat, norm):
                found.append(p["id"])
                break
    return found


def build_inventory(data_root: Path, config_dir: Path) -> dict[str, Any]:
    users_md = (data_root / "enriched" / "enriched_api-users.md").read_text(encoding="utf-8")
    projects_md = (data_root / "enriched" / "enriched_projects_full.md").read_text(encoding="utf-8")
    users_api = json.loads((data_root / "raw" / "api" / "api-users.json").read_text(encoding="utf-8"))["data"]
    programmes = load_programmes(config_dir)
    group_of = {normalize(u["name"]): u["research_groups"][0]["acronym"].lower() for u in users_api if u["research_groups"]}

    people = []
    for name, body in _blocks(users_md):
        pid = _field(body, "Id")
        known = [a.strip() for a in (_field(body, "Aliases / Known As") or "").split(",") if a.strip()]
        people.append({
            "id": f"person:{pid}",
            "type": "person",
            "name": name,
            "entity_name": name,
            "group": group_of.get(normalize(name)),
            "aliases": generate_person_aliases(name, known),
        })

    groups: dict[str, dict[str, Any]] = {}
    for u in users_api:
        for g in u["research_groups"]:
            acr = g["acronym"].lower()
            if acr not in groups:
                aliases = [(normalize(g["name"]), "group_name"), (acr, "acronym")]
                aliases += [(a, "group_name") for a in GROUP_PT_NAMES.get(acr, [])]
                groups[acr] = {"id": f"group:{acr}", "type": "group", "name": g["name"],
                               "acronym": g["acronym"].upper(), "entity_name": f"Group: {g['acronym'].upper()}",
                               "aliases": aliases}

    projects = []
    for title, body in _blocks(projects_md):
        period = _field(body, "Period") or ""
        years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})-\d{2}-\d{2}", period)]
        funded = _field(body, "Funded By") or ""
        projects.append({
            "id": f"project:{_field(body, 'Project ID')}",
            "type": "project",
            "name": title,
            "entity_name": title,
            "start_year": years[0] if years else None,
            "end_year": years[1] if len(years) > 1 else None,
            "funded_by": funded,
            "programmes": match_programmes(funded, programmes),
            "aliases": generate_project_aliases(title),
        })

    return {
        "people": people,
        "groups": sorted(groups.values(), key=lambda g: g["id"]),
        "projects": projects,
        "programmes": [{"id": p["id"], "type": "programme", "name": p["name"]} for p in programmes],
    }
