"""
Structured entity index built from the raw CISUC API data.

People, projects, groups, publications and news are read from the API JSON (not from the
generated markdown), with their ids and typed fields, and the relations between them are
materialised:

    person  -MEMBER_OF->  group          (research_groups of the user)
    person  -LEADS->      group          ("<ACR> - Group Leader" in the user category)
    person  -WORKS_ON->   project        (project members)
    group   -HAS_PROJECT-> project       (a project belongs to the groups of its members)
    person  -AUTHORED->   publication    (CISUC users whose publication list holds it)
    person  -COAUTHOR-    person         (two CISUC users on the same publication)

The output is one JSON file read by the Orchestrator to resolve names to ids, filter sets
(by group, year, funder, area) and follow relations exactly; text retrieval then only has to
bring evidence for entities that are already known. No model is called here.

Usage:
    python -m structured.entity_index --out <WORKSPACE>/enriched/entity_index.json
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

INDEX_VERSION = 1
GROUP_ACRONYMS = ("ac", "bai", "cms", "is", "ncs", "sse")

_LEADER = re.compile(r"\b([A-Za-z][A-Za-z-]*)\s*-\s*Group Leader", re.IGNORECASE)
_BIB_FIELD = r"{field}\s*=\s*(?:\{{(?P<b>(?:[^{{}}]|\{{[^{{}}]*\}})*)\}}|(?P<n>\d+))"
_TAG = re.compile(r"<[^>]+>")


def _clean(text: Any) -> str:
    return " ".join(html.unescape(_TAG.sub(" ", str(text or ""))).split())


def _bib(bibtex: str, field: str) -> str:
    m = re.search(_BIB_FIELD.format(field=field), bibtex or "", re.IGNORECASE)
    if not m:
        return ""
    return _clean((m.group("b") or m.group("n") or "").replace("{", "").replace("}", ""))


def _year(text: str) -> int | None:
    m = re.search(r"\b(19|20)\d{2}\b", text or "")
    return int(m.group(0)) if m else None


def _iso_date(text: str) -> str | None:
    """'17th Jul 26' or '2001-02-01' -> 'YYYY-MM-DD'; None when unparsable."""
    raw = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", (text or "").strip())
    for fmt in ("%Y-%m-%d", "%d %b %y", "%d %B %y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _split_keywords(text: str) -> list[str]:
    parts = re.split(r"[;,]", _clean(text))
    return [p.strip() for p in parts if p.strip() and p.strip().upper() != "N/A"]


def _interests(items: list[Any] | None) -> list[str]:
    out = []
    for it in items or []:
        s = _clean(it).lstrip("-•* ").strip()
        if s:
            out.append(s)
    return out


def _data(path: Path, key: str = "data") -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get(key, []) if isinstance(payload, dict) else payload


def build_index(users: list[dict[str, Any]], user_projects: list[dict[str, Any]],
                user_publications: list[dict[str, Any]], news: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure function: API records in, index out (deterministic ordering)."""
    people: dict[str, dict[str, Any]] = {}
    groups: dict[str, dict[str, Any]] = {}
    for u in users:
        pid = f"person:{u['id']}"
        accs = []
        for g in u.get("research_groups") or []:
            acr = (g.get("acronym") or "").lower()
            if not acr:
                continue
            accs.append(acr)
            grp = groups.setdefault(acr, {"id": f"group:{acr}", "acronym": acr.upper(), "name": _clean(g.get("name")),
                                          "members": [], "leaders": [], "projects": []})
            grp["members"].append(pid)
        leads = sorted({m.lower() for m in _LEADER.findall(u.get("category") or "")} & set(GROUP_ACRONYMS))
        people[pid] = {
            "id": pid,
            "name": _clean(u.get("name")),
            "email": _clean(u.get("email")) or None,
            "orcid": _clean(u.get("orcid")) or None,
            "category": _clean((u.get("category") or "").split("<br>")[0]) or None,
            "groups": sorted(set(accs)),
            "leads": leads,
            "laboratories": sorted({_clean(lab.get("name")) for lab in u.get("laboratories") or [] if lab.get("name")}),
            "interests": _interests(u.get("research_interests")),
            "projects": [],
            "publications": [],
            "coauthors": [],
        }
    for pid, p in people.items():
        for acr in p["leads"]:
            if acr in groups:
                groups[acr]["leaders"].append(pid)

    projects: dict[str, dict[str, Any]] = {}
    for u in user_projects:
        pid = f"person:{u.get('id')}"
        for block in u.get("projects") or []:
            for pr in block.get("data") or []:
                if not pr.get("id"):
                    continue
                prid = f"project:{pr['id']}"
                rec = projects.setdefault(prid, {
                    "id": prid,
                    "title": _clean(pr.get("title")),
                    "keywords": _split_keywords(pr.get("keywords") or ""),
                    "funder": _clean(pr.get("founded_by")) or None,
                    "start": _iso_date(pr.get("start_date") or ""),
                    "end": _iso_date(pr.get("end_date") or ""),
                    "members": sorted({f"person:{m['id']}" for m in pr.get("members") or [] if m.get("id")}),
                    "groups": [],
                })
                if pid in people and pid not in rec["members"]:
                    rec["members"] = sorted(set(rec["members"]) | {pid})
    for prid, pr in projects.items():
        for m in pr["members"]:
            if m in people:
                people[m]["projects"].append(prid)
        pr["groups"] = sorted({acr for m in pr["members"] if m in people for acr in people[m]["groups"]})
        for acr in pr["groups"]:
            groups[acr]["projects"].append(prid)

    publications: dict[str, dict[str, Any]] = {}
    for u in user_publications:
        pid = f"person:{u.get('id')}"
        if pid not in people:
            continue
        for block in u.get("publications") or []:
            for it in block.get("data") or []:
                if not it.get("id"):
                    continue
                pubid = f"publication:{it['id']}"
                bib = it.get("bibtexData") or ""
                rec = publications.setdefault(pubid, {
                    "id": pubid,
                    "title": _bib(bib, "title") or _clean(it.get("headline")),
                    "year": _year(_bib(bib, "year")) or _year(it.get("headline") or ""),
                    "venue": _bib(bib, "journal") or _bib(bib, "booktitle") or None,
                    "authors": _bib(bib, "author") or None,
                    "cisuc_authors": [],
                })
                if pid not in rec["cisuc_authors"]:
                    rec["cisuc_authors"].append(pid)
    coauthor: dict[str, set[str]] = {}
    for pubid, pub in publications.items():
        pub["cisuc_authors"].sort()
        for a in pub["cisuc_authors"]:
            people[a]["publications"].append(pubid)
        for a, b in combinations(pub["cisuc_authors"], 2):
            coauthor.setdefault(a, set()).add(b)
            coauthor.setdefault(b, set()).add(a)
    for pid, p in people.items():
        p["projects"] = sorted(set(p["projects"]))
        p["publications"] = sorted(set(p["publications"]))
        p["coauthors"] = sorted(coauthor.get(pid, set()))
    for g in groups.values():
        g["members"] = sorted(set(g["members"]))
        g["leaders"] = sorted(set(g["leaders"]))
        g["projects"] = sorted(set(g["projects"]))

    news_out = []
    for i, n in enumerate(news):
        title = _clean(n.get("title"))
        if not title:
            continue
        news_out.append({"id": f"news:{hashlib.sha256((title + str(n.get('url'))).encode()).hexdigest()[:12]}",
                         "title": title, "date": _iso_date(n.get("date") or ""), "url": n.get("url") or None})

    return {
        "version": INDEX_VERSION,
        "counts": {"people": len(people), "projects": len(projects), "groups": len(groups),
                   "publications": len(publications), "news": len(news_out)},
        "people": dict(sorted(people.items())),
        "projects": dict(sorted(projects.items())),
        "groups": {g["id"]: g for _, g in sorted(groups.items())},
        "publications": dict(sorted(publications.items())),
        "news": news_out,
    }


def merge_areas(index: dict[str, Any], records: list[dict[str, Any]]) -> int:
    """Attach research-area labels ({id, main_areas, other_areas, topics}) to people and projects.
    Labels for ids absent from the index are ignored. Returns how many entities were labelled."""
    n = 0
    for r in records:
        for coll in ("people", "projects"):
            ent = index[coll].get(r.get("id", ""))
            if ent is not None:
                ent["areas"] = sorted(set(r.get("main_areas") or []) | set(r.get("other_areas") or []))
                ent["main_areas"] = sorted(set(r.get("main_areas") or []))
                ent["topics"] = [str(t) for t in r.get("topics") or []][:20]
                n += 1
    index["counts"]["with_areas"] = n
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--raw", required=True, type=Path, help="raw data directory (contains api/ and news/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--areas", type=Path, help="optional JSONL of research-area labels per person/project id")
    a = ap.parse_args()
    index = build_index(
        _data(a.raw / "api" / "api-users.json"),
        _data(a.raw / "api" / "api-projects.json"),
        _data(a.raw / "api" / "api-publications.json"),
        _data(a.raw / "news" / "news.json", key="news"),
    )
    if a.areas:
        with a.areas.open(encoding="utf-8") as fh:
            merge_areas(index, [json.loads(line) for line in fh if line.strip()])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(index["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
