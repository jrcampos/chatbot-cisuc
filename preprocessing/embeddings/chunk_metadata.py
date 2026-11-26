"""
Chunk metadata from the structured entity index.

The header splitter gives each chunk Document_Title / Entity_Name / Section / Item_Name, which
are names, not identities. This module adds typed, filterable fields taken from the entity
index (``structured/entity_index.py``):

    entity_type, entity_id       person / project / group / news / page
    group_<acr>: true            one boolean per research group the entity belongs to
    year_min, year_max (int)     publication years in a publication chunk; project start/end years
    project_id                   project item inside a researcher profile (Item_Name)
    funder                       project funder
    title, date, url             news article fields

It also splits the news archive into one document per article before chunking, so a chunk
never mixes articles and every news chunk carries its article's title, date and URL.
Chroma metadata values must be scalars: lists are expressed as one boolean key per value.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

_PUB_YEAR = re.compile(r"\*\*\[(\d{4})\]\*\*")
_FRONTMATTER = re.compile(r"^---\s*\n(?P<head>(?:[a-z_]+:.*\n)+)---\s*\n", re.MULTILINE)
_GROUP_TITLE = re.compile(r"^Group:\s*([A-Za-z]+)\s*$")


def norm(text: Any) -> str:
    """Accent-, case- and whitespace-insensitive key for matching names and titles."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().split())


class EntityLookup:
    """Name/title -> id maps over the entity index."""

    def __init__(self, index: dict[str, Any]) -> None:
        self.index = index
        self.person_by_name = {norm(p["name"]): p for p in index["people"].values()}
        self.project_by_title: dict[str, dict[str, Any]] = {}
        for pr in index["projects"].values():
            self.project_by_title.setdefault(norm(pr["title"]), pr)
        self.groups = index["groups"]
        self.news_by_title = {norm(n["title"]): n for n in index["news"]}

    @classmethod
    def from_file(cls, path: Path) -> EntityLookup:
        with path.open(encoding="utf-8") as fh:
            return cls(json.load(fh))


def _year(date: str | None) -> int | None:
    return int(date[:4]) if date and date[:4].isdigit() else None


def _group_flags(acronyms: list[str]) -> dict[str, bool]:
    return {f"group_{a}": True for a in sorted(acronyms)}


def enrich(metadata: dict[str, Any], text: str, doc_type: str, lookup: EntityLookup | None) -> dict[str, Any]:
    """Typed fields for one chunk. Returns only the keys to add; never removes header fields."""
    out: dict[str, Any] = {}
    if doc_type == "researcher_profile":
        out["entity_type"] = "person"
        person = lookup.person_by_name.get(norm(metadata.get("Entity_Name"))) if lookup else None
        if person:
            out["entity_id"] = person["id"]
            out.update(_group_flags(person["groups"]))
        if metadata.get("Section") == "Publications":
            years = [int(y) for y in _PUB_YEAR.findall(text)]
            if years:
                out["year_min"], out["year_max"] = min(years), max(years)
        if metadata.get("Section") == "Projects" and metadata.get("Item_Name") and lookup:
            pr = lookup.project_by_title.get(norm(metadata["Item_Name"]))
            if pr:
                out["project_id"] = pr["id"]
    elif doc_type == "research_project":
        out["entity_type"] = "project"
        pr = lookup.project_by_title.get(norm(metadata.get("Entity_Name"))) if lookup else None
        if pr:
            out["entity_id"] = pr["id"]
            out.update(_group_flags(pr["groups"]))
            if pr.get("funder"):
                out["funder"] = pr["funder"][:300]
            for key, field in (("year_min", "start"), ("year_max", "end")):
                y = _year(pr.get(field))
                if y is not None:
                    out[key] = y
    elif doc_type == "research_group":
        m = _GROUP_TITLE.match(str(metadata.get("Document_Title") or ""))
        if m:
            acr = m.group(1).lower()
            out["entity_type"] = "group"
            out["entity_id"] = f"group:{acr}"
            out.update(_group_flags([acr]))
        else:
            out["entity_type"] = "page"
    elif doc_type == "news_article":
        out["entity_type"] = "news"
        n = lookup.news_by_title.get(norm(metadata.get("title"))) if lookup else None
        if n:
            out["entity_id"] = n["id"]
            if n.get("date"):
                out["date"] = n["date"]
                out["year_min"] = out["year_max"] = _year(n["date"])
    else:
        out["entity_type"] = "page"
    return out


def group_header_fix(metadata: dict[str, Any]) -> dict[str, Any]:
    """In group files the '##' headers are sections ('Associated Researchers', 'Original Content'),
    not entities: move them to Section and name the group as the entity."""
    m = _GROUP_TITLE.match(str(metadata.get("Document_Title") or ""))
    if not m:
        return metadata
    fixed = dict(metadata)
    if "Entity_Name" in fixed:
        fixed["Section"] = fixed.pop("Entity_Name")
    fixed["Entity_Name"] = f"Group {m.group(1).upper()}"
    return fixed


def split_news(markdown: str) -> list[tuple[str, dict[str, str]]]:
    """News archive -> [(article text, {title, date, url})], one entry per frontmatter block."""
    matches = list(_FRONTMATTER.finditer(markdown))
    articles = []
    for i, m in enumerate(matches):
        head = {}
        for line in m.group("head").splitlines():
            key, _, value = line.partition(":")
            head[key.strip()] = value.strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        body = markdown[m.end():end].strip().rstrip("-").strip()
        title = head.get("title", "")
        if title and body:
            articles.append((f"# {title}\n\n{body}", {"title": title, "date_text": head.get("date", ""),
                                                      "url": head.get("url", "")}))
    return articles
