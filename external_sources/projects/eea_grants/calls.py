"""
EEA Grants Portugal calls: the open calls of eeagrants.org/pt/portugal/calls, each read from its own
page (a Drupal "call" node: one `field--name-field-<name>` per value). Mapped by source.yaml's `fields` spec.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from bs4 import BeautifulSoup, Tag

from external_sources.projects.common.normalization.transforms import transform
from external_sources.projects.common.source import SpecSource

BASE_URL = "https://eeagrants.org"

LISTING = BASE_URL + "/pt/portugal/calls?status=1&page={page}"  # status 1: open
MAX_PAGES = 20
_CALL_LINK = re.compile(r"^/pt/portugal/programmes/[^/]+/calls/[^/?#]+$")


@transform("eea_key")
def eea_key(value: Any, ctx: dict[str, Any]) -> str | None:
    """Call page URL -> 'EEA-PT-<programme>-<call>'."""
    match = re.search(r"/programmes/([^/]+)/calls/([^/?#]+)", str(value))
    return f"EEA-PT-{match.group(1)}-{match.group(2)}" if match else None


class EEAGrantsCalls(SpecSource):
    """Open EEA and Norway Grants calls in Portugal."""

    name = "eea_grants"
    country_scope = "PT"
    language = "pt"

    def payloads(self) -> Iterator[tuple[dict[str, Any], str | None]]:
        paths: list[str] = []
        for page in range(MAX_PAGES):
            body = self.get(LISTING.format(page=page))
            new = [] if body is None else [
                a["href"] for a in BeautifulSoup(body, "html.parser").find_all("a", href=True)
                if _CALL_LINK.match(a["href"]) and a["href"] not in paths]
            if not new:
                break
            paths += list(dict.fromkeys(new))
        for path in paths:
            yield from self.isolated(BASE_URL + path, self._call, BASE_URL + path)

    def _call(self, url: str) -> Iterator[tuple[dict[str, Any], str | None]]:
        if (body := self.get(url)) is not None:
            raw = {**self._parse(body), "url": url, "state": "open"}
            yield raw, "EEA Grants Portugal — " + ("; ".join(raw.get("programmes") or []) or "Portugal")

    @staticmethod
    def _parse(body: bytes) -> dict[str, Any]:
        soup = BeautifulSoup(body, "html.parser")
        node = soup.select_one(".node--type-call.node--view-mode-full") or soup
        title = soup.find("h1")
        raw: dict[str, Any] = {"title": title.get_text(" ", strip=True) if title else None}
        for field in node.select("[class*='field--name-field-']"):
            if field.find_parent(class_="field") is not None:
                continue  # a value of a nested entity (a download's own date, size, ...)
            name = next(c for c in field["class"] if c.startswith("field--name-field-"))
            name = name.removeprefix("field--name-field-").replace("-", "_")
            raw[name] = _downloads(field) if name == "media_downloads" else _value(field)
        return raw


def _value(field: Tag) -> Any:
    """A field's date as shown (the stored time is not meaningful), number, list items or HTML."""
    if (time := field.find("time")) is not None:
        return time.get_text(strip=True)
    for label in field.select(".field__label"):
        label.decompose()
    items = field.select("li") or field.select(".field__item") or [field]
    if items[0].get("content"):
        return items[0]["content"]
    if len(items) > 1 or items[0].name == "li":
        return [item.get_text(" ", strip=True) for item in items]
    return items[0].decode_contents().strip()


def _downloads(field: Tag) -> list[dict[str, Any]]:
    out = []
    for media in field.select("article.media"):
        link, name = media.find("a", href=True), media.find("h3")
        if link:
            language = media.select_one(".field--name-field-taxonomy-language")
            out.append({"text": name.get_text(" ", strip=True) if name else "Documento",
                        "url": BASE_URL + link["href"] if link["href"].startswith("/") else link["href"],
                        "language": language.get_text(strip=True) if language else None})
    return out
