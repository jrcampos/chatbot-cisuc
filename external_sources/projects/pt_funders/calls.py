"""
Calls published on funders' own pages (source.yaml's `sites`): a site gives its listing page and the
pattern of its call links, or its call pages directly. A page is kept while it names a day from today
on; its dates are not read into fields: they stay in the page text (the description) for the reader.
Mapped by source.yaml's `fields` spec.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from external_sources.projects.common.extraction.dates import mentions_date_from
from external_sources.projects.common.normalization.transforms import transform
from external_sources.projects.common.source import SpecSource

MAX_LINKS = 40  # per listing: the newest calls; older ones are closed


def _slug(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


@transform("funder_key")
def funder_key(value: Any, ctx: dict[str, Any]) -> str | None:
    """{site, url} -> 'PTF-<site>-<page slug>'."""
    return f"PTF-{value['site']}-{_slug(value['url'])}" if value.get("site") and value.get("url") else None


class FunderCalls(SpecSource):
    """Current calls of the sites in source.yaml `sites`."""

    name = "pt_funders"
    country_scope = "PT"
    language = "en"  # a site's own language is set per record

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.sites = self.config["sites"]

    def payloads(self) -> Iterator[tuple[dict[str, Any], str | None]]:
        for site_id, site in self.sites.items():
            yield from self.isolated(site_id, self._site, site_id, site)

    def _site(self, site_id: str, site: dict[str, Any]) -> Iterator[tuple[dict[str, Any], str | None]]:
        for url in site.get("pages") or self._links(site):
            yield from self.isolated(url, self._call, url, site_id, site)

    def _call(self, url: str, site_id: str, site: dict[str, Any]) -> Iterator[tuple[dict[str, Any], str | None]]:
        if (body := self.get(url)) is None:
            return
        page = _parse(body, url)
        if not mentions_date_from(page["text"], self.today):
            # Every date it names has passed: a closure (the site may be between call cycles), not a scope rule.
            self.skip("status:closed (names no date from today on)")
            return
        yield {**page, "key": {"site": site_id, "url": url}, "url": url,
               "language": site["language"], "state": "open"}, site["label"]

    def _links(self, site: dict[str, Any]) -> list[str]:
        """Call page URLs of the site's listing, one per page slug, newest first."""
        if (body := self.get(site["listing"])) is None:
            return []
        pattern = re.compile(site["links"])
        unique: dict[str, str] = {}
        for a in _content(BeautifulSoup(body, "html.parser")).find_all("a", href=True):
            if pattern.search(url := urljoin(site["listing"], a["href"])):
                unique.setdefault(_slug(url), url)
        return self.expect(list(unique.values())[:MAX_LINKS], site["listing"], "call links")


def _content(soup: BeautifulSoup) -> Any:
    """The page's main content, without navigation, scripts and forms."""
    for tag in soup(["script", "style", "nav", "header", "footer", "form", "aside", "noscript"]):
        tag.decompose()
    return soup.find("main") or soup.find("article") or soup.body or soup


def _parse(body: bytes, url: str) -> dict[str, Any]:
    soup = BeautifulSoup(body, "html.parser")
    title = soup.find("h1")
    content = _content(soup)
    documents = [{"text": a.get_text(" ", strip=True) or "Document", "url": urljoin(url, a["href"])}
                 for a in content.find_all("a", href=True) if a["href"].lower().split("?")[0].endswith(".pdf")]
    return {"title": title.get_text(" ", strip=True) if title else None,
            "text": re.sub(r"\s+", " ", content.get_text(" ")).strip(), "documents": documents}
