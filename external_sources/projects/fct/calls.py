"""
FCT calls (fct.pt/concursos): the open and scheduled tabs of the listing, read once without a filter
and once per call type (source.yaml `programmes`) to label each call, then every call's own page:
title, sections (the summary first), timeline and documents. Then, as forthcoming, the calls of FCT's
annual calendar (a PDF linked from the listing) that are not listed yet and whose submission period
has not ended. Payloads are mapped by source.yaml's `fields` and `calendar` specs.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from bs4 import BeautifulSoup

from external_sources.core.documents.convert import pdf_to_text
from external_sources.projects.common.extraction.dates import find_dates
from external_sources.projects.common.normalization.transforms import html_to_text, transform
from external_sources.projects.common.source import SpecSource, same_title, words

BASE_URL = "https://www.fct.pt"

LISTING = BASE_URL + "/concursos/?tab={tab}&paged={page}"
TABS = ("open", "scheduled")
MAX_PAGES = 30
_CALL_LINK = re.compile(r"^/concursos/([^/?#]+)/?$")
_CALENDAR_LINK = re.compile(r"CalendarioConcursosFCT_\d{4}\.pdf$")


@transform("fct_key")
def fct_key(value: Any, ctx: dict[str, Any]) -> str | None:
    """Call page URL -> 'FCT-<slug>'."""
    match = re.search(r"/concursos/([^/?#]+)", str(value))
    return f"FCT-{match.group(1)}" if match else None


@transform("fct_calendar_key")
def fct_calendar_key(value: Any, ctx: dict[str, Any]) -> str | None:
    """Calendar call name -> 'FCT-calendario-<words>'."""
    return "FCT-calendario-" + "-".join(words(str(value))) if value else None


@transform("fct_sections")
def fct_sections(value: Any, ctx: dict[str, Any]) -> str | None:
    """{section name: html} -> 'Name\\ntext' blocks."""
    blocks = [f"{name}\n{text}" for name, html in value.items() if (text := html_to_text(html, ctx))]
    return "\n\n".join(blocks) or None


class FCTCalls(SpecSource):
    """Open and scheduled FCT calls."""

    name = "fct"
    country_scope = "PT"
    language = "pt"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        programmes = self.config["programmes"]["programmes"]
        self.types = {str(p["id"]): p["label"] for p in programmes.values()}
        self.calendar_spec = self.spec("calendar")

    def spec_for(self, raw: dict[str, Any]) -> Any:
        return self.calendar_spec if raw.get("kind") == "calendar" else self.field_spec

    def payloads(self) -> Iterator[tuple[dict[str, Any], str | None]]:
        listed: list[str] = []
        for tab in TABS:
            slugs = self._listing(tab)
            labels = {slug: label for type_id, label in self.types.items()
                      for slug in self._listing(tab, type_id)} if slugs else {}
            for slug in slugs:
                url = f"{BASE_URL}/concursos/{slug}/"
                yield from self.isolated(url, self._call, url, tab, labels.get(slug, "FCT"), listed)
        yield from self.isolated("calendar", self._calendar, listed)

    def _call(self, url: str, tab: str, label: str, listed: list[str]) -> Iterator[tuple[dict[str, Any], str | None]]:
        if (page := self.get(url)) is not None:
            raw = {**self._parse(page), "url": url, "tab": tab}
            listed.append(raw["title"] or "")
            yield raw, label

    def _calendar(self, listed: list[str]) -> Iterator[tuple[dict[str, Any], str | None]]:
        """The calendar's calls not listed yet whose submission period has not ended."""
        listing = LISTING.format(tab="open", page=1)
        if (body := self.get(listing)) is None:
            return
        links = self.expect(BeautifulSoup(body, "html.parser").find_all("a", href=_CALENDAR_LINK), listing,
                            "calendar link")
        if not links or (pdf := self.get(link := links[0]["href"])) is None:
            return
        try:
            rows = _calendar_rows(pdf_to_text(pdf))
        except Exception as exc:  # noqa: BLE001 — an unreadable calendar never stops the listed calls
            self.fail("calendar", link, exc)
            return
        for row in rows:
            ends = [last for _, last, _, _ in find_dates(row["submission"])]
            if ends and max(ends) < self.today:
                self.skip("status:closed")
                continue
            if any(same_title(row["title"], title) for title in listed):
                self.skip("duplicate")
                continue
            state = "open" if "permanência" in row["submission"].lower() else "forthcoming"
            yield {**row, "kind": "calendar", "url": link, "state": state}, "FCT"

    def _listing(self, tab: str, type_id: str | None = None) -> list[str]:
        """Call slugs of one tab (optionally one call type), over every page."""
        slugs: list[str] = []
        for page in range(1, MAX_PAGES + 1):
            body = self.get(LISTING.format(tab=tab, page=page) + (f"&type={type_id}" if type_id else ""))
            if body is None:
                break
            content = self.expect(BeautifulSoup(body, "html.parser").select(".content-page__body"),
                                  LISTING.format(tab=tab, page=page), "listing body")
            found = [m.group(1) for a in (content[0].find_all("a", href=True) if content else [])
                     if (m := _CALL_LINK.match(a["href"]))]
            new = [s for s in dict.fromkeys(found) if s not in slugs]
            if not new:
                break
            slugs += new
        return slugs

    @staticmethod
    def _parse(body: bytes) -> dict[str, Any]:
        soup = BeautifulSoup(body, "html.parser")
        intro = soup.select_one(".single-call__intro")
        sections = {"Resumo": str(intro) if intro else ""} | {
            name.get_text(strip=True): str(content) for item in soup.select("li.faq__item")
            if (name := item.select_one(".faq__item__button__name"))
            and (content := item.select_one(".faq__item__content"))}
        timeline = {}  # "<b>19 janeiro 2027 (17h)</b> Encerramento das candidaturas"
        for li in soup.select(".single-call__sidebar .timeline li"):
            if when := li.find("b"):
                date = when.extract().get_text(" ", strip=True)
                timeline[li.get_text(" ", strip=True)] = date
        # myFCT document ids are base64: a literal '+' would be read as a space.
        documents = [{"text": a.get_text(" ", strip=True), "url": a["href"].replace("+", "%2B")}
                     for a in soup.select(".single-call__sidebar .download_box a[href]")
                     if "FileDisplay" in a["href"] or a["href"].lower().endswith(".pdf")]
        apply = soup.find("a", href=re.compile(r"RedirectToApplication"))
        title = soup.find("h1")
        return {"title": title.get_text(" ", strip=True) if title else None, "sections": sections,
                "timeline": timeline, "documents": documents, "apply_url": apply["href"] if apply else None}


_NOT_A_CELL = re.compile(r"^(\d+|Resultados|Provisórios|Envio de|relatórios|\(\*\d\).*)$")


def _calendar_rows(text: str) -> list[dict[str, str]]:
    """
    The rows of the calendar's tables, from `pdftotext -layout` text. A header line ("Concursos   Aviso
    de Abertura   Submissão de Candidaturas", above "Provisórios") gives the column starts. Every row has
    one notice date ("Aviso de Abertura") and its other cells are vertically centred on it, so a row
    spans the lines from midway to the previous notice to midway to the next.
    """
    rows, columns, table = [], None, []
    lines = text.replace("\f", "\n").split("\n")
    for i, line in enumerate(lines):
        if "Aviso de Abertura" not in line:
            table += [] if _NOT_A_CELL.match(line.strip()) else [line]
            continue
        rows += _table_rows(table, columns) if columns else []
        following = lines[i + 1] if i + 1 < len(lines) else ""
        columns = [0, line.index("Aviso de Abertura"), re.search(r"Submissão|Receção", line).start(),
                   len(following) - len(following.lstrip())]
        table = []
    return rows + (_table_rows(table, columns) if columns else [])


def _table_rows(lines: list[str], columns: list[int]) -> list[dict[str, str]]:
    notices: list[list[int]] = []  # runs of consecutive lines with notice text
    for i, line in enumerate(lines):
        if line[columns[1]:columns[2]].strip():
            if notices and notices[-1][-1] == i - 1:
                notices[-1].append(i)
            else:
                notices.append([i])
    centres = [(run[0] + run[-1]) / 2 for run in notices]
    bounds = [0, *(int((a + b) / 2) + 1 for a, b in zip(centres, centres[1:])), len(lines)]
    rows = []
    for lo, hi in zip(bounds, bounds[1:]):
        name, notice, submission, results = (" ".join(" ".join(line[a:b] for line in lines[lo:hi]).split())
                                             for a, b in zip(columns, [*columns[1:], None]))
        name = re.sub(r"\s*\(\*\d\)", "", name)
        rows.append({"title": name, "notice": notice, "submission": submission, "results": results,
                     "description": f"{name}: concurso previsto no calendário de concursos da FCT. "
                                    f"Aviso de abertura: {notice}. Submissão de candidaturas: {submission}. "
                                    f"Resultados: {results}."})
    return rows
