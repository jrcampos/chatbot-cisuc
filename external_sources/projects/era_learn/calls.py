"""
ERA-LEARN joint calls: the calls of the era-learn.eu call calendar (the next twelve months), each read
from its page: the information table, its events and the participating organisations. Kept: calls
whose first deadline has not passed, open to higher-education or research organisations, and with a
Portuguese funder (or no organisations listed yet). Horizon Europe topics (HORIZON-..., DIGITAL-...) are left to the F&T Portal sources.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date
from typing import Any

from bs4 import BeautifulSoup

from external_sources.projects.common.normalization.transforms import transform
from external_sources.projects.common.source import SpecSource

BASE_URL = "https://www.era-learn.eu"

CALENDAR = BASE_URL + "/network-information/call-calendar"
_CALL_LINK = re.compile(r"^" + re.escape(BASE_URL) + r"/network-information/networks/[^/]+/[^/?#]+$")
_FT_TOPIC = re.compile(r"^(HORIZON|DIGITAL)-")
_RESEARCH_TARGETS = re.compile(r"Higher Education|Research Organisation|Research and Technology", re.IGNORECASE)


@transform("era_learn_key")
def era_learn_key(value: Any, ctx: dict[str, Any]) -> str | None:
    """Joint call page URL -> 'ERALEARN-<network>-<call>'."""
    match = re.search(r"/networks/([^/]+)/([^/?#]+)", str(value))
    return f"ERALEARN-{match.group(1)}-{match.group(2)}" if match else None


class EraLearnCalls(SpecSource):
    """Open and announced joint calls with Portuguese funding for research organisations."""

    name = "era_learn"
    country_scope = "EU"
    language = "en"

    def payloads(self) -> Iterator[tuple[dict[str, Any], str | None]]:
        if (body := self.get(CALENDAR)) is None:
            return
        links = BeautifulSoup(body, "html.parser").find_all("a", href=True)
        urls = self.expect(list(dict.fromkeys(a["href"] for a in links if _CALL_LINK.match(a["href"]))),
                           CALENDAR, "joint call links")
        for url in urls:
            yield from self.isolated(url, self._call, url)

    def _call(self, url: str) -> Iterator[tuple[dict[str, Any], str | None]]:
        if (page := self.get(url)) is None:
            return
        raw = _parse(page)
        deadlines = [day for label, day in raw["events"].items() if label.startswith("Deadline") and day]
        launch = raw["events"].get("Launch date")
        if deadlines and _day(min(deadlines, key=_day)) < self.today:
            self.skip("status:closed")
            return
        if not (self.keep("not an EU portal topic (listed there already)", not _FT_TOPIC.match(raw["title"] or ""))
                and (not raw["countries"] or self.keep("Portugal funds it", bool(raw["portuguese_funders"])))
                and (not raw["target_groups"] or self.keep("open to research organisations", any(
                    _RESEARCH_TARGETS.search(t) for t in raw["target_groups"])))):
            return
        state = "open" if deadlines and launch and _day(launch) <= self.today else "forthcoming"
        yield {**raw, "url": url, "state": state,
               "deadline": min(deadlines, key=_day) if deadlines else None}, raw["network"]


def _day(text: str) -> date:
    day, month, year = map(int, text.split("/"))
    return date(year, month, day)


def _lines(cell: Any) -> list[str]:
    return [line for line in (s.strip() for s in cell.get_text("\n").split("\n")) if line and line != "n/a"]


def _parse(body: bytes) -> dict[str, Any]:
    soup = BeautifulSoup(body, "html.parser")
    info: dict[str, list[str]] = {}
    events: dict[str, str | None] = {}
    table = soup.select_one("table.el-table-info")
    for row in (table.tbody or table).find_all("tr", recursive=False) if table else []:
        label, value = row.find_all("td", recursive=False)[:2]
        name = label.get_text(" ", strip=True)
        if name == "Events":
            for event in value.select("tr"):
                cells = event.find_all("td")
                found = re.search(r"\d{2}/\d{2}/\d{4}", cells[1].get_text()) if len(cells) > 1 else None
                events[cells[0].get_text(" ", strip=True)] = found.group(0) if found else None
        else:
            info[name] = _lines(value)
    organisations = [[td.get_text(" ", strip=True) for td in tr.find_all("td")]
                     for t in soup.select("table") if "Country" in t.get_text() for tr in t.select("tr")]
    title = soup.find("h1")
    summary = "\n".join(f"{name}: {'; '.join(values)}" for name, values in info.items()
                        if values and name not in ("Network", "Website"))
    return {"title": title.get_text(" ", strip=True) if title else None,
            "network": " ".join(info.get("Network", [])) or None,
            "website": (info.get("Website") or [None])[0], "summary": summary or None, "events": events,
            "research_fields": info.get("Research fields", []), "target_groups": info.get("Target groups", []),
            "countries": sorted({o[0] for o in organisations if len(o) == 2}),
            "portuguese_funders": [o[1] for o in organisations if len(o) == 2 and o[0] == "Portugal"]}
