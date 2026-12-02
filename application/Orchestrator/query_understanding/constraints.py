"""Constraints stated in a message (PT/EN): years, a result limit, status and sort (cue regexes from
entities.yaml) and funding programmes. Deterministic; `today` is injected so tests are stable."""
from __future__ import annotations

import re
from datetime import date
from typing import Any

from .text import normalize, strip_accents

NUM_WORDS = {
    "um": 1, "uma": 1, "one": 1, "dois": 2, "duas": 2, "two": 2, "tres": 3, "three": 3, "quatro": 4,
    "four": 4, "cinco": 5, "five": 5, "seis": 6, "six": 6, "sete": 7, "seven": 7, "oito": 8, "eight": 8,
    "nove": 9, "nine": 9, "dez": 10, "ten": 10, "doze": 12, "twelve": 12, "quinze": 15, "fifteen": 15,
    "vinte": 20, "twenty": 20,
}
_NUM = r"(\d{1,3}|" + "|".join(NUM_WORDS) + r")"
_Y = r"((?:19[89]\d|20[0-4]\d))"
# "Horizon 2020", "Portugal 2030": a programme name, not a year
_PROGRAMME_YEARS = re.compile(r"\b(horizon|horizonte|h|portugal|pt|p|centro|compete|europa)\s?(2020|2030)\b")
_MONTHS = ("janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro|"
           "january|february|march|april|may|june|july|august|september|october|november|december|"
           "jan|feb|fev|mar|apr|abr|jun|jul|aug|ago|sep|set|oct|out|nov|dec|dez")
# a calendar date is not a year constraint ("15 March 2024")
_DATE = re.compile(
    rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:de\s+)?(?:{_MONTHS})(?:\s+(?:de\s+)?\d{{4}})?\b"
    rf"|\b(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b")
_LIMIT = (re.compile(rf"\b(?:top|ultim[oa]s|last|latest|first|primeir[oa]s|os|as|the)\s+{_NUM}\s+(?:most recent|"
                     r"mais recentes|latest|news|noticias|projects|projetos|papers|artigos|publications|publicacoes|"
                     r"calls|concursos|eventos|events|investigadores|researchers|results|resultados)\b"),
          re.compile(rf"\b(?:top|list|lista|mostra|show|give me|da me)\s+{_NUM}\b"))


def _n(tok: str) -> int:
    return int(tok) if tok.isdigit() else NUM_WORDS[tok]


def _years(t: str, today: date) -> dict[str, int]:
    out: dict[str, int] = {}
    s = _PROGRAMME_YEARS.sub(" ", t)
    if m := re.search(rf"\b(?:between|entre|from|de|desde)\s+{_Y}\s+(?:and|e|to|a|ate|until)\s+{_Y}\b", s) or \
            re.search(rf"\b{_Y}\s*[-–/]\s*{_Y}\b", s):
        a, b = int(m.group(1)), int(m.group(2))
        return {"year_from": min(a, b), "year_to": max(a, b)}
    if m := re.search(rf"\b(?:last|past|previous|ultimos|nos ultimos|os ultimos|over the last|in the last)\s+{_NUM}\s+(?:years|anos)\b", s):
        n = _n(m.group(1))
        return {"year_from": today.year - n, "year_to": today.year}
    if re.search(r"\b(this year|este ano|neste ano|in \d{0}the current year|ano corrente|current year)\b", s):
        return {"year_from": today.year, "year_to": today.year}
    if re.search(r"\b(last year|ano passado|no ano anterior|previous year)\b", s):
        return {"year_from": today.year - 1, "year_to": today.year - 1}
    for pat, key, delta in (
        (rf"\b(?:since|desde|a partir de|from)\s+(?:o ano de |the year )?{_Y}\b", "year_from", 0),
        (rf"\b(?:after|depois de|apos|posteriores? a)\s+{_Y}\b", "year_from", 1),
        (rf"\b(?:before|antes de|anteriores? a|prior to)\s+{_Y}\b", "year_to", -1),
        (rf"\b(?:until|ate|up to|till)\s+(?:ao ano de |o ano de )?{_Y}\b", "year_to", 0),
    ):
        if m := re.search(pat, s):
            out[key] = int(m.group(1)) + delta
    if out:
        return out
    ys = [int(y) for y in re.findall(rf"\b{_Y}\b", s)]
    if len(ys) == 1:
        return {"year_from": ys[0], "year_to": ys[0]}
    if len(ys) >= 2:
        return {"year_from": min(ys), "year_to": max(ys)}
    return out


def match_programmes(text: str, programmes: list[dict[str, Any]]) -> list[str]:
    """Ids of the funding programmes the text names."""
    padded = f" {normalize(text)} "
    return [p["id"] for p in programmes if any(re.search(pat, padded) for pat in p["patterns"])]


def extract_constraints(query: str, today: date, cfg: dict[str, Any]) -> dict[str, Any]:
    t = re.sub(r"\s+", " ", strip_accents(query).lower()).strip()
    c: dict[str, Any] = _years(_DATE.sub(" ", t), today)
    if m := _LIMIT[0].search(t) or _LIMIT[1].search(t):
        c["limit"] = min(50, max(1, _n(m.group(1))))
    for field, spec in cfg["constraint_fields"].items():
        if spec["kind"] == "enum":
            value = next((v for v, pats in spec["values"].items() if any(re.search(p, t) for p in pats)), None)
            if value:
                c[field] = value
    programmes = match_programmes(query, cfg["programmes"])
    if programmes:
        c["programme"] = programmes[:4]
    return c
