"""Constraint extraction (PT/EN): years, date windows, budgets, status,
programme, answer language, limit and sort. Deterministic regex + dateparser
for explicit calendar dates. ``today`` is injected so tests/evals are stable.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from functools import lru_cache
from typing import Any, TypedDict

from .config import CONFIG_DIR
from .inventory import load_programmes, match_programmes
from .text import strip_accents

NUM_WORDS = {
    "um": 1, "uma": 1, "one": 1, "dois": 2, "duas": 2, "two": 2, "tres": 3, "three": 3, "quatro": 4,
    "four": 4, "cinco": 5, "five": 5, "seis": 6, "six": 6, "sete": 7, "seven": 7, "oito": 8, "eight": 8,
    "nove": 9, "nine": 9, "dez": 10, "ten": 10, "doze": 12, "twelve": 12, "quinze": 15, "fifteen": 15,
    "vinte": 20, "twenty": 20,
}
_NUM = r"(\d{1,3}|" + "|".join(NUM_WORDS) + r")"
_Y = r"((?:19[89]\d|20[0-4]\d))"

_PROGRAMME_YEARS = re.compile(
    r"\b(horizon|horizonte|h|portugal|pt|p|centro|compete|europa)\s?(2020|2030)\b")

MONTHS = ("janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro|"
          "january|february|march|april|may|june|july|august|september|october|november|december|"
          "jan|feb|fev|mar|apr|abr|jun|jul|aug|ago|sep|set|oct|out|nov|dec|dez")


REFERENCE_TZ = "Europe/Lisbon"   # dates are interpreted in CISUC's timezone, never the server's


class Constraints(TypedDict, total=False):
    """Typed constraint record (mirrors plan.schema.json#/properties/constraints)."""
    year_from: int
    year_to: int
    date_from: str          # ISO date, inclusive
    date_to: str            # ISO date, inclusive
    budget_min_eur: float
    budget_max_eur: float
    status: str             # open | closed | ongoing | finished | upcoming
    programme: list[str]
    language: str           # pt | en
    limit: int
    sort: str               # recent | oldest


_TYPES = {"year_from": int, "year_to": int, "date_from": str, "date_to": str, "budget_min_eur": (int, float),
          "budget_max_eur": (int, float), "status": str, "programme": list, "language": str, "limit": int, "sort": str}


def check_types(c: dict[str, Any]) -> None:
    for k, v in c.items():
        if k not in _TYPES or not isinstance(v, _TYPES[k]) or isinstance(v, bool):
            raise TypeError(f"constraint {k}={v!r} has the wrong type")


def _n(tok: str) -> int:
    return int(tok) if tok.isdigit() else NUM_WORDS[tok]


@lru_cache(maxsize=1)
def _programmes() -> list[dict[str, Any]]:
    return load_programmes(CONFIG_DIR)


def _light(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()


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


def _dates(t: str, today: date) -> dict[str, str]:
    out: dict[str, str] = {}
    if m := re.search(rf"\b(?:next|proximos|nos proximos|within|in the next|dentro de)\s+{_NUM}\s+(?:days|dias)\b", t):
        return {"date_from": today.isoformat(), "date_to": (today + timedelta(days=_n(m.group(1)))).isoformat()}
    if re.search(r"\b(next month|proximo mes|mes que vem)\b", t):
        first_next = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
        last_next = (first_next + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        return {"date_from": first_next.isoformat(), "date_to": last_next.isoformat()}
    if re.search(r"\b(this month|este mes|neste mes|ate ao fim do mes|end of the month|fim do mes)\b", t):
        last = (today.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        return {"date_from": today.isoformat(), "date_to": last.isoformat()}
    if re.search(r"\b(next week|proxima semana|semana que vem)\b", t):
        return {"date_from": today.isoformat(), "date_to": (today + timedelta(days=7)).isoformat()}
    # explicit calendar dates: 31/12/2026, 15 de marco (de 2027), march 15(, 2027), 2026-11-30
    pats = [r"\b\d{4}-\d{2}-\d{2}\b", r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
            rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:de\s+)?(?:{MONTHS})(?:\s+(?:de\s+)?\d{{4}})?\b",
            rf"\b(?:{MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"]
    for p in pats:
        if m := re.search(p, t):
            d = _parse_date(m.group(0), today)
            if d is None:
                continue
            before = t[: m.start()]
            if re.search(r"(after|depois de|apos|from|a partir de|desde|since)\s*(o dia |the |dia )?$", before):
                out["date_from"] = d.isoformat()
            else:   # "until/by/before/ate/deadline ..." and bare dates -> upper bound
                out["date_to"] = d.isoformat()
            break
    return out


_DATE_SPAN = re.compile(
    rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:de\s+)?(?:{MONTHS})(?:\s+(?:de\s+)?\d{{4}})?\b"
    rf"|\b(?:{MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b")


def _parse_date(s: str, today: date) -> date | None:
    from datetime import datetime

    import dateparser  # local import: ~0.3 s import cost only when a date is present
    s_clean = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)
    dt = dateparser.parse(s_clean, languages=["pt", "en"],
                          settings={"RELATIVE_BASE": datetime(today.year, today.month, today.day),
                                    "PREFER_DATES_FROM": "future", "DATE_ORDER": "DMY",
                                    "TIMEZONE": REFERENCE_TZ, "RETURN_AS_TIMEZONE_AWARE": False})
    return dt.date() if dt else None


_MULT = {"k": 1e3, "mil": 1e3, "thousand": 1e3, "m": 1e6, "mio": 1e6, "mn": 1e6, "milhao": 1e6,
         "milhoes": 1e6, "million": 1e6, "millions": 1e6, "mil milhoes": 1e9, "billion": 1e9, "bn": 1e9}
_AMT = re.compile(
    r"(?:€\s*(?P<a>\d+(?:[.,]\d+)*)\s*(?P<ua>k|m|mio|mn|bn|mil milhoes|mil|milhoes|milhao|million|millions|thousand|billion)?\b"
    r"|(?P<b>\d+(?:[.,]\d+)*)\s*(?P<ub>k|m|mio|mn|bn|mil milhoes|mil|milhoes|milhao|million|millions|thousand|billion)?\s*(?:de\s+)?(?:€|eur\b|euros?\b))")


_UNITS = r"(k|m|mio|mn|bn|mil milhoes|mil|milhoes|milhao|million|millions|thousand|billion)?"
_BETWEEN_AMT = re.compile(
    rf"\b(?:between|entre)\s+€?\s*(\d+(?:[.,]\d+)*)\s*{_UNITS}\s*(?:€|eur\b|euros?\b)?\s+(?:and|e|to|a)\s+"
    rf"€?\s*(\d+(?:[.,]\d+)*)\s*{_UNITS}\s*(?:de\s+)?(?:€|eur\b|euros?\b)")


def _to_number(num: str) -> float:
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", num):        # 1.000.000 / 1,000,000
        return float(re.sub(r"[.,]", "", num))
    return float(num.replace(",", "."))


def _amounts(t: str) -> dict[str, float]:
    if m := _BETWEEN_AMT.search(t):
        a = _to_number(m.group(1)) * _MULT.get((m.group(2) or "").strip(), 1.0)
        b = _to_number(m.group(3)) * _MULT.get((m.group(4) or "").strip(), 1.0)
        return {"budget_min_eur": min(a, b), "budget_max_eur": max(a, b)}
    found = []
    for m in _AMT.finditer(t):
        num = m.group("a") or m.group("b")
        unit = (m.group("ua") or m.group("ub") or "").strip()
        found.append((m.start(), _to_number(num) * _MULT.get(unit, 1.0)))
    if not found:
        return {}
    if len(found) >= 2 and re.search(r"\b(between|entre)\b", t):
        a, b = sorted(v for _, v in found[:2])
        return {"budget_min_eur": a, "budget_max_eur": b}
    pos, val = found[0]
    before = t[max(0, pos - 30): pos]
    if re.search(r"(more than|over|above|at least|exceeding|greater than|mais de|acima de|superior(es)? a|pelo menos|no minimo|>=?)\s*$", before):
        return {"budget_min_eur": val}
    if re.search(r"(less than|under|below|up to|at most|max(imum)?|menos de|abaixo de|inferior(es)? a|ate|no maximo|<=?)\s*$", before):
        return {"budget_max_eur": val}
    return {"budget_min_eur": val, "budget_max_eur": val}


_PY_TYPES = {"integer": int, "number": (int, float), "string": str, "date": str, "list": list}


def extract_constraints(query: str, today: date, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Registry-driven: builtin parsers (years/dates/amounts/limit), 'enum' fields from cue
    regexes, 'list_from_file' fields (programmes). Only registered fields are emitted."""
    if cfg is None:
        from .rules import _cfg
        cfg = _cfg(None)
    fields = cfg["constraint_fields"]
    parsers = {spec.get("parser") for spec in fields.values() if spec["kind"] == "builtin"}
    t = _light(query)
    c: dict[str, Any] = {}
    if "dates" in parsers:
        c.update(_dates(t, today))
    if "years" in parsers:
        c.update(_years(_DATE_SPAN.sub(" ", t), today))
    if "amounts" in parsers:
        c.update(_amounts(t))
    if "limit" in parsers and (m := re.search(rf"\b(?:top|ultim[oa]s|last|latest|first|primeir[oa]s|os|as|the)\s+{_NUM}\s+(?:most recent|mais recentes|latest|news|noticias|projects|projetos|papers|artigos|publications|publicacoes|calls|concursos|eventos|events|investigadores|researchers|results|resultados)\b", t) \
            or re.search(rf"\b(?:top|list|lista|mostra|show|give me|da me)\s+{_NUM}\b", t)):
        c["limit"] = min(50, max(1, _n(m.group(1))))
    for f, spec in fields.items():
        if spec["kind"] == "enum":
            for value, pats in spec["values"].items():
                if any(re.search(p, t) for p in pats):
                    c[f] = value
                    break
        elif spec["kind"] == "list_from_file":
            found = match_programmes(query, cfg.get("_lists", {}).get(f, []))
            if found:
                c[f] = found[:4]
    c = {k: v for k, v in c.items() if k in fields}
    for k, v in c.items():
        want = _PY_TYPES[fields[k]["json_type"]]
        if not isinstance(v, want) or isinstance(v, bool):
            raise TypeError(f"constraint {k}={v!r} has the wrong type")
    return c
