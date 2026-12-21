"""
Parse the submission deadlines written in call documents ("16 February 2027 – 17:00:00
CET (Brussels)", "19 de janeiro de 2027 17:00"). Times are local time (Brussels unless the
caller names another zone) and are returned as ISO-8601 UTC; a date without a time is
returned as a plain `YYYY-MM-DD`.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterator
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

# (full names, short forms) per month. A month written without a day must be a full name: the short
# forms are also English words ("ago", "set", "may") and only count next to a day.
_MONTH_NAMES = (
    ("january janeiro", "jan"), ("february fevereiro", "feb fev"), ("march março marco", "mar"),
    ("april abril", "apr abr"), ("may maio", "mai"), ("june junho", "jun"), ("july julho", "jul"),
    ("august agosto", "aug ago"), ("september setembro", "sep sept set"), ("october outubro", "oct out"),
    ("november novembro", "nov"), ("december dezembro", "dec dez"),
)
_MONTHS = {name: i for i, names in enumerate(_MONTH_NAMES, start=1) for name in " ".join(names).split()}


def _names(words: list[str]) -> str:
    return "(?:" + "|".join(sorted(words, key=len, reverse=True)) + r")\b"


_ANY_MONTH = _names(list(_MONTHS))
_FULL_MONTH = _names([name for full, _ in _MONTH_NAMES for name in full.split()])
_YEAR = r"(?P<{}>\d{{4}})(?!\d)"
_DATE = re.compile(
    r"(?:(?<!\d)(?P<d1>\d{1,2})/(?P<m1>\d{1,2})/" + _YEAR.format("y1")
    + r"|(?<![\d-])(?P<y2>\d{4})-(?P<m2>\d{2})-(?P<d2>\d{2})(?!\d)"
    + r"|(?<!\d)(?P<d3>\d{1,2})(?:st|nd|rd|th|º)?\s+(?:of\s+)?(?:de\s+)?(?P<n3>" + _ANY_MONTH + r")\.?,?\s+(?:de\s+)?"
    + _YEAR.format("y3")
    + r"|\b(?P<n4>" + _ANY_MONTH + r")\.?\s+(?P<d4>\d{1,2})(?:st|nd|rd|th)?(?!\d),?\s+" + _YEAR.format("y4")
    + r"|\b(?P<n5>" + _FULL_MONTH + r")\.?,?\s+(?:de\s+)?" + _YEAR.format("y5") + ")"
    # an optional time: "17:00", "17:00:00", "17h", "(17h30)", "11:59 p.m."
    + r"(?:\s*(?:[\u2013\u2014,-]|at|às|\()?\s*(?P<h>\d{1,2})(?::(?P<mi>\d{2})(?::(?P<s>\d{2}))?|h(?P<mh>\d{2})?)"
    + r"(?:\s*(?P<ap>[ap])\.?m\b\.?)?)?",
    re.IGNORECASE,
)
_UTC = ZoneInfo("UTC")


def _match_dates(text: str) -> Iterator[tuple[re.Match[str], date, date]]:
    """Each valid date of `text` with its first and last day (a month without a day spans the month)."""
    for m in _DATE.finditer(text or ""):
        try:
            if m["y1"] or m["y2"]:
                first = last = date(int(m["y1"] or m["y2"]), int(m["m1"] or m["m2"]), int(m["d1"] or m["d2"]))
            else:
                year, month = int(m["y3"] or m["y4"] or m["y5"]), _MONTHS[(m["n3"] or m["n4"] or m["n5"]).lower()]
                if m["n5"]:
                    first, last = date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
                else:
                    first = last = date(year, month, int(m["d3"] or m["d4"]))
        except ValueError:
            continue
        yield m, first, last


def find_dates(text: str) -> list[tuple[date, date, int, int]]:
    """
    Every date written in `text` ("20/01/2027", "2027-01-20", "January 20, 2027", "20 de janeiro de
    2027", or a month alone: "janeiro 2027") as (first day, last day, start, end); a full date has
    first == last, a month spans the month.
    """
    return [(first, last, *m.span()) for m, first, last in _match_dates(text)]


def mentions_date_from(text: str, today: date) -> bool:
    """True when `text` names a day on or after `today` (a month counts up to its last day)."""
    return any(last >= today for _, last, _, _ in find_dates(text))


def parse_deadline(text: str, tz: str = "Europe/Brussels") -> str | None:
    """The first full date of `text` (a month alone does not count): ISO UTC datetime when a time
    follows it (read in `tz`), else `YYYY-MM-DD`; None if there is none."""
    if not isinstance(text, str):
        return None
    for m, day, _ in _match_dates(text):
        if m["n5"]:
            continue
        if m["h"] is None:
            return day.isoformat()
        hour, meridiem = int(m["h"]), (m["ap"] or "").lower()
        if meridiem and not 1 <= hour <= 12:
            continue
        hour = hour % 12 + 12 if meridiem == "p" else hour % 12 if meridiem == "a" else hour
        try:
            local = datetime(day.year, day.month, day.day, hour, int(m["mi"] or m["mh"] or 0), int(m["s"] or 0),
                             tzinfo=ZoneInfo(tz))
        except ValueError:
            continue
        return local.astimezone(_UTC).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    return None


def calendar_date(value: str | None, tz: str = "Europe/Brussels") -> date | None:
    """
    The calendar date in `tz` of an ISO value: an instant (`...T16:00:00+00:00`) is converted to
    that zone first; a plain `YYYY-MM-DD` is taken as is. None if unparseable.

    Used to compare deadlines across layers: the portal API often stores the date at midnight
    UTC while call documents state "17:00:00 CET (Brussels)" — same day, different instant.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if "T" not in text and " " not in text:
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(ZoneInfo(tz)).date()
