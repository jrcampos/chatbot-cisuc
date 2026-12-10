"""Unit tests for external_sources.projects.common.extraction.dates.parse_deadline."""

import pytest

from external_sources.projects.common.extraction.dates import parse_deadline


@pytest.mark.parametrize("text,expected", [
    ("16 February 2027 – 17:00:00 CET (Brussels)", "2027-02-16T16:00:00+00:00"),
    ("15 July 2026 – 17:00:00 CEST", "2026-07-15T15:00:00+00:00"),
    ("5 Feb 2026 - 17:00 CET", "2026-02-05T16:00:00+00:00"),
    ("15 December 2026, 17:00:00 Brussels time", "2026-12-15T16:00:00+00:00"),
    ("1 SEPTEMBER 2026 at 12:30", "2026-09-01T10:30:00+00:00"),
    ("28 October 2026", "2026-10-28"),
    ("3 Mar 2027", "2027-03-03"),
])
def test_parse_deadline_variants(text, expected):
    """Brussels local times become UTC; no time keeps the plain date"""
    assert parse_deadline(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("19 de janeiro de 2027 17:00", "2027-01-19T17:00:00+00:00"),
    ("1 julho 2026 16:30", "2026-07-01T15:30:00+00:00"),
    ("5 março 2027", "2027-03-05"),
])
def test_parse_deadline_portuguese_in_lisbon(text, expected):
    """Portuguese month names; times read in the zone the caller names"""
    assert parse_deadline(text, tz="Europe/Lisbon") == expected


@pytest.mark.parametrize("text", ["", "soon", "TBD", "31 February 2026", "17:00:00 CET", "12 Foo 2026"])
def test_parse_deadline_garbage_is_none(text):
    """Unparseable or invalid input yields None without raising"""
    assert parse_deadline(text) is None


def test_parse_deadline_non_string_is_none():
    """Never raises on odd input"""
    assert parse_deadline(None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize("text,expected", [
    ("16 February 2027 17:00", "2027-02-16T16:00:00+00:00"),
    ("16 February 2027 5:00 pm", "2027-02-16T16:00:00+00:00"),
    ("16 February 2027 - 12:00 am", "2027-02-15T23:00:00+00:00"),
    ("16 February 2027 at 12:00 PM", "2027-02-16T11:00:00+00:00"),
    ("31 February 2026 then 28 October 2026", "2026-10-28"),
])
def test_parse_deadline_review_fixes(text, expected):
    """am/pm honoured, time glued to the year accepted, invalid date falls through to the next"""
    assert parse_deadline(text) == expected


def test_calendar_date_is_the_brussels_date():
    """Instants map to their Europe/Brussels calendar date; date-only strings stay as they are"""
    from datetime import date

    from external_sources.projects.common.extraction.dates import calendar_date

    assert calendar_date("2026-11-05T00:00:00+00:00") == date(2026, 11, 5)
    assert calendar_date("2026-11-03T16:00:00+00:00") == date(2026, 11, 3)
    assert calendar_date("2025-05-26T22:00:00+00:00") == date(2025, 5, 27)
    assert calendar_date("2026-11-03") == date(2026, 11, 3)
    assert calendar_date("2026-11-03T16:00:00Z") == date(2026, 11, 3)
    assert calendar_date("nonsense") is None and calendar_date(None) is None


def test_find_dates_reads_days_and_months_in_english_and_portuguese():
    from datetime import date

    from external_sources.projects.common.extraction.dates import find_dates

    text = "from December 7, 2026 to 20/01/2027; janeiro 2027 a 15 de fevereiro de 2027"
    assert [(a, b) for a, b, _, _ in find_dates(text)] == [
        (date(2026, 12, 7), date(2026, 12, 7)), (date(2027, 1, 20), date(2027, 1, 20)),
        (date(2027, 1, 1), date(2027, 1, 31)), (date(2027, 2, 15), date(2027, 2, 15))]


def test_mentions_date_from_counts_days_and_whole_months():
    from datetime import date

    from external_sources.projects.common.extraction.dates import mentions_date_from

    today = date(2026, 12, 9)
    assert mentions_date_from("submissions due by: January 20, 2027", today)
    assert mentions_date_from("candidaturas até dezembro 2026", today)  # until the month ends
    assert not mentions_date_from("Deadline: May 25, 2026. Results: 30/11/2026", today)


def test_find_dates_needs_a_month_name_and_a_whole_year():
    from datetime import date

    from external_sources.projects.common.extraction.dates import find_dates, mentions_date_from

    assert [d for d, _, _, _ in find_dates("Submissions until 2027-03-15")] == [date(2027, 3, 15)]
    assert find_dates("Item 12 20270") == []
    assert not mentions_date_from("launched two years ago, 2027 edition", date(2026, 12, 9))
    assert mentions_date_from("15 set 2027", date(2026, 12, 9))  # a short form next to a day counts
