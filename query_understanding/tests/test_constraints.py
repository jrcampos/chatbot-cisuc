from datetime import date

import pytest

from query_understanding.constraints import extract_constraints

TODAY = date(2026, 10, 14)


@pytest.mark.parametrize("q,expected", [
    ("projetos do Marco Vieira desde 2020", {"year_from": 2020}),
    ("papers published between 2018 and 2021", {"year_from": 2018, "year_to": 2021}),
    ("publicações entre 2019 e 2022", {"year_from": 2019, "year_to": 2022}),
    ("projects 2015-2017", {"year_from": 2015, "year_to": 2017}),
    ("publicações dos últimos três anos", {"year_from": 2023, "year_to": 2026}),
    ("papers from the last 5 years", {"year_from": 2021, "year_to": 2026}),
    ("projetos antes de 2010", {"year_to": 2009}),
    ("news from this year", {"year_from": 2026, "year_to": 2026}),
    ("prémios do ano passado", {"year_from": 2025, "year_to": 2025}),
    ("artigos de 2024", {"year_from": 2024, "year_to": 2024}),
])
def test_years(q, expected):
    c = extract_constraints(q, TODAY)
    assert {k: c[k] for k in expected} == expected
    assert set(c) & {"year_from", "year_to"} == set(expected)


def test_programme_year_is_not_a_year():
    c = extract_constraints("projetos Horizon 2020 do grupo SSE", TODAY)
    assert "year_from" not in c and c["programme"] == ["h2020"]
    c = extract_constraints("avisos Portugal 2030 abertos", TODAY)
    assert "year_from" not in c and c["programme"] == ["pt2030"] and c["status"] == "open"


@pytest.mark.parametrize("q,lo,hi", [
    ("calls with more than €1M budget", 1e6, None),
    ("concursos acima de 500 mil euros", 5e5, None),
    ("projects under 200k€", None, 2e5),
    ("financiamento até 1,5 milhões de euros", None, 1.5e6),
    ("budget between 100.000 € and 2 million euros", 1e5, 2e6),
])
def test_amounts(q, lo, hi):
    c = extract_constraints(q, TODAY)
    assert c.get("budget_min_eur") == lo
    assert c.get("budget_max_eur") == hi


@pytest.mark.parametrize("q,key,val", [
    ("open calls in AI", "status", "open"),
    ("concursos abertos FCT", "status", "open"),
    ("projetos a decorrer no grupo AC", "status", "ongoing"),
    ("projetos concluídos do Paulo Simões", "status", "finished"),
    ("upcoming Horizon Europe calls", "status", "upcoming"),
])
def test_status(q, key, val):
    assert extract_constraints(q, TODAY)[key] == val


def test_deadline_dates_pt_en():
    assert extract_constraints("calls closing before 15 March 2027", TODAY)["date_to"] == "2027-03-15"
    assert extract_constraints("concursos com prazo até 31 de dezembro", TODAY)["date_to"] == "2026-12-31"
    assert extract_constraints("deadline by 30/11/2026", TODAY)["date_to"] == "2026-11-30"
    c = extract_constraints("calls in the next 30 days", TODAY)
    assert c["date_from"] == "2026-10-14" and c["date_to"] == "2026-11-13"
    c = extract_constraints("avisos que fecham no próximo mês", TODAY)
    assert c["date_from"] == "2026-11-01" and c["date_to"] == "2026-11-30"


def test_limit_sort_language():
    c = extract_constraints("as últimas 5 notícias do CISUC", TODAY)
    assert c["limit"] == 5 and c["sort"] == "recent"
    assert extract_constraints("answer in english please", TODAY)["language"] == "en"


def test_no_constraints():
    assert extract_constraints("quem é o Penousal Machado?", TODAY) == {}


def test_day_month_order_is_dmy():
    assert extract_constraints("deadline 01/02/2027", TODAY)["date_to"] == "2027-02-01"
    assert extract_constraints("prazo até 3/4/2027", TODAY)["date_to"] == "2027-04-03"


def test_reference_clock_not_system_timezone(monkeypatch):
    import time as _t
    monkeypatch.setenv("TZ", "Pacific/Kiritimati")      # UTC+14: 'today' would already be tomorrow there
    _t.tzset()
    try:
        c = extract_constraints("calls in the next 10 days", TODAY)
        assert c == {"date_from": "2026-10-14", "date_to": "2026-10-24"}
        assert extract_constraints("concursos que fecham a 31 de dezembro", TODAY)["date_to"] == "2026-12-31"
    finally:
        monkeypatch.delenv("TZ")
        _t.tzset()


def test_types_are_enforced():
    from query_understanding.constraints import check_types
    check_types({"year_from": 2020, "programme": ["fct"], "budget_min_eur": 1e6})
    with pytest.raises(TypeError):
        check_types({"year_from": "2020"})
    with pytest.raises(TypeError):
        check_types({"unknown_key": 1})
