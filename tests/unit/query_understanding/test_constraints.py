from datetime import date

import pytest

from query_understanding.config import load_config
from query_understanding.constraints import extract_constraints as _extract

TODAY = date(2026, 10, 14)
CFG = load_config()


def extract_constraints(q, today):
    return _extract(q, today, CFG)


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


@pytest.mark.parametrize("q,key,val", [
    ("open calls in AI", "status", "open"),
    ("concursos abertos FCT", "status", "open"),
    ("projetos a decorrer no grupo AC", "status", "ongoing"),
    ("projetos concluídos do Paulo Simões", "status", "finished"),
    ("upcoming Horizon Europe calls", "status", "upcoming"),
])
def test_status(q, key, val):
    assert extract_constraints(q, TODAY)[key] == val


def test_limit_and_sort():
    c = extract_constraints("as últimas 5 notícias do CISUC", TODAY)
    assert c["limit"] == 5 and c["sort"] == "recent"


def test_a_calendar_date_is_not_a_year():
    assert "year_from" not in extract_constraints("calls closing before 15 March 2027", TODAY)


def test_no_constraints():
    assert extract_constraints("quem é o Penousal Machado?", TODAY) == {}
