import pytest

from query_understanding.config import load_config
from query_understanding.inventory import (
    generate_person_aliases,
    generate_project_aliases,
)
from query_understanding.linker import EntityLinker


def person(pid, name, known=()):
    return {"id": f"person:{pid}", "type": "person", "name": name, "entity_name": name,
            "aliases": generate_person_aliases(name, list(known))}


def project(pid, name):
    return {"id": f"project:{pid}", "type": "project", "name": name, "entity_name": name,
            "aliases": generate_project_aliases(name)}


@pytest.fixture(scope="module")
def linker():
    inv = {
        "people": [person(1, "João Carlos Cunha", ["J. C. Cunha"]), person(2, "João Miguel Cunha"),
                   person(3, "Penousal Machado"), person(4, "Pedro Henriques Abreu"),
                   person(5, "Henrique Madeira", ["H. Madeira"]), person(6, "João Barata")],
        "groups": [{"id": "group:is", "type": "group", "name": "Information Systems", "acronym": "IS",
                    "aliases": [("information systems", "group_name"), ("is", "acronym"),
                                ("sistemas de informacao", "group_name")]}],
        "projects": [project(10, "NeReLa - Network of Remote Labs"), project(11, "AIDA: Adaptive, Intelligent and Distributed Assurance")],
        "programmes": [],
    }
    return EntityLinker(inv, load_config()["entity_types"])


def ids(res):
    return [r["resolved"] for r in res]


def test_aliases_cover_accents_initials_and_orderings():
    al = dict(generate_person_aliases("João Carlos Cunha", ["J. C. Cunha"]))
    assert al["joao carlos cunha"] == "full"
    assert al["joao cunha"] == "first_last"
    assert "j c cunha" in al
    assert al["cunha"] == "surname"


def test_full_name_without_accents(linker):
    assert ids(linker.resolve("Quais os projetos do Joao Barata?")) == ["person:6"]


def test_typo_fuzzy(linker):
    assert ids(linker.resolve("publications by Penousal Machdo")) == ["person:3"]


def test_unique_first_name(linker):
    assert ids(linker.resolve("o que faz o Penousal?")) == ["person:3"]


def test_partial_name_is_ambiguous(linker):
    res = linker.resolve("Que projetos tem o João C.?")
    # "João C." matches both João Carlos Cunha and João Miguel Cunha (surname starts with C)
    assert len(res) == 1 and res[0]["ambiguous"] is True and res[0]["resolved"] is None
    assert {c["id"] for c in res[0]["candidates"]} == {"person:1", "person:2"}
    res = linker.resolve("emails do João Cunha")
    assert res[0]["ambiguous"] is True
    assert {c["id"] for c in res[0]["candidates"]} == {"person:1", "person:2"}


def test_first_initial_candidates(linker):
    res = linker.resolve("o João M. trabalha em quê?")
    assert res[0]["candidates"][0]["id"] == "person:2"
    assert res[0]["resolved"] is None   # partial names are never auto-resolved


def test_surname_needs_capital_or_honorific(linker):
    assert ids(linker.resolve("Prof. Madeira")) == ["person:5"]
    assert ids(linker.resolve("o professor madeira publicou o quê?")) == ["person:5"]
    low = linker.resolve("mesa de madeira")
    assert all(r["resolved"] is None for r in low)


def test_group_acronym_case_sensitive(linker):
    assert ids(linker.resolve("o que faz o grupo IS?")) == ["group:is"]
    assert linker.resolve("what is this") == []


def test_project_acronym_and_long_name(linker):
    assert ids(linker.resolve("objetivo do NeReLa")) == ["project:10"]
    assert ids(linker.resolve("tell me about network of remote labs")) == ["project:10"]
    assert linker.resolve("aida me a fazer isto") == []   # lowercase common word, no casing


def test_longest_span_wins(linker):
    res = linker.resolve("Pedro Henriques Abreu e Henrique Madeira")
    assert ids(res) == ["person:4", "person:5"]
