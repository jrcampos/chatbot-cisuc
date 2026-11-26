"""Linker v2 rules for names written in full: unknown long names, typos, shared surnames."""
import pytest

from query_understanding.config import load_config
from query_understanding.inventory import generate_person_aliases
from query_understanding.linker import EntityLinker

NAMES = [("person:1", "João Barata"), ("person:2", "João Correia"), ("person:3", "Luís Macedo"),
         ("person:4", "Luís Paquete"), ("person:5", "Catarina Silva"), ("person:6", "Paula Alexandra Silva"),
         ("person:7", "Henrique Madeira"), ("person:8", "Mário Zenha-Rela"),
         ("person:9", "Maria da Graça Cristo dos Santos Lopes Ruano"), ("person:10", "Maria Pires"),
         ("person:11", "Maria Joana Santos"), ("person:12", "Rui Lopes")]


@pytest.fixture(scope="module")
def linker():
    cfg = load_config()
    people = [{"id": i, "type": "person", "name": n, "entity_name": n, "aliases": generate_person_aliases(n)}
              for i, n in NAMES]
    el = cfg["entity_linking"]
    return EntityLinker({"people": people, "projects": [], "groups": []}, accept_score=el["accept_score"],
                        fuzzy_cutoff=el["fuzzy_cutoff"], min_margin=el["min_margin"], policy="v2",
                        registry=cfg["entity_types"])


def summary(linker, q):
    return [(m["mention"], m["resolved"], m["ambiguous"]) for m in linker.resolve(q)]


@pytest.mark.parametrize("q", ["Que tese de doutoramento irá Luís Rosa apresentar?",
                               "Que tese será apresentada por Mauro Filipe da Silva Pinto?"])
def test_one_word_of_an_unknown_full_name_is_not_an_entity(linker, q):
    assert summary(linker, q) == []          # no false clarification, no wrong surname resolution


def test_typo_in_a_full_name_is_resolved_by_fuzzy_matching(linker):
    assert [r for _, r, _ in summary(linker, "Quem é o Henrqiue Madeira?")] == ["person:7"]


def test_hyphenated_surname_still_resolves(linker):
    assert [r for _, r, _ in summary(linker, "publications of Zenha-Rela")] == ["person:8"]


def test_long_name_with_a_typo_resolves_to_the_candidate_covering_the_name(linker):
    out = summary(linker, "Give me an overview of Maria da Graça Cristo dos Santos Lopes Rauno's career")
    assert [r for _, r, _ in out if r] == ["person:9"]


def test_capitalised_shared_surname_alone_asks(linker):
    out = linker.resolve("Is Silva in the SSE group?")
    silva = next(m for m in out if m["mention"] == "silva")
    assert silva["ambiguous"] and silva["low_info"] and {c["id"] for c in silva["candidates"]} == {"person:5", "person:6"}


def test_sentence_initial_word_does_not_hide_a_name(linker):
    assert [r for _, r, _ in summary(linker, "Henrique Madeira?")] == ["person:7"]
