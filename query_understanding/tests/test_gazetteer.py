import pytest

from query_understanding.config import CONFIG_DIR
from query_understanding.gazetteer import (
    StaleInventoryError,
    build_from_chunks,
    check_inventory,
)
from query_understanding.linker import EntityLinker


def profile_chunk(cid, name, pid, aliases, group=("Software and Systems Engineering", "SSE")):
    text = (f"[Context: Researcher Profile | About: {name}]\n## {name}\n**Aliases / Known As:** {aliases}\n"
            f"**Id:** {pid}\n**Research Groups:**\n  - **{group[0]} ({group[1]}):** desc\n")
    return {"id": cid, "text": text, "metadata": {"type": "researcher_profile", "Entity_Name": name,
                                                  "source_file": "enriched_api-users.md"}}


def project_chunk(cid, name, pid):
    text = f"## {name}\n**Project ID:** {pid}\n**Period:** 2024-01-01 to 2027-12-31\n**Funded By:** FCT\n"
    return {"id": cid, "text": text, "metadata": {"type": "research_project", "Entity_Name": name}}


def group_chunk(cid, acr):
    return {"id": cid, "text": "group text", "metadata": {"type": "research_group", "Document_Title": f"Group: {acr}"}}


BASE = [profile_chunk("c1", "Henrique Madeira", 2, "H. Madeira"),
        profile_chunk("c2", "Marco Vieira", 5, "M. Vieira"),
        project_chunk("c3", "DBench - Dependability Benchmarking", 1),
        group_chunk("c4", "SSE")]


def test_new_entity_is_linked_after_rebuild_without_manual_edit():
    inv = build_from_chunks(BASE, CONFIG_DIR)
    assert EntityLinker(inv).resolve("Quem é a Zulmira Fictícia?") == []
    # new data arrives in the corpus (e.g. a new researcher and a new project): rebuild only
    new = BASE + [profile_chunk("c5", "Zulmira Fictícia Quaresma", 99999, "Z. Quaresma"),
                  project_chunk("c6", "QUIMERA - Quantum Imaginary Research", 777)]
    inv2 = build_from_chunks(new, CONFIG_DIR)
    lk = EntityLinker(inv2)
    assert [r["resolved"] for r in lk.resolve("Quem é a Zulmira Fictícia Quaresma?")] == ["person:99999"]
    assert [r["resolved"] for r in lk.resolve("publicações de zulmira quaresma")] == ["person:99999"]
    assert [r["resolved"] for r in lk.resolve("objetivo do QUIMERA")] == ["project:777"]
    assert inv2["people"][-1]["group"] == "sse"
    assert next(g for g in inv2["groups"] if g["id"] == "group:sse")["name"] == "Software and Systems Engineering"
    assert next(p for p in inv2["projects"] if p["id"] == "project:777")["programmes"] == ["fct"]


def test_stale_inventory_is_detected_loudly():
    inv = build_from_chunks(BASE, CONFIG_DIR)
    assert check_inventory(inv, [c["metadata"] for c in BASE]) == []
    grown = BASE + [profile_chunk("c5", "Zulmira Fictícia Quaresma", 99999, "Z. Quaresma")]
    with pytest.raises(StaleInventoryError, match="entity set changed"):
        check_inventory(inv, [c["metadata"] for c in grown])
    assert check_inventory(inv, [c["metadata"] for c in grown], on_stale="warn")


def test_ids_are_canonical_and_stable():
    a = build_from_chunks(BASE, CONFIG_DIR)
    b = build_from_chunks(list(reversed(BASE)), CONFIG_DIR)
    assert [p["id"] for p in a["people"]] == [p["id"] for p in b["people"]]
    assert a["manifest"]["source"]["entity_set_sha256"] == b["manifest"]["source"]["entity_set_sha256"]
    no_id = [{"id": "x", "text": "## Ana Nova\n", "metadata": {"type": "researcher_profile", "Entity_Name": "Ana Nova"}}]
    assert build_from_chunks(no_id, CONFIG_DIR)["people"][0]["id"] == "person:ana-nova"


def test_project_short_names_cover_the_title_formats_of_the_index():
    from query_understanding.inventory import generate_project_aliases

    def short(title):
        return [a for a, kind in generate_project_aliases(title) if kind == "acronym"]
    assert short("AdaptDB: Auto-Adaptability of Database Server") == ["adaptdb"]           # colon, no space before
    assert short("BIOINK- Incremental Kernel Learning") == ["bioink"]                       # dash, no space before
    assert short("ICT FP7 GINSENG - Performance Control in WSN") == ["ict fp7 ginseng", "ginseng"]
    assert short("HeartWays (FP7) - Advanced solution for Cardiac Patients") == ["heartways"]
    assert short("Software Technology for an Evolutionary Partnership (CRITICAL STEP)") == ["critical step"]
    assert short("IST FP6 MyHeart") == ["myheart"]                                            # no separator
    assert short("COST Action 282 - Knowledge Exploration") == ["cost action 282"]           # never a bare number
    assert short("Middleware for Wireless Sensor Networks") == []                             # a plain title
