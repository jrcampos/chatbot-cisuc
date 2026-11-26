"""Unit tests for chunk metadata from the entity index (preprocessing/embeddings/chunk_metadata.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.embeddings.chunk_metadata import (
    EntityLookup,
    enrich,
    group_header_fix,
    norm,
    split_news,
)

INDEX = {
    "people": {"person:1": {"id": "person:1", "name": "João Silva", "groups": ["sse", "ac"]}},
    "projects": {"project:7": {"id": "project:7", "title": "DBench - Dependability", "groups": ["sse"],
                               "funder": "FCT", "start": "2001-02-01", "end": "2004-01-31"}},
    "groups": {"sse": {"id": "group:sse"}},
    "news": [{"id": "news:abc", "title": "Award for X", "date": "2026-07-17", "url": "u"}],
}
LOOKUP = EntityLookup(INDEX)


def test_norm_ignores_accents_case_and_spaces():
    assert norm("  JOÃO   Silva ") == "joao silva"


def test_person_chunk_gets_id_groups_and_publication_years():
    meta = {"Entity_Name": "Joao  Silva", "Section": "Publications"}
    out = enrich(meta, "- **[2019]** A\n- **[2021]** B", "researcher_profile", LOOKUP)
    assert out == {"entity_type": "person", "entity_id": "person:1", "group_ac": True, "group_sse": True,
                   "year_min": 2019, "year_max": 2021}


def test_project_item_inside_a_profile_is_linked():
    meta = {"Entity_Name": "João Silva", "Section": "Projects", "Item_Name": "DBench -  Dependability"}
    assert enrich(meta, "", "researcher_profile", LOOKUP)["project_id"] == "project:7"


def test_project_chunk_gets_id_groups_funder_years():
    out = enrich({"Entity_Name": "DBench - Dependability"}, "", "research_project", LOOKUP)
    assert out == {"entity_type": "project", "entity_id": "project:7", "group_sse": True, "funder": "FCT",
                   "year_min": 2001, "year_max": 2004}


def test_unknown_names_get_no_id():
    assert "entity_id" not in enrich({"Entity_Name": "Nobody"}, "", "researcher_profile", LOOKUP)
    assert "entity_id" not in enrich({"Entity_Name": "x"}, "", "research_project", None)


def test_group_chunks():
    fixed = group_header_fix({"Document_Title": "Group: SSE", "Entity_Name": "Associated Researchers"})
    assert fixed == {"Document_Title": "Group: SSE", "Section": "Associated Researchers", "Entity_Name": "Group SSE"}
    assert enrich(fixed, "", "research_group", LOOKUP) == {"entity_type": "group", "entity_id": "group:sse",
                                                           "group_sse": True}
    other = {"Document_Title": "CISUC", "Entity_Name": "Content"}
    assert group_header_fix(other) is other
    assert enrich(other, "", "research_group", LOOKUP) == {"entity_type": "page"}


def test_news_split_and_metadata():
    md = ("# CISUC News Archive\n\n---\n\n---\ntitle: Award for X\ndate: 17th Jul 26\nurl: u\n---\n\nBody one.\n\n---\n\n"
          "---\ntitle: Second\ndate: 1st Jan 25\nurl: v\n---\n\nBody two.\n")
    arts = split_news(md)
    assert [a[1]["title"] for a in arts] == ["Award for X", "Second"]
    assert arts[0][0] == "# Award for X\n\nBody one."
    assert "Body two" not in arts[0][0]
    out = enrich({"title": "Award for X"}, arts[0][0], "news_article", LOOKUP)
    assert out == {"entity_type": "news", "entity_id": "news:abc", "date": "2026-07-17", "year_min": 2026,
                   "year_max": 2026}
