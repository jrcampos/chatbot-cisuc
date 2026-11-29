"""
Unit tests for the optional metadata filter (`where`) of the RAG_CISUC retrieval module.
ChromaDB, the embeddings and the cross-encoder are faked.
"""

import os
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RAG_CISUC_DIR = REPO_ROOT / "application" / "RAG_CISUC"
if str(RAG_CISUC_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_CISUC_DIR))

os.environ.setdefault("CHROMA_HOST", "localhost")
os.environ.setdefault("CHROMA_PORT", "1")
os.environ.setdefault("RAG_MAX_RETRYS", "1")
os.environ.setdefault("RAG_RETRY_DELAY", "0")
os.environ.setdefault("LLM_PROVIDER", "ollama")
os.environ.setdefault("MODEL_EMBEDDINGS", "test-embeddings")
os.environ.setdefault("OLLAMA_URL", "http://localhost:1")
os.environ.setdefault("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
os.environ.setdefault("RAG_RETRIEVER_K_BM25", "20")
os.environ.setdefault("RAG_RETRIEVER_K_VECTOR", "20")
os.environ.setdefault("RAG_RRF_WEIGHT_BM25", "0.6")
os.environ.setdefault("RAG_RRF_WEIGHT_VECTOR", "0.4")
os.environ.setdefault("RAG_POOL_MULTIPLIER", "2")
os.environ.setdefault("RAG_POOL_MIN_SIZE", "20")
os.environ.setdefault("RAG_QUERY_CACHE_SIZE", "512")

if "sentence_transformers" not in sys.modules:
    _stub = types.ModuleType("sentence_transformers")

    class _UnusedCrossEncoder:
        def __init__(self, *args, **kwargs):
            pass

    _stub.CrossEncoder = _UnusedCrossEncoder
    sys.modules["sentence_transformers"] = _stub

import retrieval
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from retrieval import _matches, validate_where


def chunk(text, **meta):
    return Document(page_content=text, metadata={"source_file": "x.md", **meta})


CORPUS = [
    chunk("Alice works on machine learning and vision", type="researcher_profile", Entity_Name="Alice Silva"),
    chunk("Alice publications on deep learning", type="researcher_profile", Entity_Name="Alice Silva",
          Section="Publications"),
    chunk("Bruno works on machine learning for networks", type="researcher_profile", Entity_Name="Bruno Costa"),
    chunk("Project MLX machine learning platform", type="research_project", Entity_Name="MLX  Platform"),
]


class FakeReranker:
    def predict(self, pairs):
        return [float(len(text)) for _, text in pairs]


class FakeVectorStore:
    def __init__(self):
        self.calls = []

    def similarity_search(self, query, k, filter=None):
        self.calls.append(filter)
        return [d for d in CORPUS if _matches_chroma(d.metadata, filter)][:k]


def _matches_chroma(meta, flt):
    if flt is None:
        return True
    conds = flt.get("$and", [flt])
    return all(meta.get(k) in v["$in"] for c in conds for k, v in c.items())


class FakeUnfilteredRetriever:
    def __init__(self):
        self.calls = 0

    def invoke(self, query):
        self.calls += 1
        return list(CORPUS)


@pytest.fixture
def engine(monkeypatch):
    bm25 = BM25Retriever.from_documents(CORPUS, preprocess_func=retrieval._tokenizar)
    bm25.k = 20
    store = FakeVectorStore()
    unfiltered = FakeUnfilteredRetriever()
    monkeypatch.setattr(retrieval, "docs_para_bm25", list(CORPUS))
    monkeypatch.setattr(retrieval, "retriever_palavras_chave", bm25)
    monkeypatch.setattr(retrieval, "retriever_vetorial", unfiltered)
    monkeypatch.setattr(retrieval, "vector_store", store)
    monkeypatch.setattr(retrieval, "reranker", FakeReranker())
    monkeypatch.setattr(retrieval, "QUERY_CACHE_SIZE", 0)
    retrieval._bm25_subset_cache.clear()
    return store, unfiltered


class TestValidateWhere:
    def test_empty_is_no_filter(self):
        assert validate_where(None) == {}
        assert validate_where({}) == {}

    def test_scalar_and_list_values_are_normalised(self):
        assert validate_where({"type": "research_project", "Entity_Name": ["b", "a", "a"]}) == {
            "type": ["research_project"], "Entity_Name": ["a", "b"]}

    @pytest.mark.parametrize("bad", [
        {"text": "x"},
        {"$where": "x"},
        {"type": ""},
        {"type": [1]},
        {"type": []},
        {"type": ["x"] * 401},
        {"type": "x" * 301},
        ["type"],
    ])
    def test_rejects_anything_outside_the_allow_list(self, bad):
        with pytest.raises(ValueError):
            validate_where(bad)


def test_matching_ignores_whitespace_variants():
    assert _matches({"Entity_Name": "MLX \t Platform"}, {"Entity_Name": ["MLX Platform"]})
    assert not _matches({"Entity_Name": "MLX"}, {"Entity_Name": ["MLX Platform"]})


def test_filtered_search_returns_only_matching_chunks(engine):
    store, unfiltered = engine
    out = retrieval.get_relevant_chunks("machine learning", top_k=10, where={"Entity_Name": "Alice Silva"})
    assert out and {r["metadata"]["Entity_Name"] for r in out} == {"Alice Silva"}
    assert unfiltered.calls == 0
    assert store.calls == [{"Entity_Name": {"$in": ["Alice Silva"]}}]


def test_filter_uses_the_stored_value_for_whitespace_variants(engine):
    store, _ = engine
    out = retrieval.get_relevant_chunks("platform", top_k=5, where={"Entity_Name": "MLX Platform"})
    assert [r["metadata"]["Entity_Name"] for r in out] == ["MLX  Platform"]
    assert store.calls[-1] == {"Entity_Name": {"$in": ["MLX  Platform"]}}


def test_combined_keys_are_anded(engine):
    store, _ = engine
    out = retrieval.get_relevant_chunks(
        "learning", top_k=10, where={"Entity_Name": "Alice Silva", "Section": "Publications"})
    assert [r["text"] for r in out] == ["Alice publications on deep learning"]
    assert "$and" in store.calls[-1]


def test_without_filter_the_unfiltered_path_is_used(engine):
    store, unfiltered = engine
    out = retrieval.get_relevant_chunks("machine learning", top_k=10)
    assert len(out) == len(CORPUS)
    assert unfiltered.calls == 1
    assert store.calls == []


def test_filter_matching_nothing_returns_empty(engine):
    out = retrieval.get_relevant_chunks("anything", top_k=5, where={"Entity_Name": "Nobody"})
    assert out == []


def test_cache_separates_filtered_and_unfiltered_results(engine, monkeypatch):
    monkeypatch.setattr(retrieval, "QUERY_CACHE_SIZE", 8)
    retrieval._query_cache.clear()
    a = retrieval.get_relevant_chunks("machine learning", top_k=10, where={"Entity_Name": "Bruno Costa"})
    b = retrieval.get_relevant_chunks("machine learning", top_k=10)
    assert {r["metadata"]["Entity_Name"] for r in a} == {"Bruno Costa"}
    assert len(b) == len(CORPUS)
    retrieval._query_cache.clear()


def test_group_filter_maps_to_boolean_flags(engine, monkeypatch):
    corpus = [chunk("alpha systems", type="t", group_is=True, entity_id="person:1"),
              chunk("alpha beta", type="t", group_ac=True, entity_id="person:2")]
    monkeypatch.setattr(retrieval, "docs_para_bm25", corpus)
    retrieval._bm25_subset_cache.clear()
    assert _matches(corpus[0].metadata, {"group": ["is"]})
    assert not _matches(corpus[1].metadata, {"group": ["is"]})
    assert _matches(corpus[1].metadata, {"group": ["is", "AC"]})
    assert retrieval._chroma_filter({"group": ["is", "ac"]}) == {"$or": [{"group_is": True}, {"group_ac": True}]}
    assert retrieval._chroma_filter({"group": ["is"], "entity_id": ["person:1"]}) == {
        "$and": [{"group_is": True}, {"entity_id": {"$in": ["person:1"]}}]}


def test_entity_id_list_filter(engine):
    assert validate_where({"entity_id": ["person:1", "person:2"]}) == {"entity_id": ["person:1", "person:2"]}
