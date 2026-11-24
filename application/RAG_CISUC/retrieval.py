"""
 CISUC Hybrid Retrieval Engine

This module implements the core retrieval logic for the RAG system.
It performs a hybrid search combining:
- Lexical Search (BM25): Fast keyword-based retrieval using LangChain's BM25Retriever.
- Semantic Search (Vector): context-aware retrieval using ChromaDB and Ollama embeddings.

Results are fused using a Weighted Reciprocal Rank Fusion (RRF) algorithm,
then rescored by a local cross-encoder reranker to ensure the most relevant
chunks are presented to the LLM.
"""
from __future__ import annotations
import chromadb
from chromadb.api import ClientAPI
import copy
import hashlib
import os
import threading
import time
from collections import OrderedDict
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder
from typing import Any
import re

# ===== Configuration from Environment =====
# ChromaDB Connection
CHROMA_HOST: str = os.environ["CHROMA_HOST"]
CHROMA_PORT: int = int(os.environ["CHROMA_PORT"])
MAX_RETRYS: int = int(os.environ["RAG_MAX_RETRYS"])
RETRY_DELAY: int = int(os.environ["RAG_RETRY_DELAY"])

# Retrieval Configuration
RETRIEVER_K_BM25: int = int(os.environ["RAG_RETRIEVER_K_BM25"])
RETRIEVER_K_VECTOR: int = int(os.environ["RAG_RETRIEVER_K_VECTOR"])
RRF_WEIGHT_BM25: float = float(os.environ["RAG_RRF_WEIGHT_BM25"])
RRF_WEIGHT_VECTOR: float = float(os.environ["RAG_RRF_WEIGHT_VECTOR"])
POOL_MULTIPLIER: int = int(os.environ["RAG_POOL_MULTIPLIER"])
POOL_MIN_SIZE: int = int(os.environ["RAG_POOL_MIN_SIZE"])
RERANKER_MODEL: str = os.environ["RAG_RERANKER_MODEL"]
# Max entries in the per-(query, top_k) result cache; 0 disables it.
QUERY_CACHE_SIZE: int = int(os.environ["RAG_QUERY_CACHE_SIZE"])

# Models Configuration
LLM_PROVIDER: str = os.environ["LLM_PROVIDER"].lower()
print(f"[INFO] A inicializar Motor Híbrido (Provider: {LLM_PROVIDER.upper()})")

RAG_MODEL: str = os.environ["MODEL_EMBEDDINGS"]

if LLM_PROVIDER == "openai":
    # --- OPENAI ---
    embeddings: OpenAIEmbeddings = OpenAIEmbeddings(model=RAG_MODEL)
else:
    # --- OLLAMA ---
    OLLAMA_URL: str = os.environ["OLLAMA_URL"]
    embeddings: OllamaEmbeddings = OllamaEmbeddings(base_url=OLLAMA_URL, model=RAG_MODEL)

print(f"       -> Modelo de Embeddings: {RAG_MODEL}")

# Connection state with retry logic for Docker race conditions
chroma_client: ClientAPI | None = None
vector_store: Chroma | None = None
retriever_vetorial: Any | None = None

# ============================================
# ChromaDB Warm-up: Sequential connection attempts
# ============================================
for tentativa in range(1, MAX_RETRYS + 1):
    try:
        print(f"[INFO] A tentar ligar ao ChromaDB em {CHROMA_HOST}:{CHROMA_PORT} (Tentativa {tentativa}/{MAX_RETRYS})...")
        chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        
        # Verify connection status
        chroma_client.heartbeat()
        
        vector_store = Chroma(
            client=chroma_client,
            collection_name="cisuc_rag",
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"}
        )
        retriever_vetorial = vector_store.as_retriever(search_kwargs={"k": RETRIEVER_K_VECTOR})
        print("[INFO] Ligação ao ChromaDB estabelecida com sucesso!")
        break
        
    except Exception as e:
        if tentativa < MAX_RETRYS:
            print(f"[INFO] ChromaDB ainda não está pronto. A aguardar {RETRY_DELAY} segundos...")
            time.sleep(RETRY_DELAY)
        else:
            print(f"[ERRO] Não foi possível conectar ao ChromaDB após {MAX_RETRYS} tentativas. Erro: {e}")
            chroma_client = None
            vector_store = None
            retriever_vetorial = None

def _tokenizar(texto: str) -> list[str]:
    """Same tokenizer for the BM25 index and the rerank pass. The LangChain default
    (str.split) is case-sensitive and keeps punctuation ("Bycatch," != "bycatch")."""
    return re.findall(r"\w+", texto.lower())


# 2. Configure Lexical Retriever (BM25)
print("[INFO] A construir o Índice BM25...")
docs_para_bm25: list[Document] = []

if vector_store is not None:
    try:
        # Retrieve all documents currently in ChromaDB to build the BM25 index
        snapshot = vector_store.get()
        doc_contents: list[str] = snapshot.get('documents', [])
        doc_metadatas: list[dict[str, Any]] = snapshot.get('metadatas', []) or [{}] * len(doc_contents)
        
        print(f"[INFO] Foram encontrados {len(doc_contents)} chunks na base de dados!")
        
        for conteudo, metadados in zip(doc_contents, doc_metadatas):
            docs_para_bm25.append(Document(page_content=conteudo, metadata=metadados))
    except Exception as e:
        print(f"[ERRO] Falha ao extrair documentos para BM25: {e}")
else:
    print("[INFO] Base de dados indisponível (0 chunks).")

# Initialize BM25 retriever if documents were successfully retrieved
retriever_palavras_chave: BM25Retriever | None = None
if docs_para_bm25:
    retriever_palavras_chave = BM25Retriever.from_documents(docs_para_bm25, preprocess_func=_tokenizar)
    retriever_palavras_chave.k = RETRIEVER_K_BM25

# 3. Hybrid Weights and Orchestration Ready
retriever_weights: dict[str, float] = {
    "bm25": RRF_WEIGHT_BM25,
    "vector": RRF_WEIGHT_VECTOR,
}

# Cross-encoder loaded once at import (same pattern as the embeddings). CPU-only
# in the container; max_length caps per-pair cost on long chunks.
print(f"[INFO] A carregar o reranker: {RERANKER_MODEL}")
reranker = CrossEncoder(RERANKER_MODEL, max_length=512)
print("[INFO] Motor Híbrido pronto a receber pedidos!")


def _rrf_key(doc: Document) -> str:
    """Dedup/lookup key for a chunk: source file + text, so identical text from
    different files doesn't collapse into one entry."""
    return f"{doc.metadata.get('source_file', '')}::{doc.page_content}"


_reranker_lock = threading.Lock()


def _rerank_com_pontuacoes(candidates: list[Document], query: str) -> list[tuple[Document, Any]]:
    """Score each (query, chunk) pair with the cross-encoder: (doc, score) pairs, best first.
    Shared by _rerank_pool and the diagnostics trace, so both order the chunks identically."""
    if not candidates:
        return []

    # One predict at a time: the endpoint runs in a threadpool, and concurrent predicts
    # only fight over the same CPU threads (same total throughput, far worse latency).
    with _reranker_lock:
        scores = reranker.predict([(query, doc.page_content) for doc in candidates])
    return sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)


def _rerank_pool(candidates: list[Document], query: str, top_k: int) -> list[Document]:
    """Score each (query, chunk) pair with the cross-encoder and keep the top_k."""
    return [doc for doc, _ in _rerank_com_pontuacoes(candidates, query)][:top_k]


def _ref(doc: Document) -> dict[str, Any]:
    """Short identity of a chunk for the diagnostics trace. `id` is stable across queries
    (hash of the same key the fusion dedups on), so one chunk can be followed through the stages."""
    md = doc.metadata or {}
    return {
        "id": hashlib.sha1(_rrf_key(doc).encode("utf-8")).hexdigest()[:12],
        "source_file": md.get("source_file", ""),
        "entidade": md.get("Entity_Name", ""),
        "tipo": md.get("type", ""),
        "secao": md.get("Section", ""),
        "item": md.get("Item_Name", ""),
    }


# LRU cache of final results per (query, top_k). Hand-rolled instead of functools.lru_cache
# because only COMPLETE results may be cached (retriever errors are swallowed in
# get_relevant_chunks, and a partial result must never be served again) and callers
# must get copies. Invalidated only by restart, like the BM25 index built at startup.
_query_cache: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()
_query_cache_lock = threading.Lock()


def _cache_get(key: tuple[str, int]) -> list[dict[str, Any]] | None:
    if QUERY_CACHE_SIZE <= 0:
        return None
    with _query_cache_lock:
        hit = _query_cache.get(key)
        if hit is not None:
            _query_cache.move_to_end(key)
    return copy.deepcopy(hit) if hit is not None else None


def _cache_put(key: tuple[str, int], resultados: list[dict[str, Any]]) -> None:
    if QUERY_CACHE_SIZE <= 0:
        return
    entry = copy.deepcopy(resultados)
    with _query_cache_lock:
        _query_cache[key] = entry
        _query_cache.move_to_end(key)
        while len(_query_cache) > QUERY_CACHE_SIZE:
            _query_cache.popitem(last=False)


def get_relevant_chunks(query: str, top_k: int = 15, trace: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """
    Perform a weighted hybrid search using both BM25 and Vector retrievers.
    
    The results from both retrievers are merged using a custom Reciprocal Rank 
    Fusion (RRF) where each contribution is weighted:
    Score = Weight * (1 / (Rank + 1))

    Args:
        query: The user's search query.
        top_k: The final number of unique relevant chunks to return.
        trace: Optional dict filled with what every stage saw (BM25, vector, fusion, pool,
            cross-encoder scores, final order). A traced call skips the result cache (read and
            write) so that every stage really runs; the returned chunks are the same.

    Returns:
        list[dict[str, Any]]: A list of document dicts with 'text' and 'metadata'.
    """
    # 1. Clean and normalize query
    query = query.replace("'", "").replace('"', "").strip()
    print(f"\n[RAG DEBUG] A procurar a query: '{query}'")

    cache_key = (query, top_k)
    cached = _cache_get(cache_key) if trace is None else None
    if cached is not None:
        print(f"[RAG DEBUG] cache HIT ({len(cached)} documentos).")
        return cached
    # Only a run where every retriever answered without error may be cached.
    completo = True
    
    # 2. Execute retrievers in parallel (lexical)
    bm25_docs: list[Document] = []
    bm25_erro: str | None = None
    if retriever_palavras_chave is not None:
        try:
            bm25_docs = retriever_palavras_chave.invoke(query)
            print(f"[RAG DEBUG] BM25 encontrou: {len(bm25_docs)} docs.")
        except Exception as e:
            completo = False
            bm25_erro = str(e)
            print(f"[ERRO BM25] {e}")
    else:
        completo = False
        bm25_erro = "retriever indisponível"

    # 3. Execute retrievers in parallel (semantic)
    vector_docs: list[Document] = []
    vector_erro: str | None = None
    if retriever_vetorial is not None:
        try:
            vector_docs = retriever_vetorial.invoke(query)
            print(f"[RAG DEBUG] Vetores (Cosseno) encontrou: {len(vector_docs)} docs.")
        except Exception as e:
            completo = False
            vector_erro = str(e)
            print(f"[ERRO VETORES] {e}")
    else:
        completo = False
        vector_erro = "retriever indisponível"

    # 4. Score Fusion (Weighted RRF)
    scores: dict[str, dict[str, Any]] = {}
    # 1-based rank each retriever gave a chunk (first occurrence), only read by the trace.
    ranks: dict[str, dict[str, int]] = {}

    def apply_rrf(docs: list[Document], weight: float, nome: str) -> None:
        """Helper to apply rank-based scoring to the global scores map."""
        for rank, doc in enumerate(docs):
            key = _rrf_key(doc)
            if key not in scores:
                scores[key] = {"doc": doc, "score": 0.0}
            # Weighted contribution based on reciprocal rank
            scores[key]["score"] += weight * (1.0 / (rank + 1))
            ranks.setdefault(key, {}).setdefault(nome, rank + 1)

    apply_rrf(bm25_docs, retriever_weights["bm25"], "bm25")
    apply_rrf(vector_docs, retriever_weights["vector"], "vetorial")

    # 5. Widen the pool past RRF, then rerank semantically with the cross-encoder.
    sorted_entries = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    pool_size = max(top_k * POOL_MULTIPLIER, POOL_MIN_SIZE)
    pool_docs = [entry["doc"] for entry in sorted_entries[:pool_size]]

    rerank_start = time.time()
    if trace is None:
        top_docs = _rerank_pool(pool_docs, query, top_k)
    else:
        # Same helper _rerank_pool uses, but keeping the scores for the trace.
        reranked = _rerank_com_pontuacoes(pool_docs, query)
        top_docs = [doc for doc, _ in reranked][:top_k]
    rerank_s = time.time() - rerank_start

    print(
        f"[RAG DEBUG] RRF + Reranking retornaram: {len(top_docs)} documentos "
        f"(pool: {len(pool_docs)}, rerank: {rerank_s:.2f}s)."
    )

    # 6. Format results for JSON serialization
    resultados: list[dict[str, Any]] = []
    for doc in top_docs:
        resultados.append({
            "text": doc.page_content,
            "metadata": getattr(doc, "metadata", {}) or {}
        })

    if trace is not None:
        trace.update({
            "query": query,
            "top_k": top_k,
            "pool_size": pool_size,
            "completo": completo,
            "rerank_s": round(rerank_s, 3),
            # A retriever that failed or is missing says so (erro), instead of looking like "0 hits".
            "bm25": {"erro": bm25_erro, "docs": [{**_ref(d), "rank": i + 1} for i, d in enumerate(bm25_docs)]},
            "vetorial": {"erro": vector_erro, "docs": [{**_ref(d), "rank": i + 1} for i, d in enumerate(vector_docs)]},
            # Fusion output: every candidate, best first. `texto` is a prefix, enough to look for a name.
            "rrf": [
                {
                    **_ref(e["doc"]),
                    "rank": i + 1,
                    "rrf": round(e["score"], 6),
                    "rank_bm25": ranks.get(_rrf_key(e["doc"]), {}).get("bm25"),
                    "rank_vetorial": ranks.get(_rrf_key(e["doc"]), {}).get("vetorial"),
                    "texto": e["doc"].page_content[:240],
                }
                for i, e in enumerate(sorted_entries)
            ],
            "pool": [_ref(d)["id"] for d in pool_docs],
            "rerank": [
                {"id": _ref(d)["id"], "rank_ce": i + 1, "score_ce": float(s)}
                for i, (d, s) in enumerate(reranked)
            ],
            "final": [_ref(d)["id"] for d in top_docs],
        })
    elif completo and resultados:
        _cache_put(cache_key, resultados)
        print("[RAG DEBUG] cache MISS (guardado).")
    else:
        print("[RAG DEBUG] resultado incompleto ou vazio: não guardado em cache.")

    return resultados
