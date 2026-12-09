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
import json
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
COLLECTION_NAME: str = "cisuc_rag"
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
# Final order of the reranked pool: "off" = cross-encoder score only; "ce_rrf" = 1/(60+rank_ce) + 1/(60+rank_rrf).
# Read once at startup (so the result cache never mixes the two orders). Not required: unset means "off".
FUSION: str = os.environ.get("RAG_FUSION", "off").strip().lower() or "off"
if FUSION not in ("off", "ce_rrf"):
    raise ValueError(f"RAG_FUSION must be 'off' or 'ce_rrf' (got '{FUSION}')")
FUSION_K: int = 60  # the usual RRF constant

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
            collection_name=COLLECTION_NAME,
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


def _fundir_ce_rrf(reranked: list[tuple[Document, Any]], posicao_rrf: dict[str, int]) -> list[tuple[Document, Any]]:
    """Reorder (doc, cross-encoder score) pairs, best cross-encoder first, by 1/(K+rank_ce) + 1/(K+rank_rrf).
    `posicao_rrf` is each chunk's 1-based place in the RRF list (by _rrf_key); a chunk missing from it counts as
    last. The scores are not touched, only the order. Ties keep the cross-encoder order (the sort is stable)."""
    fim = len(posicao_rrf) + 1
    pontuado = [(1.0 / (FUSION_K + i) + 1.0 / (FUSION_K + posicao_rrf.get(_rrf_key(doc), fim)), (doc, score))
                for i, (doc, score) in enumerate(reranked, start=1)]
    return [par for _, par in sorted(pontuado, key=lambda x: -x[0])]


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


# LRU cache of final results per (query, top_k, filter). Hand-rolled instead of functools.lru_cache
# because only COMPLETE results may be cached (retriever errors are swallowed in
# get_relevant_chunks, and a partial result must never be served again) and callers
# must get copies. Invalidated only by restart, like the BM25 index built at startup.
_query_cache: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
_query_cache_lock = threading.Lock()


def _cache_get(key: tuple[Any, ...]) -> list[dict[str, Any]] | None:
    if QUERY_CACHE_SIZE <= 0:
        return None
    with _query_cache_lock:
        hit = _query_cache.get(key)
        if hit is not None:
            _query_cache.move_to_end(key)
    return copy.deepcopy(hit) if hit is not None else None


def _cache_put(key: tuple[Any, ...], resultados: list[dict[str, Any]]) -> None:
    if QUERY_CACHE_SIZE <= 0:
        return
    entry = copy.deepcopy(resultados)
    with _query_cache_lock:
        _query_cache[key] = entry
        _query_cache.move_to_end(key)
        while len(_query_cache) > QUERY_CACHE_SIZE:
            _query_cache.popitem(last=False)


# Optional metadata filter. Only these keys may be filtered on; values are strings or short
# lists of strings. Anything else is rejected by validate_where(), so a request cannot build
# arbitrary queries.
WHERE_KEYS: frozenset[str] = frozenset({"type", "Entity_Name", "Section", "Item_Name", "Document_Title", "source_file",
                                        "entity_id", "entity_type", "project_id", "group"})
# 'group' is not a stored key: chunks carry one boolean `group_<acronym>` per research group.
GROUP_KEY = "group"
MAX_WHERE_VALUES: int = 400  # a whole relation set (all projects: 388) in one search
MAX_WHERE_VALUE_CHARS: int = 300
_BM25_SUBSET_CACHE_MAX: int = 64
_bm25_subset_cache: OrderedDict[str, BM25Retriever | None] = OrderedDict()
_bm25_subset_lock = threading.Lock()


def validate_where(where: dict[str, Any] | None) -> dict[str, list[str]]:
    """Normalise a filter {key: value | [values]} into {key: [values]}. Raises ValueError."""
    if not where:
        return {}
    if not isinstance(where, dict) or len(where) > len(WHERE_KEYS):
        raise ValueError("where must be a small object")
    out: dict[str, list[str]] = {}
    for key, value in where.items():
        if key not in WHERE_KEYS:
            raise ValueError(f"where key not allowed: {key!r}")
        values = value if isinstance(value, list) else [value]
        if not values or len(values) > MAX_WHERE_VALUES:
            raise ValueError(f"where values: 1 to {MAX_WHERE_VALUES} strings")
        if not all(isinstance(v, str) and 0 < len(v) <= MAX_WHERE_VALUE_CHARS for v in values):
            raise ValueError("where values must be non-empty strings")
        out[key] = sorted(set(values))
    return out


def _ws(text: Any) -> str:
    return " ".join(str(text).split())


def _matches(metadata: dict[str, Any], where: dict[str, list[str]]) -> bool:
    """Whitespace-insensitive equality: stored titles may contain tabs or double spaces.
    For 'group', any of the listed groups matches."""
    for key, vals in where.items():
        if key == GROUP_KEY:
            if not any(metadata.get(f"group_{v.lower()}") is True for v in vals):
                return False
        elif _ws(metadata.get(key, "")) not in {_ws(v) for v in vals}:
            return False
    return True


def _chroma_filter(where: dict[str, list[str]]) -> dict[str, Any] | None:
    """Chroma `where` built from the exact stored values, so whitespace variants still match."""
    conds: list[dict[str, Any]] = []
    for key, vals in where.items():
        if key == GROUP_KEY:
            flags = [{f"group_{v.lower()}": True} for v in vals]
            conds.append(flags[0] if len(flags) == 1 else {"$or": flags})
            continue
        wanted = {_ws(v) for v in vals}
        raw = sorted({d.metadata.get(key) for d in docs_para_bm25 if _ws(d.metadata.get(key, "")) in wanted} - {None}) or vals
        conds.append({key: {"$in": raw}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _bm25_for(where: dict[str, list[str]]) -> BM25Retriever | None:
    """BM25 restricted to the chunks matching the filter (built once per filter, LRU-cached)."""
    key = repr(sorted(where.items()))
    with _bm25_subset_lock:
        if key in _bm25_subset_cache:
            _bm25_subset_cache.move_to_end(key)
            return _bm25_subset_cache[key]
    subset = [d for d in docs_para_bm25 if _matches(d.metadata, where)]
    retriever = None
    if subset:
        retriever = BM25Retriever.from_documents(subset, preprocess_func=_tokenizar)
        retriever.k = RETRIEVER_K_BM25
    with _bm25_subset_lock:
        _bm25_subset_cache[key] = retriever
        while len(_bm25_subset_cache) > _BM25_SUBSET_CACHE_MAX:
            _bm25_subset_cache.popitem(last=False)
    return retriever


def entity_index() -> dict[str, Any] | None:
    """The structured entity index stored by the embeddings stage in '<collection>_entities'."""
    if chroma_client is None:
        return None
    try:
        colecao = chroma_client.get_collection(f"{COLLECTION_NAME}_entities")
    except Exception:
        return None
    registos = colecao.get(include=["documents"])
    partes = {i: json.loads(d) for i, d in zip(registos["ids"], registos["documents"])}
    indice: dict[str, Any] = dict(partes.pop("meta", {}))
    indice["publications"] = {}
    for chave, valor in sorted(partes.items()):
        if chave.startswith("publications:"):
            indice["publications"].update(valor)
        else:
            indice[chave] = valor
    return indice


def get_relevant_chunks(query: str, top_k: int = 15, where: dict[str, Any] | None = None,
                        trace: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """
    Perform a weighted hybrid search using both BM25 and Vector retrievers.
    
    The results from both retrievers are merged using a custom Reciprocal Rank 
    Fusion (RRF) where each contribution is weighted:
    Score = Weight * (1 / (Rank + 1))

    Args:
        query: The user's search query.
        top_k: The final number of unique relevant chunks to return.
        where: Optional metadata filter (allow-listed keys, see validate_where). Both retrievers
            search only inside the matching chunks. None searches the whole index.
        trace: Optional dict filled with what every stage saw (BM25, vector, fusion, pool,
            cross-encoder scores, final order). A traced call skips the result cache (read and
            write) so that every stage really runs; the returned chunks are the same.

    Returns:
        list[dict[str, Any]]: A list of document dicts with 'text' and 'metadata'.
    """
    # 1. Clean and normalize query
    query = query.replace("'", "").replace('"', "").strip()
    filtro = validate_where(where)
    print(f"\n[RAG DEBUG] A procurar a query: '{query}' (filtro: {sorted(filtro)})")

    cache_key: tuple[Any, ...] = (query, top_k, repr(sorted(filtro.items()))) if filtro else (query, top_k)
    cached = _cache_get(cache_key) if trace is None else None
    if cached is not None:
        print(f"[RAG DEBUG] cache HIT ({len(cached)} documentos).")
        return cached
    # Only a run where every retriever answered without error may be cached.
    completo = True
    
    # 2. Execute retrievers in parallel (lexical)
    bm25_docs: list[Document] = []
    bm25_erro: str | None = None
    lexical = _bm25_for(filtro) if filtro else retriever_palavras_chave
    if retriever_palavras_chave is not None:
        try:
            bm25_docs = lexical.invoke(query) if lexical is not None else []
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
            if filtro and vector_store is not None:
                vector_docs = vector_store.similarity_search(query, k=RETRIEVER_K_VECTOR, filter=_chroma_filter(filtro))
            else:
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
    # The scores are kept: each result carries its cross-encoder score, which callers can use to decide
    # how relevant a chunk is (not only its rank), and the trace reports them.
    reranked = _rerank_com_pontuacoes(pool_docs, query)  # cross-encoder order; the trace reports this one
    final = reranked
    if FUSION == "ce_rrf":
        final = _fundir_ce_rrf(reranked, {_rrf_key(e["doc"]): i for i, e in enumerate(sorted_entries, start=1)})
    top_docs = [doc for doc, _ in final][:top_k]
    top_scores = [float(score) for _, score in final][:top_k]
    rerank_s = time.time() - rerank_start

    print(
        f"[RAG DEBUG] RRF + Reranking retornaram: {len(top_docs)} documentos "
        f"(pool: {len(pool_docs)}, rerank: {rerank_s:.2f}s)."
    )

    # 6. Format results for JSON serialization
    resultados: list[dict[str, Any]] = []
    for doc, score in zip(top_docs, top_scores):
        resultados.append({
            "text": doc.page_content,
            "metadata": getattr(doc, "metadata", {}) or {},
            "score": round(score, 4),
        })

    if trace is not None:
        trace.update({
            "query": query,
            "top_k": top_k,
            "fusao": FUSION,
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
