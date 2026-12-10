"""
EU Funding Calls RAG API Service

FastAPI interface for the funding-calls retrieval engine, with the same contract and failure rules
as RAG_CISUC: POST /query {query, top_k} -> {results: [{text, metadata}]}, HTTP 500 on failure
(never a silent empty list); GET /health answers 200 only after a real reranker inference and a
full retrieval, else 503 (a failed warm-up is retried by the next health check), and reports the
data freshness of every source. A query longer than MAX_QUERY_CHARS is searched by its start.
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import retrieval
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from retrieval import get_relevant_calls

from external_sources.projects.common.store.queries import connect_reader, source_freshness

# Longer queries are cut to this: it bounds the cost of the any-term text search, the embedding and the
# reranker, and the start of a long question carries its subject.
MAX_QUERY_CHARS = 1000

ready = False
_warming = threading.Lock()


def warm_up() -> bool:
    """One reranker inference and one full retrieval; only then the service is ready. Run at start and,
    while it has not succeeded, by every health check (one at a time)."""
    global ready
    if ready or not _warming.acquire(blocking=False):
        return ready
    try:
        print("[INFO] A pré-aquecer o motor de concursos...")
        retrieval.reranker.predict([("warmup", "warmup")])
        found = get_relevant_calls("research and innovation", top_k=1)
        ready = True
        print(f"[INFO] Motor de concursos pronto ({len(found)} resultado no teste).")
    except Exception as e:  # noqa: BLE001 - not ready: /health answers 503 and tries again
        print(f"[ERRO] Warm-up dos concursos falhou; /health devolve 503 e volta a tentar: {e}")
    finally:
        _warming.release()
    return ready


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    warm_up()
    yield
    print("[INFO] A desligar o RAG de concursos...")


app = FastAPI(
    title="EU Funding Calls RAG API",
    description="Hybrid lexical and semantic retrieval over open and forthcoming funding calls (EU and Portugal).",
    version="2.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(..., description=f"The search string (searched by its first {MAX_QUERY_CHARS} characters).")
    top_k: int = Field(default=8, ge=1, le=50, description="Number of calls to return.")

    @field_validator("query")
    @classmethod
    def _cap(cls, query: str) -> str:
        return query[:MAX_QUERY_CHARS]


class QueryResponse(BaseModel):
    results: list[dict[str, Any]] = Field(..., description="Retrieved calls as cited text blocks with metadata.")


@app.post("/query", response_model=QueryResponse, summary="Retrieve relevant funding calls.")
def query_calls(request: QueryRequest) -> dict[str, Any]:
    try:
        return {"results": get_relevant_calls(request.query, request.top_k)}
    except Exception as e:  # noqa: BLE001 - a failure is an error, never an empty context
        print(f"[ERRO] Erro ao processar a consulta de concursos: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail=f"Calls retrieval failed: {type(e).__name__}") from e


@app.get("/health", summary="Readiness and data freshness of every calls source.")
def health() -> Any:
    if not warm_up():
        return JSONResponse(status_code=503, content={"status": "starting"})
    try:
        with connect_reader() as conn:
            sources = source_freshness(conn)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=503, content={"status": "unavailable", "error": type(e).__name__})
    return {"status": "ok" if sources else "empty", "sources": sources}
