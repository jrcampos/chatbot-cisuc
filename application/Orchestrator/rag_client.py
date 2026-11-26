"""
Client for the RAG APIs used by the Orchestrator (RAG_CISUC by default, RAG_CALLS by `url`/`top_k`).

Kept separate from orchestrator.py (which builds LLM clients at import time) so the
retrieval calls can be unit-tested on their own.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import requests
from fastapi import HTTPException

RAG_API_URL: str = os.environ["RAG_API_URL"]
TOP_K: int = int(os.environ["RAG_TOP_K"])
# Per-request budget (seconds) for one RAG call served on its own.
REQUEST_TIMEOUT: float = float(os.environ["RAG_REQUEST_TIMEOUT"])
# 1 = strictly sequential calls (original behaviour); >1 = run the queries of one question in parallel.
MAX_PARALLEL: int = int(os.environ["ORCH_RAG_MAX_PARALLEL"])


def _consultar(consulta: str, timeout: float, debug: bool, *, url: str = RAG_API_URL,
               top_k: int = TOP_K, where: dict[str, Any] | None = None) -> dict[str, Any]:
    """One RAG call, optionally restricted by a metadata filter; returns the response body (`results`,
    plus `trace` when `debug`). Any failure raises HTTP 502: an empty list would be indistinguishable
    from "no relevant context" and the LLM would answer (and be evaluated) without any."""
    corpo: dict[str, Any] = {"query": consulta, "top_k": top_k}
    if debug:
        corpo["debug"] = True
    if where:
        corpo["where"] = where
    try:
        resposta = requests.post(url, json=corpo, timeout=timeout)
        resposta.raise_for_status()
        dados = resposta.json()
        if "results" not in dados or (debug and "trace" not in dados):
            raise KeyError("results" if "results" not in dados else "trace")
        return dados
    except (requests.RequestException, ValueError, KeyError) as e:
        print(f"[ERRO] Falha ao comunicar com a API RAG para '{consulta[:60]}': {e}")
        raise HTTPException(
            status_code=502, detail=f"RAG API indisponível para '{consulta[:60]}': {e}"
        ) from e


def pesquisar(consulta: str, timeout: float, *, url: str = RAG_API_URL, top_k: int = TOP_K,
              where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """One RAG query, optionally restricted by a metadata filter: the result chunks."""
    return _consultar(consulta, timeout, False, url=url, top_k=top_k, where=where)["results"]


def pesquisar_com_traco(consulta: str, timeout: float, *, url: str = RAG_API_URL, top_k: int = TOP_K,
                        where: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One RAG query asking for the per-stage trace: (result chunks, trace)."""
    dados = _consultar(consulta, timeout, True, url=url, top_k=top_k, where=where)
    return dados["results"], dados["trace"]


def _varias(consultas: list[str], consultar: Any) -> list[Any]:
    """Run `consultar(consulta, timeout)` for each query, results in the SAME order as `consultas`
    (intercalar_resultados is order-sensitive)."""
    workers = min(MAX_PARALLEL, len(consultas))
    if workers <= 1:
        return [consultar(c, REQUEST_TIMEOUT) for c in consultas]

    # The RAG serialises the cross-encoder, so up to `workers` requests can be queued behind
    # each other. A request's wait is then at most `workers` service times: scale the timeout
    # by that, so each query keeps the same budget it has when called sequentially.
    timeout = REQUEST_TIMEOUT * workers
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        futuros = [executor.submit(consultar, c, timeout) for c in consultas]
        return [
            f.result() for f in futuros
        ]  # in submission order; first failure raises
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def pesquisar_varias(consultas: list[str], *, url: str = RAG_API_URL, top_k: int = TOP_K) -> list[list[dict[str, Any]]]:
    """Run several queries and return the result lists in the SAME order as `consultas`."""
    return _varias(consultas, partial(pesquisar, url=url, top_k=top_k))


def pesquisar_varias_com_traco(consultas: list[str], *, url: str = RAG_API_URL,
                               top_k: int = TOP_K) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    """Same as pesquisar_varias, but each item is (result chunks, per-stage trace)."""
    return _varias(consultas, partial(pesquisar_com_traco, url=url, top_k=top_k))
