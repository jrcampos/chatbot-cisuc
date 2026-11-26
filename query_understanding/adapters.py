"""Source adapters: how a plan sub-query reaches a store.

A plan names SOURCES (config/intents.yaml ``sources``); each source has a ``store``. The executor
maps every store to one adapter with the same small interface, so adding a store (e.g. the
external-sources database) means adding one adapter class, not changing the planner.

    class SourceAdapter(Protocol):
        def available(self) -> bool
        def search(self, text, where, constraints, top_k) -> list[{"text", "metadata"}]

- ``RagAdapter`` (store: chroma): POST to the RAG_CISUC /query endpoint with an allow-listed
  metadata ``where`` (the source's own ``where`` + the sub-query's entity filters).
- ``ExternalCallsStub`` (store: postgres): the contract for the external-sources read API
  (funding calls / external projects). It is a STUB: ``available()`` is False and ``search``
  returns nothing, so plans that route there fall back as configured and the answer says the
  source is unavailable. When the read API exists (expected: a ``search(record_type, text,
  filters, top_k)`` function over ``external_records``), implement ``search`` by calling it with
  ``record_type`` from the source's ``where`` and the plan constraints the source lists as
  ``filterable`` (status, programme, dates, budget), and return records as
  {"text": <title + summary>, "metadata": {"source_file": <url>, "fetched_at": ..., ...}}.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol


class SourceAdapter(Protocol):
    def available(self) -> bool: ...

    def search(self, text: str, where: dict[str, Any], constraints: dict[str, Any], top_k: int) -> list[dict[str, Any]]: ...


class RagAdapter:
    """Chroma-backed sources through the RAG service. ``post(query, top_k, where)`` does the HTTP."""

    def __init__(self, post: Callable[[str, int, dict[str, Any] | None], list[dict[str, Any]]]) -> None:
        self._post = post

    def available(self) -> bool:
        return True

    def search(self, text: str, where: dict[str, Any], constraints: dict[str, Any], top_k: int) -> list[dict[str, Any]]:
        return self._post(text, top_k, where or None)


class ExternalCallsStub:
    """Placeholder for the external-sources read API (see module docstring for the contract)."""

    def available(self) -> bool:
        return False

    def search(self, text: str, where: dict[str, Any], constraints: dict[str, Any], top_k: int) -> list[dict[str, Any]]:
        return []


def build_adapters(cfg: dict[str, Any], rag_post: Callable[..., list[dict[str, Any]]],
                   extra: dict[str, SourceAdapter] | None = None) -> dict[str, SourceAdapter]:
    """One adapter per store named in the config. ``extra`` overrides/adds stores (tests, new stores)."""
    stores: dict[str, SourceAdapter] = {"chroma": RagAdapter(rag_post), "postgres": ExternalCallsStub()}
    stores.update(extra or {})
    missing = {s["store"] for s in cfg["sources"].values()} - set(stores)
    if missing:
        raise ValueError(f"no adapter for store(s) {sorted(missing)}")
    return stores
