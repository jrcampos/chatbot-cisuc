"""Execute a validated plan: bounded parallel retrieval per sub-query, fair merge, honest notes.

- Each sub-query goes to its source's adapter with where = source.where + sub-query filters.
- A filtered sub-query that returns nothing is retried ONCE without filters (relaxed fallback);
  this is recorded in the notes so the answer can disclose it. Unavailable sources are skipped
  and recorded. Failures and timeouts drop the sub-query, never the request.
- Results are merged with ``merge_ranked`` (every sub-query keeps a share; dedupe by chunk key),
  which also fixes the old concatenate-then-truncate behaviour.
- The executor never plans: it receives a plan dict and cannot call the planner.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

from .merge import merge_ranked


def chunk_key(doc: dict[str, Any]) -> str:
    md = doc.get("metadata") or {}
    return f"{md.get('source_file', '')}::{doc.get('text', '')}"


def merge_results(lists: list[list[dict[str, Any]]], top_k: int) -> list[dict[str, Any]]:
    return merge_ranked(lists, top_k, key=chunk_key)


def execute_plan(plan: dict[str, Any], cfg: dict[str, Any], adapters: dict[str, Any], top_k: int,
                 timeout_s: float | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    lim = cfg["limits"]
    timeout_s = timeout_s if timeout_s is not None else lim["retrieval_timeout_ms"] / 1000.0
    sqs = plan.get("sub_queries", [])[: lim["max_sub_queries"]]
    notes: list[str] = []
    if not sqs:
        return [], notes

    def one(sq: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        src = cfg["sources"][sq["source"]]
        adapter = adapters[src["store"]]
        if not src.get("available", False) or not adapter.available():
            return [], f"source_unavailable:{sq['source']}"
        where = dict(src.get("where", {}))
        where.update(sq.get("filters", {}))
        if sq.get("diversify"):
            # one chunk per record (e.g. per researcher) from a larger pool: more distinct people
            pool = adapter.search(sq["text"], where, plan.get("constraints", {}), lim.get("diversify_pool", 50))
            seen: set[str] = set()
            res = []
            for doc in pool:
                k = str((doc.get("metadata") or {}).get(sq["diversify"], ""))
                if k not in seen:
                    seen.add(k)
                    res.append(doc)
                if len(res) == top_k:
                    break
            return res, None
        res = adapter.search(sq["text"], where, plan.get("constraints", {}), top_k)
        if not res and sq.get("filters"):
            res = adapter.search(sq["text"], dict(src.get("where", {})), plan.get("constraints", {}), top_k)
            return res, f"relaxed_filter:{sq['id']}"
        return res, None

    pool = ThreadPoolExecutor(max_workers=len(sqs))
    try:
        futs = [pool.submit(one, sq) for sq in sqs]
        done, _ = wait(futs, timeout=timeout_s)
        lists = []
        for sq, f in zip(sqs, futs):
            if f not in done:
                notes.append(f"timeout:{sq['id']}")
                lists.append([])
                continue
            try:
                res, note = f.result()
            except Exception as exc:  # noqa: BLE001 - a failing sub-query is dropped, never the request
                notes.append(f"error:{sq['id']}:{type(exc).__name__}")
                lists.append([])
                continue
            if note:
                notes.append(note)
            lists.append(res)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return merge_results(lists, top_k), notes
