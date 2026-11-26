"""Dependency-free merging of several ranked result lists (used by the orchestrator executor and
by the offline retrieval benchmarks)."""
from __future__ import annotations

from typing import Any


def merge_ranked(lists: list[list[Any]], top_k: int, key=lambda x: x, k0: int = 60) -> list[Any]:
    """Balanced reciprocal-rank merge of several ranked lists.

    1. every non-empty list is guaranteed ``max(1, top_k // n)`` slots (its own best
       items), so no requested entity/sub-query can be crowded out;
    2. remaining slots are filled by RRF score sum(1 / (k0 + rank));
    3. duplicates (same ``key``, e.g. chunk id) are kept once, at their best position;
    4. deterministic: ties broken by (list index, rank).
    """
    lists = [lst for lst in lists if lst]
    if not lists or top_k <= 0:
        return []
    score: dict[Any, float] = {}
    first: dict[Any, tuple[int, int]] = {}
    item_of: dict[Any, Any] = {}
    for li, lst in enumerate(lists):
        for r, it in enumerate(lst):
            k = key(it)
            score[k] = score.get(k, 0.0) + 1.0 / (k0 + r + 1)
            first.setdefault(k, (r, li))
            item_of.setdefault(k, it)
    quota = max(1, top_k // len(lists))
    chosen: list[Any] = []
    taken: set[Any] = set()
    for lst in lists:
        for it in lst[:quota]:
            k = key(it)
            if len(chosen) >= top_k:
                break
            if k not in taken:
                taken.add(k)
                chosen.append(k)
    rest = sorted((k for k in score if k not in taken), key=lambda k: (-score[k], first[k]))
    chosen += rest[: max(0, top_k - len(chosen))]
    chosen.sort(key=lambda k: (-score[k], first[k]))
    return [item_of[k] for k in chosen[:top_k]]


def concat_truncate(lists: list[list[Any]], top_k: int, key=lambda x: x) -> list[Any]:
    """The CURRENT production merge (orchestrator.py): concatenate per target, dedupe, keep the first top_k."""
    out, seen = [], set()
    for lst in lists:
        for it in lst:
            if key(it) not in seen:
                seen.add(key(it))
                out.append(it)
    return out[:top_k]
