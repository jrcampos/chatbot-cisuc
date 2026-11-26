"""Offline retrieval over the real cisuc_rag chunks (dumped from cisuc-chromadb:local).

``baseline_search`` re-implements application/RAG_CISUC/retrieval.py
get_relevant_chunks() faithfully: LangChain BM25Retriever defaults
(whitespace split, case-sensitive, BM25Okapi k1=1.5 b=0.75, k=10), dense top-10
cosine (exact here; Chroma uses HNSW - approximation differences possible),
weighted RRF 0.6/0.4 with 1/(rank+1), pool=max(2k,20), 50/50 lexical rescoring.
``orchestrator_baseline`` reproduces orchestrator.py: split SLM output on '|',
one RAG call per target, dedupe on (source_file, text), truncate to TOP_K.

``planned_search`` executes a validated plan: per-sub-query metadata filter
(source view + entity filter), hybrid search inside the filtered subset, merge
across sub-queries by rank interleaving (each sub-query keeps a fair share).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .merge import concat_truncate, merge_ranked
from .text import normalize


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


class Corpus:
    def __init__(self, data_dir: Path) -> None:
        self.chunks: list[dict[str, Any]] = json.loads((data_dir / "chunks.json").read_text(encoding="utf-8"))
        emb = np.load(data_dir / "chunks.npy")
        self.emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.texts = [c["text"] for c in self.chunks]
        self.meta = [c["metadata"] for c in self.chunks]
        self.bm25_prod = BM25Okapi([t.split() for t in self.texts])          # LangChain default preprocess
        self.bm25_norm = BM25Okapi([normalize(t).split() for t in self.texts])  # accent/case-insensitive
        self.keys = [f"{m.get('source_file', '')}::{t}" for m, t in zip(self.meta, self.texts)]
        self.ids = [c["id"] for c in self.chunks]

    # ---------------------------------------------------------------- filters
    def mask(self, where: dict[str, Any]) -> np.ndarray:
        m = np.ones(len(self.chunks), dtype=bool)
        for k, v in where.items():
            vals = {_ws(str(x)) for x in v} if isinstance(v, list) else {_ws(str(v))}
            m &= np.array([_ws(str(md.get(k, ""))) in vals for md in self.meta])
        return m

    def matches_any(self, idx: int, filters: list[dict[str, str]]) -> bool:
        md = self.meta[idx]
        return any(all(_ws(str(md.get(k, ""))) == _ws(v) for k, v in f.items()) for f in filters)

    # ---------------------------------------------------------------- production replica
    def baseline_search(self, query: str, qvec: np.ndarray, top_k: int = 15) -> list[int]:
        query = query.replace("'", "").replace('"', "").strip()
        scores = self.bm25_prod.get_scores(query.split())
        bm25_top = list(np.argsort(scores)[::-1][:10])
        sims = self.emb @ (qvec / np.linalg.norm(qvec))
        vec_top = list(np.argsort(-sims)[:10])
        fused: dict[str, dict[str, Any]] = {}
        for docs, w in ((bm25_top, 0.6), (vec_top, 0.4)):
            for rank, i in enumerate(docs):
                k = self.keys[i]
                fused.setdefault(k, {"i": i, "s": 0.0})["s"] += w * (1.0 / (rank + 1))
        pool = sorted(fused.values(), key=lambda e: e["s"], reverse=True)[: max(top_k * 2, 20)]
        if not pool:
            return []
        cand = [e["i"] for e in pool]
        b = BM25Okapi([self.texts[i].lower().split() for i in cand]).get_scores(query.lower().split())
        r = [e["s"] for e in pool]

        def norm(v: list[float]) -> list[float]:
            lo, hi = min(v), max(v)
            return [0.0] * len(v) if hi - lo < 1e-9 else [(x - lo) / (hi - lo) for x in v]

        comb = [0.5 * x + 0.5 * y for x, y in zip(norm(list(b)), norm(r))]
        order = sorted(range(len(cand)), key=lambda j: comb[j], reverse=True)
        return [cand[j] for j in order][:top_k]

    def orchestrator_baseline(self, slm_output: str, vec_of, top_k: int = 15, merge: str = "concat") -> list[int]:
        targets = [a.strip() for a in slm_output.split("|") if a.strip()] or [slm_output]
        lists = [self.baseline_search(t, vec_of(t), top_k) for t in targets]
        if merge == "balanced":
            return merge_ranked(lists, top_k, key=lambda i: self.ids[i])
        return concat_truncate(lists, top_k, key=lambda i: self.keys[i])

    # ---------------------------------------------------------------- planned
    def hybrid_in(self, text: str, qvec: np.ndarray, mask: np.ndarray, k: int = 10) -> list[int]:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []
        bs = self.bm25_norm.get_scores(normalize(text).split())[idx]
        ds = self.emb[idx] @ (qvec / np.linalg.norm(qvec))
        b_top = idx[np.argsort(-bs)[:k]] if bs.max() > 0 else np.array([], dtype=int)
        d_top = idx[np.argsort(-ds)[:k]]
        fused: dict[int, float] = {}
        for docs, w in ((b_top, 0.6), (d_top, 0.4)):
            for rank, i in enumerate(docs):
                fused[int(i)] = fused.get(int(i), 0.0) + w / (rank + 1)
        return [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])]

    def planned_search(self, plan: dict[str, Any], cfg: dict[str, Any], vec_of, top_k: int = 15) -> list[int]:
        lists = []
        for sq in plan["sub_queries"]:
            where = dict(cfg["sources"][sq["source"]].get("where", {}))
            where.update(sq["filters"])
            m = self.mask(where)
            res = self.hybrid_in(sq["text"], vec_of(sq["text"]), m, k=top_k)
            if not res:   # fallback: unfiltered hybrid for this sub-query
                res = self.hybrid_in(sq["text"], vec_of(sq["text"]), np.ones(len(self.chunks), bool), k=top_k)
            lists.append(res)
        return merge_ranked(lists, top_k, key=lambda i: self.ids[i])
