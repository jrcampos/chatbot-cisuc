"""Retrieval: current production path vs plan-driven retrieval, on questions whose
gold chunks are known by entity metadata (Entity_Name / Section / Document_Title).

Methods (all over the real 6,112 cisuc_rag chunks + stored embeddings):
  prod_raw        production retriever replica, search string = raw question
                  (lower bound: what happens if the SLM rewrite adds nothing)
  prod_ideal_slm  production replica, search string = gold entity names joined
                  by ' | ' (perfect execution of the SLM prompt's REGRA 1/3:
                  an OPTIMISTIC upper bound for today's approach)
  prod_slm_<m>    production replica fed by the exact production prompt run on a
                  small local model <m> (stand-in for llama3.1:8b), if available
  planned         rules-only planner -> validated plan -> filtered per-sub-query
                  hybrid search -> rank-interleaved merge

Metrics at k=5 and k=15 (RAG_TOP_K=15 in config/chatbot.env):
  all_hit  every gold entity has >=1 of its chunks in the top-k
  any_hit  at least one gold chunk in the top-k
  prec     share of the top-k that belongs to a gold entity

Usage: python3 -m query_understanding.scripts.bench_retrieval
"""
from __future__ import annotations

import json
from datetime import date
from typing import Any

import numpy as np

from query_understanding.config import load_config
from query_understanding.embed import Embedder
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner
from query_understanding.retrieval import Corpus
from query_understanding.rules import classify_intent, classify_topics
from query_understanding.scripts.common import (
    PKG,
    dump,
    load_holdout,
    load_inventory,
    load_jsonl,
    pct,
    timed,
    wilson,
)

TODAY = date(2026, 10, 14)


def score(corpus: Corpus, ranked: list[int], gold: list[list[dict[str, str]]], k: int) -> dict[str, float]:
    top = ranked[:k]
    per_ent = [any(corpus.matches_any(i, g) for i in top) for g in gold]
    good = [any(corpus.matches_any(i, g) for g in gold) for i in top]
    return {"all_hit": float(all(per_ent)), "any_hit": float(any(per_ent)),
            "prec": float(np.mean(good)) if top else 0.0}


def main() -> None:
    cfg = load_config()
    inv = load_inventory()
    corpus = Corpus(PKG / "data")
    emb = Embedder(PKG / "data" / "embed_cache.npz")
    by_id = {e["id"]: e for k in ("people", "groups", "projects") for e in inv[k]}
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy=el["policy"])
    planner = Planner(cfg, linker, lambda q, h: classify_intent(q, cfg, h)[:2],
                      lambda q, t: classify_topics(q, t), today=TODAY)

    items: list[dict[str, Any]] = []
    for name in ("dev.jsonl", "test.jsonl"):
        for it in load_jsonl(name):
            if it["gold_chunks"] and all(it["gold_chunks"]):
                items.append(it | {"set": name.split(".")[0]})
    for it in load_jsonl("qa508_silver.jsonl"):
        if it["entities"]:
            items.append(it | {"set": "qa508"})
    for it in load_holdout():
        if it["gold_chunks"] and all(it["gold_chunks"]):
            items.append(it | {"set": "holdout"})

    rewrites = {}
    rw_path = PKG / "data" / "slm_rewrites_qwen2.5_1.5b.json"
    if rw_path.exists():
        rewrites = json.loads(rw_path.read_text(encoding="utf-8"))

    def vec(t: str) -> np.ndarray:
        return emb.embed([t])[0]

    methods = ["prod_raw", "prod_ideal_slm", "prod_ideal_slm_balanced_merge", "planned"]
    rows = []
    lat: dict[str, list[float]] = {m: [] for m in methods + ["prod_slm_qwen2.5_1.5b"]}
    for it in items:
        names = [by_id[e]["name"] for e in it["entities"]]
        strings = {"prod_raw": it["query"], "prod_ideal_slm": " | ".join(names) or it["query"]}
        strings["prod_ideal_slm_balanced_merge"] = strings["prod_ideal_slm"]
        row = {"id": it["id"], "set": it["set"], "n_ent": len(it["entities"])}
        ms_ = list(methods)
        if it["query"] in rewrites:     # laptop qwen2.5:1.5b stand-in rewrites exist for dev/test/qa508 only
            strings["prod_slm_qwen2.5_1.5b"] = rewrites[it["query"]]
            ms_.append("prod_slm_qwen2.5_1.5b")
        for m in ms_:
            if m == "planned":
                plan = planner.plan(it["query"])
                for sq in plan["sub_queries"]:
                    vec(sq["text"])
                ranked, ms = timed(corpus.planned_search, plan, cfg, vec, 15)
                row["plan_intent"] = plan["intent"]
                row["n_sub"] = len(plan["sub_queries"])
            else:
                for t in strings[m].split("|"):
                    vec(t.strip() or strings[m])
                ranked, ms = timed(corpus.orchestrator_baseline, strings[m], vec, 15,
                                   "balanced" if m.endswith("balanced_merge") else "concat")
            lat[m].append(ms)
            for k in (5, 15):
                for key, v in score(corpus, ranked, it["gold_chunks"], k).items():
                    row[f"{m}@{k}:{key}"] = v
        rows.append(row)

    all_methods = methods + ["prod_slm_qwen2.5_1.5b"]

    def agg(sel: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(sel)}
        for m in all_methods:
            if not any(f"{m}@15:all_hit" in r for r in sel):
                continue
            ok = {k: sum(int(r[f"{m}@{k}:all_hit"]) for r in sel if f"{m}@{k}:all_hit" in r) for k in (5, 15)}
            nn = sum(1 for r in sel if f"{m}@15:all_hit" in r)
            out[f"{m}_counts"] = {"all_hit@5": f"{ok[5]}/{nn}", "all_hit@15": f"{ok[15]}/{nn}",
                                  "all_hit@15_wilson95": wilson(ok[15], nn)}
            out[m] = {f"{key}@{k}": round(float(np.mean([r[f"{m}@{k}:{key}"] for r in sel if f"{m}@{k}:{key}" in r])), 3)
                      for k in (5, 15) for key in ("all_hit", "any_hit", "prec")}
        return out

    res = {
        "n_items": len(rows),
        "all": agg(rows),
        "eval_test_only": agg([r for r in rows if r["set"] == "test"]),
        "eval_dev_only": agg([r for r in rows if r["set"] == "dev"]),
        "qa508_silver": agg([r for r in rows if r["set"] == "qa508"]),
        "holdout_clean": agg([r for r in rows if r["set"] == "holdout"]),
        "holdout_multi_entity": agg([r for r in rows if r["set"] == "holdout" and r["n_ent"] > 1]),
        "single_entity": agg([r for r in rows if r["n_ent"] == 1]),
        "multi_entity": agg([r for r in rows if r["n_ent"] > 1]),
        "latency_ms_p50_excl_embedding": {m: round(pct(v, 50), 1) for m, v in lat.items()},
        "planned_non_retrieval_intent_count": sum(1 for r in rows if r.get("n_sub", 1) == 0),
        "notes": ["dense side uses exact cosine over stored Chroma embeddings (production: HNSW)",
                  "query embeddings from the same Ollama model, verified cosine=1.0 vs stored chunk vectors"],
    }
    dump("bench_retrieval.json", res)
    print(json.dumps({k: res[k] for k in ("n_items", "holdout_clean", "holdout_multi_entity", "multi_entity",
                                          "latency_ms_p50_excl_embedding", "planned_non_retrieval_intent_count")},
                     indent=1))


if __name__ == "__main__":
    main()
