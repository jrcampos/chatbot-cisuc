"""Retrieval-level comparison on the 508 reference QA questions (no generation, runs locally).

Context recall = share of the rule-extracted reference facts (qa_metrics.extract_facts) found in
the 15 retrieved chunks. Variants:
  A        today's production path (cached SLM rewrites + concat/truncate merge; results/qa_eval)
  B        the plan-driven path as evaluated in the earlier A/B (cached plan.jsonl)
  C_<tag>  the CURRENT planner (rules path) re-planned and retrieved now on the real Chroma, with
           optional config overrides (e.g. --no-safety-net) to isolate each fix
  S_<model> the single-call planner replaying cached extractions from bench_single_call (qa508)

Needs: the qu-chroma container on :8010 (docker run --rm -d --name qu-chroma -p 127.0.0.1:8010:8000
cisuc-chromadb:local) and the local embedder. Writes results/qa_eval/retrieval_variants.json and
results/raw/qa_variants/<variant>.jsonl (chunk ids, for the generation re-run).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date
from typing import Any

import numpy as np

from query_understanding.config import load_config
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner
from query_understanding.qa_metrics import (
    bootstrap_paired,
    coverage,
    extract_facts,
    win_tie_loss,
)
from query_understanding.rules import classify_intent, classify_topics
from query_understanding.scripts.common import PKG, load_inventory
from query_understanding.scripts.qa_answer_eval import (
    OUT,
    RealRetriever,
    _load_cache,
    load_qa,
)

RAW = PKG / "results" / "raw" / "qa_variants"
LOSSES_EARLIER = ["qa293", "qa304", "qa331", "qa345", "qa348", "qa409", "qa440", "qa310", "qa353", "qa153",
                  "qa427", "qa500", "qa097", "qa415", "qa147", "qa004", "qa108", "qa121", "qa288", "qa075",
                  "qa312", "qa163", "qa257", "qa387", "qa439", "qa088", "qa132", "qa161", "qa400", "qa403", "qa246"]


def rules_planner(cfg: dict[str, Any]) -> Planner:
    el = cfg["entity_linking"]
    linker = EntityLinker(load_inventory(), accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy=el["policy"], registry=cfg["entity_types"])
    return Planner(cfg, linker, lambda q, h: classify_intent(q, cfg, h)[:2],
                   lambda q, t: classify_topics(q, t, cfg=cfg), today=date(2026, 10, 14))


def single_call_planner(cfg: dict[str, Any], model: str, qa: list[dict[str, Any]]):
    from query_understanding.scripts.bench_single_call import (
        Replay,
        _Cache,
        _NoCache,
        cache_path,
        prompt_tag,
    )
    from query_understanding.single_call import SingleCallPlanner
    tag = os.environ.get("QU_PROMPT_TAG") or prompt_tag(cfg)
    rows = _Cache(cache_path(model, "qa508", tag)).rows
    from query_understanding.text import sanitize_query
    silver = {sanitize_query(json.loads(x)["query"]): json.loads(x)["id"]
              for x in (PKG / "eval" / "qa508_silver.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
    inv = load_inventory()
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy=el["policy"], registry=cfg["entity_types"])
    pl = SingleCallPlanner(cfg, linker, inv, Replay(model, rows, silver), today=date(2026, 10, 14))
    pl._cache = _NoCache()
    return pl


def run_variant(name: str, plan_fn, qa: list[dict[str, Any]], ret: RealRetriever, cfg: dict[str, Any]) -> dict[str, Any]:
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    with (RAW / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
        for q in qa:
            plan = plan_fn(q["question"])
            ids = ret.plan_path(plan, cfg) if plan["sub_queries"] else []
            row = {"key": q["id"], "intent": plan["intent"], "chunk_ids": [ret.corpus.ids[i] for i in ids],
                   "mode": plan.get("extractor", {}).get("mode", "rules"),
                   "sub_queries": [f"{s['source']}{s['filters']}" for s in plan["sub_queries"]]}
            out[q["id"]] = row
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def recall_table(qa: list[dict[str, Any]], variants: dict[str, dict[str, Any]], ret: RealRetriever) -> dict[str, Any]:
    text_of = dict(zip(ret.corpus.ids, ret.corpus.texts))
    facts = {q["id"]: extract_facts(q["ground_truth"]) for q in qa}
    rec: dict[str, dict[str, float]] = {}
    for v, rows in variants.items():
        rec[v] = {}
        for q in qa:
            r = rows.get(q["id"])
            if r is None:
                continue
            rec[v][q["id"]] = coverage(facts[q["id"]], "\n\n".join(text_of[c] for c in r["chunk_ids"]))["all"]
    rep: dict[str, Any] = {"n": len(qa), "variants": {}}
    for v in variants:
        ids = [q["id"] for q in qa if q["id"] in rec[v] and q["id"] in rec["A"]]
        a = [rec["A"][i] for i in ids]
        b = [rec[v][i] for i in ids]
        vr = {"n": len(ids), "context_recall_mean": round(float(np.mean(b)), 3),
              "non_retrieval_plans": sum(1 for i in ids if not variants[v][i]["chunk_ids"])}
        if v != "A":
            vr["vs_A"] = {"wtl": win_tie_loss(a, b), "bootstrap": bootstrap_paired(a, b)}
            if "B" in rec and v != "B":
                common = [i for i in ids if i in rec["B"]]
                vr["vs_B"] = {"wtl": win_tie_loss([rec["B"][i] for i in common], [rec[v][i] for i in common]),
                              "bootstrap": bootstrap_paired([rec["B"][i] for i in common], [rec[v][i] for i in common])}
            vr["earlier_31_losses_recall"] = {i: round(rec[v].get(i, 0.0), 2) for i in LOSSES_EARLIER}
            vr["earlier_31_losses_mean"] = round(float(np.mean([rec[v].get(i, 0.0) for i in LOSSES_EARLIER])), 3)
        rep["variants"][v] = vr
    rep["A_earlier_31_losses_mean"] = round(float(np.mean([rec["A"].get(i, 0.0) for i in LOSSES_EARLIER])), 3)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--single-call", default="", help="comma-separated models with cached qa508 extractions")
    args = ap.parse_args()
    qa = load_qa()
    ret = RealRetriever(args.port)
    variants: dict[str, dict[str, Any]] = {"A": _load_cache("rewrite.jsonl"), "B": _load_cache("plan.jsonl")}
    base = load_config()
    no_net = load_config()
    no_net["safety_net"] = None
    variants["C_fixes_no_safety_net"] = run_variant("C_fixes_no_safety_net", rules_planner(no_net).plan, qa, ret, no_net)
    variants["C_current"] = run_variant("C_current", rules_planner(base).plan, qa, ret, base)
    for m in [x for x in args.single_call.split(",") if x]:
        pl = single_call_planner(base, m, qa)
        variants[f"S_{m}"] = run_variant(f"S_{m.replace(':', '-')}", pl.plan, qa, ret, base)
    rep = recall_table(qa, variants, ret)
    (OUT / "retrieval_variants.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for v, r in rep["variants"].items():
        print(v, r["context_recall_mean"], r.get("vs_A", {}).get("wtl"), r.get("vs_B", {}).get("wtl"),
              r.get("earlier_31_losses_mean"), "non-retrieval", r["non_retrieval_plans"])
    print("A on the earlier 31 losses:", rep["A_earlier_31_losses_mean"])


if __name__ == "__main__":
    main()
