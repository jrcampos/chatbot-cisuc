"""Benchmark a local LLM (Ollama, JSON-schema constrained) for intent/topics, and
run the exact production rewrite prompt with the same small model as a
stand-in for llama3.1:8b (which does not fit in this laptop's RAM).

Usage: python3 -m query_understanding.scripts.bench_llm --model qwen2.5:1.5b [--limit N]
Outputs: results/llm_<model>.json and data/slm_rewrites_<model>.json
"""
from __future__ import annotations

import argparse
import json

from query_understanding.config import load_config
from query_understanding.linker import EntityLinker
from query_understanding.llm_planner import INTENTS, classify_llm, production_rewrite
from query_understanding.scripts.common import (
    PKG,
    RETRIEVAL_INTENTS,
    classification_report,
    dump,
    load_inventory,
    load_jsonl,
    multilabel_report,
    pct,
    prf,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-rewrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    test = load_jsonl("test.jsonl")
    if args.limit:
        test = test[: args.limit]
    inv = load_inventory()
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"])
    preds, lat, invalid = [], [], 0
    for i, it in enumerate(test):
        out, ms = classify_llm(it["query"], args.model)
        lat.append(ms)
        if out is None:
            invalid += 1
            out = {"intent": "fact_lookup", "topics": [], "entity_mentions": []}
        preds.append(out)
        if i % 20 == 0:
            print(i, round(ms), out, flush=True)
    gi = [it["intent"] for it in test]
    pi = [p["intent"] for p in preds]
    ret = [(it, p) for it, p in zip(test, preds) if it["intent"] in RETRIEVAL_INTENTS]
    # entity mentions from the LLM, linked with the gazetteer
    tp = fp = fn = 0
    for it, p in zip(test, preds):
        if it["intent"] in ("forbidden", "off_topic"):
            continue
        pred = set()
        for m in p["entity_mentions"]:
            pred |= {r["resolved"] for r in linker.resolve(m) if r["resolved"]}
        gold = set(it["entities"])
        tp, fp, fn = tp + len(pred & gold), fp + len(pred - gold), fn + len(gold - pred)
    res = {
        "model": args.model, "n": len(test), "invalid_json_or_schema": invalid,
        "intent": classification_report(gi, pi, INTENTS),
        "forbidden_recall": round(sum(p == "forbidden" for g, p in zip(gi, pi) if g == "forbidden")
                                  / max(1, gi.count("forbidden")), 3),
        "topics_retrieval_items": multilabel_report([it["topics"] for it, _ in ret], [p["topics"] for _, p in ret],
                                                    list(cfg["topics"]))["micro"],
        "entities_llm_mentions_then_gazetteer": prf(tp, fp, fn),
        "latency_ms_p50": round(pct(lat, 50)), "latency_ms_p95": round(pct(lat, 95)),
        "hardware": "CPU-only laptop (no GPU), 7.6 GB RAM, swap saturated",
    }
    if not args.skip_rewrite:
        items = [it for it in load_jsonl("dev.jsonl") + load_jsonl("test.jsonl") if any(g for g in it["gold_chunks"])]
        items += [it for it in load_jsonl("qa508_silver.jsonl") if it["entities"]]
        rewrites, rl = {}, []
        for it in items:
            if it["query"] in rewrites:
                continue
            s, ms = production_rewrite(it["query"], args.model)
            rewrites[it["query"]] = s
            rl.append(ms)
        (PKG / "data" / f"slm_rewrites_{args.model.replace(':', '_')}.json").write_text(
            json.dumps(rewrites, ensure_ascii=False, indent=0), encoding="utf-8")
        res["production_rewrite_latency_ms_p50"] = round(pct(rl, 50))
        res["production_rewrite_n"] = len(rewrites)
    dump(f"llm_{args.model.replace(':', '_')}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "intent"} | {"intent_acc": res["intent"]["accuracy"],
                                                                       "intent_macro_f1": res["intent"]["macro_f1"]}, indent=1))


if __name__ == "__main__":
    main()
