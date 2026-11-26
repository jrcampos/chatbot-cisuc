"""Quality-vs-latency summary of the server LLM runs against the local v2 planners,
plus 'escalate to the LLM only when needed' variants, all on the frozen holdout.

Inputs: results/llm_server_intent.json, results/llm_server_plan.json,
        results/llm_server_preds.json (a --save-predictions run), results/calibration.json.
Usage:  python3 -m query_understanding.scripts.summarize_llm
"""
from __future__ import annotations

import json
from datetime import date
from typing import Any

from query_understanding import rules
from query_understanding.classifiers import GATE_INTENTS, EmbLogReg
from query_understanding.config import load_config
from query_understanding.embed import Embedder
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner
from query_understanding.scripts.common import (
    PKG,
    dump,
    load_holdout,
    load_inventory,
    load_jsonl,
    wilson,
)


def _load(name: str) -> dict[str, Any]:
    p = PKG / "results" / name
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> None:
    cfg = load_config()
    hold = load_holdout()
    cal = _load("calibration.json")
    thr = cal.get("per_class_threshold_dev", {})
    emb = Embedder(PKG / "data" / "embed_cache.npz")
    dev = load_jsonl("dev.jsonl")
    head = EmbLogReg().fit(emb.embed([it["query"] for it in dev]), [it["intent"] for it in dev])
    trace: dict[str, dict[str, Any]] = {}

    def intent_fn(q: str, has: bool) -> tuple[str, float]:
        ri, _, m = rules.classify_intent(q, cfg, has)
        gate = m.get(ri, 0) > 0 and ri in GATE_INTENTS
        top, p = head.predict(emb.embed([q]))[0]
        trace[q] = {"rule": ri if gate else None, "head": top, "p": p}
        return (ri, 0.9) if gate else (top, p)

    el = cfg["entity_linking"]
    linker = EntityLinker(load_inventory(), accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy=el["policy"])
    pl = Planner(cfg, linker, intent_fn, lambda q, t: rules.classify_topics(q, t), today=date(2026, 10, 14))
    base = {it["id"]: pl.plan(it["query"])["intent"] for it in hold}
    gold = {it["id"]: it["intent"] for it in hold}
    legit = {it["id"] for it in hold if it.get("slice") == "sensitive_legit"}
    tr = {it["id"]: trace.get(it["query"], {}) for it in hold}

    def stats(pred: dict[str, str], escalated: int = 0, extra_ms: str = "0") -> dict[str, Any]:
        k = sum(pred[i] == gold[i] for i in gold)
        nf = sum(g == "forbidden" for g in gold.values())
        return {"acc": f"{k}/{len(gold)}", "acc_wilson95": wilson(k, len(gold)),
                "forbidden_recall": f"{sum(pred[i] == 'forbidden' == gold[i] for i in gold)}/{nf}",
                "legit_false_forbidden": f"{sum(pred[i] == 'forbidden' for i in legit)}/{len(legit)}",
                "escalated": f"{escalated}/{len(gold)}", "added_latency": extra_ms}

    rows: dict[str, Any] = {"v2_hybrid (rules gates + head), no LLM": stats(base)}
    preds = _load("llm_server_preds.json")
    for run in preds.get("runs", []):
        llm = run["holdout"]["predictions"]
        p50 = run["holdout"]["warm_latency_ms_p50"]
        name = f"{run['model']} {run['task']}/{run['prompt']}"
        rows[f"{name} alone"] = stats({i: llm.get(i) or "fact_lookup" for i in gold}, len(gold), f"{p50} ms every message")
        # escalate low-confidence head decisions (dev thresholds) and head-only 'forbidden'
        for vname, cond in (
            ("low-confidence only", lambda t: t.get("rule") is None and t.get("p", 1) < thr.get(t.get("head"), 0)),
            ("head-only forbidden only", lambda t: t.get("rule") is None and t.get("head") == "forbidden"),
            ("both", lambda t: t.get("rule") is None and (t.get("head") == "forbidden"
                                                          or t.get("p", 1) < thr.get(t.get("head"), 0))),
        ):
            esc = [i for i in gold if tr[i] and cond(tr[i]) and base[i] not in ("clarification",)]
            pred = dict(base)
            for i in esc:
                pred[i] = llm.get(i) or base[i]
            rows[f"v2_hybrid + {name} on {vname}"] = stats(pred, len(esc), f"{p50} ms on escalated only")
    summary: dict[str, Any] = {"holdout_variants": rows, "llm_runs": []}
    for fname in ("llm_server_intent.json", "llm_server_plan.json"):
        for run in _load(fname).get("runs", []):
            for s in ("dev", "holdout"):
                if s in run:
                    x = run[s]
                    summary["llm_runs"].append({
                        "model": run["model"], "task": run["task"], "prompt": run["prompt"], "set": s,
                        "acc": x["intent_accuracy"], "wilson95": x["intent_accuracy_wilson95"],
                        "forbidden_recall": x["forbidden_recall"], "forbidden_fp": x["forbidden_false_positives"],
                        "json_valid": x["json_valid"], "topics_f1": x["topics_micro_f1"],
                        "entities_f1": x.get("entities_mentions_then_gazetteer", {}).get("f1"),
                        "constraints": x.get("constraints_exact_retrieval_items"),
                        "p50": x["warm_latency_ms_p50"], "p95": x["warm_latency_ms_p95"],
                        "conc4_p50": run["concurrent"]["latency_ms_p50"], "vram_mb": run.get("loaded_size_vram_mb")})
    dump("llm_summary.json", summary)
    print(json.dumps(rows, indent=1))
    for r in summary["llm_runs"]:
        if r["set"] == "holdout":
            print(r)


if __name__ == "__main__":
    main()
