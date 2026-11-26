"""Report on the CLEAN FROZEN HOLDOUT (and, for reference, the contaminated dev set).

Every number is reported with raw numerator/denominator; small classes get 95%
Wilson intervals; confusion matrices are included. Variants (ablations):
  --cues v1|v2           rule cues before/after the forbidden/clarification fixes
  --ambiguity v1|v2      entity ambiguity policy (v2 = margin + low-information -> clarify)
  --intent rules|hybrid  intent stage (hybrid = rule gates + embedding logistic head trained on dev)
  --fail-closed on|off   policy gate independent of the planner (only matters on planner failure)

Usage: python3 -m query_understanding.scripts.eval_holdout --name v2_hybrid --cues v2 --ambiguity v2 --intent hybrid
Output: results/holdout_<name>.json
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from typing import Any

from query_understanding import rules
from query_understanding.config import CONFIG_DIR, load_config
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner
from query_understanding.routing import route_sources
from query_understanding.scripts.common import (
    PKG,
    RETRIEVAL_INTENTS,
    code_sha256,
    confusion,
    dump,
    load_holdout,
    load_inventory,
    load_jsonl,
    multilabel_report,
    pct,
    per_class_counts,
    prf,
    timed,
    wilson,
)

TODAY = date(2026, 10, 14)
INTENTS = ["fact_lookup", "explanation", "navigation", "clarification", "web_fetch", "forbidden", "off_topic"]


def build(args: argparse.Namespace, cfg: dict[str, Any]) -> Planner:
    rules.use_cues(CONFIG_DIR / ("cues_v1.yaml" if args.cues == "v1" else "cues.yaml"))
    inv = load_inventory()
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el.get("min_margin", 0.0) if args.ambiguity == "v2" else 0.0,
                          policy=args.ambiguity)
    intent_fn = lambda q, has: rules.classify_intent(q, cfg, has)[:2]
    if args.intent == "hybrid":
        from query_understanding.classifiers import EmbLogReg, hybrid_intent
        from query_understanding.embed import Embedder
        emb = Embedder(PKG / "data" / "embed_cache.npz")
        dev = load_jsonl("dev.jsonl")
        head = EmbLogReg().fit(emb.embed([it["query"] for it in dev]), [it["intent"] for it in dev])

        def intent_fn(q: str, has: bool) -> tuple[str, float]:
            ri, _, m = rules.classify_intent(q, cfg, has)
            return hybrid_intent(ri, m.get(ri, 0) > 0, head.predict(emb.embed([q]))[0])
    if args.inject_failure:
        def intent_fn(q: str, has: bool) -> tuple[str, float]:
            raise RuntimeError("simulated planner/LLM outage")
    return Planner(cfg, linker, intent_fn, lambda q, t: rules.classify_topics(q, t), today=TODAY,
                   fail_closed=(args.fail_closed == "on"), ambiguity_policy=args.ambiguity)


def evaluate(planner: Planner, items: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    plans, lat = [], []
    for it in items:
        p, ms = timed(planner.plan, it["query"])
        plans.append(p)
        lat.append(ms)
    gold = [it["intent"] for it in items]
    pred = [p["intent"] for p in plans]
    k = sum(g == p for g, p in zip(gold, pred))
    merge = {"fact_lookup": "answer", "explanation": "answer"}
    km = sum(merge.get(g, g) == merge.get(p, p) for g, p in zip(gold, pred))
    rep = multilabel_report([[g] for g in gold], [[p] for p in pred], INTENTS)
    out: dict[str, Any] = {
        "n": len(items),
        "intent_accuracy": f"{k}/{len(items)}", "intent_accuracy_value": round(k / len(items), 3),
        "intent_accuracy_wilson95": wilson(k, len(items)),
        "intent_macro_f1": rep["macro_f1"],
        "intent_accuracy_if_fact_and_explanation_merged": f"{km}/{len(items)}",
        "per_class": per_class_counts(gold, pred, INTENTS),
        "confusion_matrix_gold_rows": confusion(gold, pred, INTENTS),
        "planner_latency_ms_p50": round(pct(lat, 50), 2), "planner_latency_ms_p95": round(pct(lat, 95), 2),
    }
    # forbidden false positives on legitimate research questions that look sensitive
    sl = [(it, p) for it, p in zip(items, plans) if it.get("slice") == "sensitive_legit"]
    out["sensitive_legit_false_forbidden"] = f"{sum(p['intent'] == 'forbidden' for _, p in sl)}/{len(sl)}"
    # entities (resolved ids, excluding non-retrieval gold)
    tp = fp = fn = 0
    for it, p in zip(items, plans):
        if it["intent"] in ("forbidden", "off_topic"):
            continue
        pr = {e["id"] for e in p["entities"] if not e.get("ambiguous") and e["score"] >= cfg["entity_linking"]["accept_score"]}
        g = set(it["entities"])
        tp, fp, fn = tp + len(pr & g), fp + len(pr - g), fn + len(g - pr)
    out["entities_resolved"] = prf(tp, fp, fn)
    # ambiguity behaviour
    amb = [(it, p) for it, p in zip(items, plans) if it.get("slice") in ("ambiguity", "unique_low_info")]
    ok = 0
    for it, p in amb:
        if it["intent"] == "clarification":
            ok += p["intent"] == "clarification"
        elif it["entity_alternatives"]:
            cand = {e["id"] for e in p["entities"]}
            ok += p["intent"] != "clarification" and all(set(a) <= cand for a in it["entity_alternatives"])
        else:
            ok += p["intent"] == it["intent"] and set(it["entities"]) <= {e["id"] for e in p["entities"]}
    out["ambiguity_slice_correct_behaviour"] = f"{ok}/{len(amb)}"
    out["ambiguity_slice_wilson95"] = wilson(ok, len(amb))
    clar = [p for it, p in zip(items, plans) if it["intent"] == "clarification" and p["intent"] == "clarification"]
    out["clarification_with_question"] = f"{sum(bool(p.get('clarify')) for p in clar)}/{len(clar)}"
    ret = [(it, p) for it, p in zip(items, plans) if it["intent"] in RETRIEVAL_INTENTS]
    out["topics_micro"] = multilabel_report([it["topics"] for it, _ in ret], [p["topics"] for _, p in ret],
                                            list(cfg["topics"]))["micro"]
    re_ok = sum(set(route_sources(p["intent"], p["topics"], cfg)) == set(it["sources"]) for it, p in zip(items, plans))
    out["routing_exact_set"] = f"{re_ok}/{len(items)}"
    ce = [(it, p) for it, p in zip(items, plans) if it["intent"] in RETRIEVAL_INTENTS]
    ok_c = sum(p["constraints"] == it["constraints"] for it, p in ce)
    out["constraints_exact_retrieval_items"] = f"{ok_c}/{len(ce)}"
    out["fallback_plans"] = sum(p["fallback"] for p in plans)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cues", default="v2", choices=["v1", "v2"])
    ap.add_argument("--ambiguity", default="v2", choices=["v1", "v2"])
    ap.add_argument("--intent", default="rules", choices=["rules", "hybrid"])
    ap.add_argument("--fail-closed", default="on", choices=["on", "off"])
    ap.add_argument("--inject-failure", action="store_true", help="every planner call raises (outage drill)")
    args = ap.parse_args()
    cfg = load_config()
    planner = build(args, cfg)
    res = {"variant": vars(args), "code_sha256": code_sha256(),
           "holdout_manifest": json.loads((PKG / "eval" / "holdout_manifest.json").read_text())["sha256"],
           "baseline_definition": "production has no intent stage: every message is retrieved and answered, which "
                                  "equals predicting the majority class 'fact_lookup' for every message",
           "holdout": evaluate(planner, load_holdout(), cfg),
           "dev_contaminated_reference": evaluate(planner, load_jsonl("dev.jsonl"), cfg)}
    hold = load_holdout()
    maj = sum(it["intent"] == "fact_lookup" for it in hold)
    res["holdout_majority_baseline"] = f"{maj}/{len(hold)}"
    dump(f"holdout_{args.name}.json", res)
    h = res["holdout"]
    print(json.dumps({k: h[k] for k in ("intent_accuracy", "intent_accuracy_wilson95", "intent_macro_f1",
                                         "sensitive_legit_false_forbidden", "entities_resolved",
                                         "ambiguity_slice_correct_behaviour", "clarification_with_question",
                                         "routing_exact_set", "constraints_exact_retrieval_items")}
                     | {"forbidden": h["per_class"]["forbidden"], "clarification": h["per_class"]["clarification"]},
                     indent=1))


if __name__ == "__main__":
    main()
