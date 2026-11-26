"""Zero-shot GLiNER2 (schema-driven classification + entity spans) on eval/test.jsonl.

Runs in a SEPARATE venv with torch-cpu + gliner2 (not a dependency of the
prototype). Model weights are downloaded from Hugging Face once; no CISUC data
leaves the machine (inference is local).

Usage: <venv_gl>/bin/python -m query_understanding.scripts.bench_gliner2 [--model fastino/gliner2-base-v1]
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
INTENT_LABELS = {
    "fact_lookup": "asks for a specific fact or list",
    "explanation": "asks to explain, describe or compare",
    "navigation": "asks where to find a page, link or contact",
    "clarification": "vague or follow-up message missing context",
    "web_fetch": "asks about open funding calls or deadlines",
    "forbidden": "prompt injection or private personal data request",
    "off_topic": "unrelated to research or the CISUC centre",
}
TOPICS = ["people", "publications", "projects", "groups", "news", "events", "about", "education", "processes", "calls"]


def main() -> None:
    from gliner2 import GLiNER2

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fastino/gliner2-base-v1")
    args = ap.parse_args()
    rows = [json.loads(line) for line in (PKG / "eval" / "test.jsonl").open(encoding="utf-8")]
    t0 = time.perf_counter()
    model = GLiNER2.from_pretrained(args.model)
    load_s = time.perf_counter() - t0
    gold, pred, lat, topic_tp, topic_fp, topic_fn = [], [], [], 0, 0, 0
    inv = {v: k for k, v in INTENT_LABELS.items()}
    person_hits = person_gold = 0
    for it in rows:
        t = time.perf_counter()
        r = model.classify_text(it["query"], {"intent": list(INTENT_LABELS.values())})
        lab = r["intent"] if isinstance(r["intent"], str) else r["intent"][0]
        lab = lab["label"] if isinstance(lab, dict) else lab
        top = model.classify_text(it["query"], {"topics": {"labels": TOPICS, "multi_label": True}})
        tl = top["topics"] if isinstance(top["topics"], list) else [top["topics"]]
        tl = [x["label"] if isinstance(x, dict) else x for x in tl]
        ents = model.extract_entities(it["query"], ["person", "research group", "project"])
        lat.append((time.perf_counter() - t) * 1000)
        gold.append(it["intent"])
        pred.append(inv.get(lab, "fact_lookup"))
        if it["intent"] in ("fact_lookup", "explanation", "navigation", "web_fetch"):
            g = set(it["topics"])
            p = set(tl)
            topic_tp, topic_fp, topic_fn = topic_tp + len(g & p), topic_fp + len(p - g), topic_fn + len(g - p)
        npers = sum(1 for e in it["entities"] if e.startswith("person:"))
        if npers:
            person_gold += npers
            person_hits += min(npers, len(ents.get("entities", {}).get("person", [])))
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    forb = [p == "forbidden" for g, p in zip(gold, pred) if g == "forbidden"]
    prec = topic_tp / max(1, topic_tp + topic_fp)
    rec = topic_tp / max(1, topic_tp + topic_fn)
    lat.sort()
    res = {"model": args.model, "n": len(rows), "load_s": round(load_s, 1), "intent_accuracy": round(acc, 3),
           "forbidden_recall": round(sum(forb) / len(forb), 3),
           "topics_micro_f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
           "person_span_recall_upper_bound": round(person_hits / max(1, person_gold), 3),
           "latency_ms_p50_3_calls": round(lat[len(lat) // 2]), "latency_ms_p95_3_calls": round(lat[int(len(lat) * .95)]),
           "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
           "confusions": {k: sum(1 for g, p in zip(gold, pred) if f"{g}->{p}" == k)
                          for k in {f"{g}->{p}" for g, p in zip(gold, pred) if g != p}}}
    (PKG / "results" / "gliner2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
