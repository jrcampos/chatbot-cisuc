"""ONE command to adopt a config/data change (new intent, topic, source, entity type,
constraint field, language, or simply more data in the DB):

  1. validate the whole config (clear error on any inconsistency)
  2. rebuild the gazetteer from the indexed chunks (+ staleness manifest)
  3. retrain the embedding heads on dev + any extra labelled examples (eval/extra/*.jsonl)
  4. evaluate on the frozen holdout (+ cross-validation on the extra examples, for
     classes the holdout does not cover) and print per-class metrics
  5. REFUSE to promote (exit 1) if any existing class regresses beyond --tolerance
     versus the stored baseline; otherwise promote heads/inventory (and with
     --accept-baseline, store the new metrics as the baseline)

  python3 -m query_understanding.scripts.extend                       # after editing YAML / adding examples
  python3 -m query_understanding.scripts.extend --embedder hash       # offline dry run (no Ollama)

Extra examples: JSONL lines {"query": "...", "intent": "...", "topics": [...]} in eval/extra/.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from query_understanding.classifiers import (
    EmbLogReg,
    EmbMultiLabel,
    hybrid_intent,
    save_heads,
)
from query_understanding.config import ConfigError, load_config, rule_gate_intents
from query_understanding.gazetteer import build_from_chunks, check_inventory, save
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner
from query_understanding.rules import classify_intent, classify_topics
from query_understanding.scripts.common import PKG, per_class_counts

TODAY = date(2026, 10, 14)


def _jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _recall(pc: dict[str, Any]) -> float:
    k, n = pc["recall"].split("/")
    return int(k) / int(n) if int(n) else float("nan")


def run(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}")
        return 2
    print(f"config ok: {len(cfg['intents'])} intents, {len(cfg['topics'])} topics, {len(cfg['sources'])} sources, "
          f"{len(cfg['entity_types'])} entity types, {len(cfg['constraint_fields'])} constraint fields, "
          f"languages {list(cfg['languages'])}")
    chunks = json.loads(Path(args.chunks).read_text(encoding="utf-8"))
    inv = build_from_chunks(chunks, cfg)
    assert not check_inventory(inv, [c["metadata"] for c in chunks], registry=cfg["entity_types"])
    print("gazetteer:", inv["manifest"]["counts"])

    train = _jsonl(Path(args.train))
    extra: list[dict[str, Any]] = []
    for p in sorted(Path(args.extra_dir).glob("*.jsonl")) if Path(args.extra_dir).exists() else []:
        extra += _jsonl(p)
    for it in train + extra:
        if it["intent"] not in cfg["intents"]:
            print(f"LABEL ERROR: intent {it['intent']!r} is not in the config ({it['query'][:60]})")
            return 2
        bad = [t for t in it.get("topics", []) if t not in cfg["topics"]]
        if bad:
            print(f"LABEL ERROR: topics {bad} are not in the config ({it['query'][:60]})")
            return 2
    if args.embedder == "hash":
        from query_understanding.embed import HashEmbedder
        emb: Any = HashEmbedder()
    else:
        from query_understanding.embed import Embedder
        emb = Embedder(PKG / "data" / "embed_cache.npz")
    data = train + extra
    X = emb.embed([it["query"] for it in data])
    head = EmbLogReg().fit(X, [it["intent"] for it in data])
    topic_head = EmbMultiLabel(list(cfg["topics"])).fit(X, [it.get("topics", []) for it in data])

    gates = rule_gate_intents(cfg)
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy=el["policy"], registry=cfg["entity_types"])

    def intent_fn(q: str, has: bool) -> tuple[str, float]:
        ri, _, m = classify_intent(q, cfg, has)
        return hybrid_intent(ri, m.get(ri, 0) > 0, head.predict(emb.embed([q]))[0], gates=gates)

    planner = Planner(cfg, linker, intent_fn, lambda q, t: classify_topics(q, t, cfg=cfg), today=TODAY)
    evalset = _jsonl(Path(args.eval_file))
    gold = [it["intent"] for it in evalset]
    pred = [planner.plan(it["query"])["intent"] for it in evalset]
    labels = list(cfg["intents"])
    per = per_class_counts(gold, pred, labels)
    acc = sum(g == p for g, p in zip(gold, pred))
    report: dict[str, Any] = {"eval_file": str(args.eval_file), "accuracy": f"{acc}/{len(gold)}", "per_class": per}
    # classes the eval set does not cover: 5-fold CV on the extra examples (head only)
    new_classes = sorted({it["intent"] for it in extra} - set(gold))
    if new_classes and len(extra) >= 10:
        y = [it["intent"] for it in extra]
        Xe = emb.embed([it["query"] for it in extra])
        n_splits = max(2, min(5, min(y.count(c) for c in set(y))))
        cv_pred = [""] * len(extra)
        for tr, va in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0).split(Xe, y):
            h = EmbLogReg(C=head.C).fit(np.vstack([X[: len(train)], Xe[tr]]),
                                        [it["intent"] for it in train] + [y[i] for i in tr])
            for i, (p, _) in zip(va, h.predict(Xe[va])):
                cv_pred[i] = p
        report["new_classes_cv_on_extra_examples"] = per_class_counts(y, cv_pred, new_classes)
    print(f"accuracy {report['accuracy']}")
    for c, v in per.items():
        if v["support"] or v["false_positives"]:
            print(f"  {c:15s} recall {v['recall']:>7s}  precision {v['precision']:>7s}  FP {v['false_positives']}")
    for c, v in report.get("new_classes_cv_on_extra_examples", {}).items():
        print(f"  NEW {c:11s} recall {v['recall']:>7s}  precision {v['precision']:>7s}  (CV on extra examples)")

    baseline_p = Path(args.baseline)
    regressions = []
    if baseline_p.exists():
        base = json.loads(baseline_p.read_text())["per_class"]
        for c, v in base.items():
            if c in per and v["support"] >= args.min_support:
                drop = _recall(v) - _recall(per[c])
                if drop > args.tolerance:
                    regressions.append(f"{c}: recall {v['recall']} -> {per[c]['recall']} (drop {drop:.2f})")
    report["regressions"] = regressions
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "extend_report.json").write_text(json.dumps(report, indent=1))
    if regressions:
        print("REFUSED: existing classes regressed beyond tolerance:\n  " + "\n  ".join(regressions))
        return 1
    save(inv, out / "inventory.json")
    save_heads(out / "heads.npz", head, topic_head, {"config_dir": cfg["_dir"], "n_train": len(data)})
    if args.accept_baseline or not baseline_p.exists():
        baseline_p.write_text(json.dumps({"per_class": per, "accuracy": report["accuracy"]}, indent=1))
    print(f"PROMOTED: heads + inventory written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config directory (default: query_understanding/config)")
    ap.add_argument("--chunks", default=str(PKG / "data" / "chunks.json"))
    ap.add_argument("--train", default=str(PKG / "eval" / "dev.jsonl"))
    ap.add_argument("--extra-dir", default=str(PKG / "eval" / "extra"))
    ap.add_argument("--eval-file", default=str(PKG / "eval" / "holdout.jsonl"))
    ap.add_argument("--baseline", default=str(PKG / "results" / "baseline_per_class.json"))
    ap.add_argument("--out-dir", default=str(PKG / "data" / "promoted"))
    ap.add_argument("--embedder", choices=["ollama", "hash"], default="ollama")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--accept-baseline", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
