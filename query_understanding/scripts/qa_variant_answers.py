"""Answer-level re-measurement of a retrieval variant on the 508 QA questions (CISUC server).

For every question of a variant produced by qa_retrieval_variants.py: if its 15 chunk ids are
exactly path B's, B's cached answer is reused (same prompt, same model, same seed); otherwise the
answer is generated with the production chat model and prompt (qa_answer_eval.generate, <= 2
concurrent, cached + resumable). Then reference-fact coverage is compared with A and B
(paired win/tie/loss, bootstrap CI). Writes results/qa_eval/variant_<name>.json.

Usage (VPN): set -a; . secrets/chatbot-common.env; set +a
             python3 -m query_understanding.scripts.qa_variant_answers --variant C_current --workers 2
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from query_understanding.qa_metrics import (
    bootstrap_paired,
    coverage,
    extract_facts,
    is_abstention,
    win_tie_loss,
)
from query_understanding.retrieval import Corpus
from query_understanding.scripts.bench_single_call import guard
from query_understanding.scripts.common import PKG
from query_understanding.scripts.qa_answer_eval import (
    OUT,
    _load_cache,
    generate,
    load_qa,
)
from query_understanding.scripts.qa_retrieval_variants import LOSSES_EARLIER, RAW


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="C_current")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    if args.workers > 2:
        raise SystemExit("shared server: at most 2 concurrent requests")
    qa = {q["id"]: q for q in load_qa()}
    var = {json.loads(x)["key"]: json.loads(x) for x in (RAW / f"{args.variant}.jsonl").read_text().splitlines() if x}
    plans, answers = _load_cache("plan.jsonl"), _load_cache("answers.jsonl")
    corpus = Corpus(PKG / "data")
    text_of = dict(zip(corpus.ids, corpus.texts))
    cache_path = RAW / f"{args.variant}_answers.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        done = {json.loads(x)["key"]: json.loads(x) for x in cache_path.read_text().splitlines() if x}
    todo = []
    for qid, row in var.items():
        if qid in done:
            continue
        b = answers.get(f"B|{qid}")
        if b is not None and plans.get(qid, {}).get("chunk_ids") == row["chunk_ids"]:
            done[qid] = {"key": qid, "answer": b["answer"], "reused_B": True}
        elif row["chunk_ids"]:
            todo.append(qid)
    if not args.score_only and todo:
        def run(qid: str) -> dict[str, Any]:
            g = generate(qa[qid]["question"], [text_of[c] for c in var[qid]["chunk_ids"]])
            out = {"key": qid, "answer": g["answer"], "reused_B": False, "gen_ms": g["gen_ms"]}
            line = json.dumps(out, ensure_ascii=False)
            guard(line)
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return out
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(run, todo):
                done[r["key"]] = r
    ids = [q for q in qa if q in done and f"A|{q}" in answers and f"B|{q}" in answers]
    cov = {p: [] for p in ("A", "B", "V")}
    for q in ids:
        facts = extract_facts(qa[q]["ground_truth"])
        cov["A"].append(coverage(facts, answers[f"A|{q}"]["answer"])["all"])
        cov["B"].append(coverage(facts, answers[f"B|{q}"]["answer"])["all"])
        cov["V"].append(coverage(facts, done[q]["answer"])["all"])
    rep = {"variant": args.variant, "n_scored": len(ids), "n_generated_new": sum(not done[q].get("reused_B") for q in ids),
           "missing": len(var) - len(ids),
           "coverage_mean": {k: round(float(np.mean(v)), 3) for k, v in cov.items() if v},
           "abstain": {"V": sum(is_abstention(done[q]["answer"]) for q in ids)},
           "V_vs_A": {"wtl": win_tie_loss(cov["A"], cov["V"]), "bootstrap": bootstrap_paired(cov["A"], cov["V"])},
           "V_vs_B": {"wtl": win_tie_loss(cov["B"], cov["V"]), "bootstrap": bootstrap_paired(cov["B"], cov["V"])},
           "earlier_31_losses": {"A": round(float(np.mean([cov["A"][ids.index(q)] for q in LOSSES_EARLIER if q in ids])), 3),
                                 "B": round(float(np.mean([cov["B"][ids.index(q)] for q in LOSSES_EARLIER if q in ids])), 3),
                                 "V": round(float(np.mean([cov["V"][ids.index(q)] for q in LOSSES_EARLIER if q in ids])), 3)}
           if ids else {}}
    text = json.dumps(rep, indent=1, ensure_ascii=False)
    guard(text)
    (OUT / f"variant_{args.variant}.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
