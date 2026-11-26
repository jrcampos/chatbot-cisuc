"""Answer-level evaluation on the frozen holdout.

  offline (runs anywhere):  python3 -m query_understanding.scripts.run_answer_eval --generator stub
  real path (needs the CISUC server; NOT RUN from the laptop):
      set -a; . secrets/chatbot-common.env; set +a
      python3 -m query_understanding.scripts.run_answer_eval --generator ollama --model gemma4:31b

The stub run only proves the harness and measures the retrieval-side metrics
(context recall/precision); answer metrics from the stub are NOT answer quality.
"""
from __future__ import annotations

import argparse
from datetime import date

from query_understanding.answer_eval import OllamaGenerator, run, stub_generator
from query_understanding.config import load_config
from query_understanding.embed import Embedder
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner
from query_understanding.retrieval import Corpus
from query_understanding.rules import classify_intent, classify_topics
from query_understanding.scripts.common import PKG, dump, load_holdout, load_inventory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=["stub", "ollama"], default="stub")
    ap.add_argument("--model", default="gemma4:31b")
    args = ap.parse_args()
    cfg = load_config()
    el = cfg["entity_linking"]
    linker = EntityLinker(load_inventory(), accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy=el["policy"])
    planner = Planner(cfg, linker, lambda q, h: classify_intent(q, cfg, h)[:2], lambda q, t: classify_topics(q, t),
                      today=date(2026, 10, 14))
    corpus = Corpus(PKG / "data")
    emb = Embedder(PKG / "data" / "embed_cache.npz")

    def retrieve(plan):
        idx = corpus.planned_search(plan, cfg, lambda t: emb.embed([t])[0], 15)
        return [{"id": corpus.ids[i], "text": corpus.texts[i], "metadata": corpus.meta[i]} for i in idx]

    def is_gold(chunk, filters):
        return any(all(" ".join(str(chunk["metadata"].get(k, "")).split()) == " ".join(v.split())
                       for k, v in f.items()) for f in filters)

    gen = stub_generator if args.generator == "stub" else OllamaGenerator(args.model)
    res = run(load_holdout(), planner, retrieve, gen, is_gold, cfg)
    res["generator"] = args.generator if args.generator == "stub" else f"ollama:{args.model}"
    dump(f"answer_eval_{args.generator}.json", res)
    print(res["summary"])


if __name__ == "__main__":
    main()
