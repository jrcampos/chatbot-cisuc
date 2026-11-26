"""Derive a SILVER-labelled set from the existing 508 ground-truth QA pairs
(tests/qa_generation/output/ragas_ground_truth.json - generated earlier by
gpt models, i.e. an independent author of phrasing; NOT re-generated here).

Silver labels (automatic, documented limits):
- entities: inventory people/projects/groups whose FULL normalised name occurs
  verbatim in the question (no fuzzy) -> high precision, misses paraphrases;
- topic: from the QA 'topico' field (Pessoas->people, Projetos->projects,
  Grupos->groups, Artigos->news, Institucional->about|events|education|processes,
  Estrategico->none);
- intent: all are in-domain retrieval questions (fact_lookup OR explanation;
  the QA set does not distinguish them).

Usage: python3 -m query_understanding.scripts.build_qa508
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from query_understanding.scripts.build_eval import gold_chunks_for
from query_understanding.text import normalize

PKG = Path(__file__).resolve().parents[1]
QA = PKG.parent / "tests" / "qa_generation" / "output" / "ragas_ground_truth.json"
TOPIC = {"Pessoas": ["people"], "Projetos": ["projects"], "Grupos": ["groups"], "Artigos": ["news"],
         "Institucional": ["about", "events", "education", "processes"], "Estrategico": []}


def main() -> None:
    inv = json.loads((PKG / "data" / "inventory.json").read_text(encoding="utf-8"))
    qa = json.loads(QA.read_text(encoding="utf-8"))["qa_pairs"]
    names = []
    for kind in ("people", "projects"):
        for e in inv[kind]:
            n = normalize(e["name"])
            if len(n) >= 6:
                names.append((n, e))
    for g in inv["groups"]:
        names.append((normalize(g["name"]), g))
    names.sort(key=lambda x: -len(x[0]))
    rows = []
    for i, q in enumerate(qa):
        nq = f" {normalize(q['question'])} "
        ents, used = [], nq
        for n, e in names:
            if f" {n} " in used:
                ents.append(e)
                used = used.replace(f" {n} ", " # ")
        topics = TOPIC[q["topico"]]
        rows.append({
            "id": f"qa{i:03d}", "origin": f"qa508:{q['topico']}", "query": q["question"], "lang": "pt",
            "intent_set": ["fact_lookup", "explanation"], "topic_any": topics,
            "entities": [e["id"] for e in ents],
            "gold_chunks": [gold_chunks_for(e, topics if topics in (["publications"], ["projects"]) and e["type"] == "person" else []) for e in ents],
        })
    with (PKG / "eval" / "qa508_silver.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "with_entity": sum(1 for r in rows if r["entities"]),
                      "multi_entity": sum(1 for r in rows if len(r["entities"]) > 1),
                      "by_topic": dict(Counter(r["origin"] for r in rows)),
                      "with_entity_by_topic": dict(Counter(r["origin"] for r in rows if r["entities"]))}, indent=1))


if __name__ == "__main__":
    main()
