"""How much of a criteria-defined set ("who works on AI?") can retrieval surface?

The index has no structured research-area field. The closest data are two free-text profile fields,
**Short Description** and **Research Focus** (one per researcher). For each area below a SILVER set
of researchers is built by keyword match on those two fields only (the "people-by-area index"
candidate), and three retrieval strategies are scored by how many silver researchers appear in the
15 chunks given to the answer model:

  plan       today's plan for a list-over-descriptor question: hybrid search on the question over
             researcher profiles (+ the unfiltered safety net), fair merge, 15 chunks
  plan_diverse  diverse merged with the unfiltered safety-net search (what the planner now runs)
  diverse    one hybrid search over profiles with a large pool (100), then at most one chunk per
             researcher, best first, 15 chunks (= up to 15 distinct people)
  index      the keyword index itself (no retrieval): every researcher whose two fields match

Silver labels come from the same fields the index uses, so 'index' is optimistic by construction;
the numbers show the ceiling of retrieval, not truth. Runs offline on data/ (exact cosine).
Usage: python3 -m query_understanding.scripts.bench_descriptor_retrieval
"""
from __future__ import annotations

import json
import re

import numpy as np

from query_understanding.embed import Embedder
from query_understanding.merge import merge_ranked
from query_understanding.retrieval import Corpus
from query_understanding.scripts.common import PKG

AREAS = {
    "artificial intelligence": ((r"\b(artificial intelligence|machine learning|deep learning|neural network\w*|"
                                 r"reinforcement learning|computational intelligence)\b"),
                                "Who works in artificial intelligence at CISUC?"),
    "machine learning": (r"\b(machine learning|deep learning|neural network\w*)\b", "Which researchers work on machine learning?"),
    "security": (r"\b(security|cybersecurity|intrusion|malware|privacy)\b", "Who does research on cybersecurity?"),
    "networks": (r"\b(network\w* protocol\w*|communication network\w*|wireless|5g|internet of things|iot)\b",
                 "Who works on communication networks and IoT?"),
    "music": (r"\b(music\w*)\b", "Who works on music research at CISUC?"),
    "natural language": (r"\b(natural language|nlp|text mining|language model\w*)\b", "Who works on natural language processing?"),
    "visualization": (r"\b(visuali[sz]ation)\b", "Who works on data visualization?"),
    "dependability": (r"\b(dependab\w*|fault injection|resilien\w*|reliab\w*)\b", "Who works on dependability?"),
}
TOP_K = 15
FIELD = re.compile(r"\*\*(Short Description|Research Focus):\*\*\s*(.+)")


def main() -> None:
    corpus = Corpus(PKG / "data")
    emb = Embedder(PKG / "data" / "embed_cache.npz")
    prof = np.array([m.get("type") == "researcher_profile" for m in corpus.meta])
    fields: dict[str, str] = {}
    for m, t in zip(corpus.meta, corpus.texts):
        if m.get("type") == "researcher_profile" and m.get("Section") is None:
            fields[m["Entity_Name"]] = fields.get(m["Entity_Name"], "") + " " + " ".join(x[1] for x in FIELD.findall(t))
    out = {}
    for area, (pat, question) in AREAS.items():
        silver = {n for n, f in fields.items() if re.search(pat, f.lower())}
        qv = emb.embed([question])[0]
        people_of = lambda idx: [corpus.meta[i].get("Entity_Name") for i in idx if corpus.meta[i].get("type") == "researcher_profile"]
        plan = merge_ranked([corpus.hybrid_in(question, qv, prof, k=TOP_K),
                             corpus.hybrid_in(question, qv, np.ones(len(corpus.chunks), bool), k=TOP_K)],
                            TOP_K, key=lambda i: corpus.ids[i])
        pool = corpus.hybrid_in(question, qv, prof, k=100)
        seen, diverse = set(), []
        for i in pool:
            n = corpus.meta[i].get("Entity_Name")
            if n not in seen:
                seen.add(n)
                diverse.append(i)
            if len(diverse) == TOP_K:
                break
        plan_diverse = merge_ranked([diverse, corpus.hybrid_in(question, qv, np.ones(len(corpus.chunks), bool), k=TOP_K)],
                                    TOP_K, key=lambda i: corpus.ids[i])
        rows = {}
        for name, idx in (("plan", plan), ("diverse", diverse), ("plan_diverse", plan_diverse)):
            got = set(people_of(idx))
            rows[name] = {"people_in_context": len(got), "silver_found": len(got & silver),
                          "recall": round(len(got & silver) / len(silver), 3) if silver else None,
                          "precision_people": round(len(got & silver) / len(got), 3) if got else None}
        rows["index"] = {"people": len(silver)}
        out[area] = {"question": question, "silver_size": len(silver)} | rows
        print(f"{area:24} silver={len(silver):3}  plan {rows['plan']['silver_found']:2}/{len(silver)} "
              f"({rows['plan']['people_in_context']} people in ctx)  diverse {rows['diverse']['silver_found']:2}/{len(silver)} "
              f"({rows['diverse']['people_in_context']} people)  plan+diverse {rows['plan_diverse']['silver_found']:2}")
    tot = {k: sum(v[k]["silver_found"] for v in out.values()) for k in ("plan", "diverse", "plan_diverse")}
    s = sum(v["silver_size"] for v in out.values())
    out["_total"] = {"silver": s, "plan_recall": round(tot["plan"] / s, 3), "diverse_recall": round(tot["diverse"] / s, 3),
                     "plan_diverse_recall": round(tot["plan_diverse"] / s, 3)}
    print(out["_total"])
    (PKG / "results" / "descriptor_retrieval.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
