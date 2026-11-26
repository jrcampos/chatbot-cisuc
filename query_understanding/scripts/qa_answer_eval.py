"""Answer-level A/B evaluation on the 508 reference QA pairs
(tests/qa_generation/output/ragas_ground_truth.json; read-only, never regenerated).

  A = today's production path, faithfully reproduced:
      SLM rewrite (exact orchestrator.py prompt, llama3.1:8b, temperature 0) -> split on '|'
      -> per target: BM25 (LangChain defaults) + REAL Chroma dense top-10 (HNSW, cosine)
      -> weighted RRF 0.6/0.4 -> 50/50 lexical rescoring -> concat + truncate to RAG_TOP_K=15
  B = plan-driven path: v2 rules planner -> sub-queries with native Chroma `where`
      filters + BM25 on the same subset -> balanced RRF merge -> top 15.
      Non-retrieval plans answer with their template / clarification question.
  Both generate with the production chat model and the EXACT production system prompt
  (gemma4:31b, temperature 0.5 = LLM_TEMPERATURE, fixed seed, server-default context window).

Phases (cached + resumable under results/qa_eval/, so a VPN drop loses nothing):
  plan      local: plans + path-B retrieval (needs the qu-chroma container on :8010)
  rewrite   server: path-A SLM rewrites + path-A retrieval
  generate  server: answers for both paths (<= 2 concurrent)
  score     local: metrics (qa_metrics) + embedding similarity to the reference
  judge     server: rubric judge on a stratified sample of 100 (different model family)
  report    local: aggregates, paired bootstrap, top gains/regressions, blind export
Usage:  set -a; . secrets/chatbot-common.env; set +a
        python3 -m query_understanding.scripts.qa_answer_eval --phase all
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

import numpy as np
import requests

from query_understanding.answer_eval import TEMPLATES, scrub
from query_understanding.config import load_config
from query_understanding.embed import Embedder
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner
from query_understanding.qa_metrics import (
    bootstrap_paired,
    coverage,
    extract_facts,
    is_abstention,
    unsupported_facts,
    win_tie_loss,
)
from query_understanding.retrieval import Corpus, concat_truncate, merge_ranked
from query_understanding.rules import classify_intent, classify_topics
from query_understanding.scripts.common import PKG, load_inventory
from query_understanding.text import detect_lang, normalize

QA_PATH = PKG.parent / "tests" / "qa_generation" / "output" / "ragas_ground_truth.json"
OUT = PKG / "results" / "qa_eval"
TOP_K = 15
SLM_MODEL, CHAT_MODEL, JUDGE_MODEL = "llama3.1:8b", "gemma4:31b", "qwen2.5:14b"
CHAT_TEMPERATURE, SEED = 0.5, 42
# exact copy of application/Orchestrator/orchestrator.py system_prompt
PROD_SYSTEM = (
    "You are the official AI Assistant for CISUC (Centre for Informatics and Systems of the University of Coimbra).\n"
    "Your job is to answer questions using ONLY the provided context below.\n"
    "If the context does not contain the answer, politely say 'I'm sorry, but I don't have that information in my current database.' Do NOT hallucinate or invent answers.\n"
    "Be professional, clear, and helpful. You can answer in Portuguese or English, depending on the language of the prompt.\n\n"
    "Context:\n{context}"
)
PROD_EXTRACTION = (
    "A tua tarefa é extrair as palavras-chave principais desta pergunta do utilizador para usar num motor de busca.\n"
    "REGRA 1: Se a pergunta contiver um NOME PRÓPRIO (ex: pessoa ou projeto), devolve APENAS esse nome.\n"
    "REGRA 2: Se não houver nome próprio, devolve os 3 conceitos mais importantes, preferencialmente traduzidos para INGLÊS.\n"
    "REGRA 3: Se a pergunta referenciar MAIS DE UMA entidade nomeada (ex: uma pessoa E um projeto, ou um grupo E um projeto), "
    "devolve cada entidade separadamente, separadas por ' | ' (ex: 'João Silva | Projeto XPTO').\n"
    "Devolve APENAS o texto de pesquisa, sem aspas, sem pontuação extra e sem explicações.")


class Unreachable(RuntimeError):
    pass


# ----------------------------------------------------------------------------- io helpers
def _load_cache(name: str) -> dict[str, Any]:
    p = OUT / name
    if not p.exists():
        return {}
    rows = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["key"]] = r
    return rows


def _append(name: str, row: dict[str, Any]) -> None:
    text = json.dumps(row, ensure_ascii=False)
    url = os.environ.get("OLLAMA_URL", "")
    if url and (url in text or scrub(url) != url and any(c in text for c in url.split("@")[0].split("//")[-1:])):
        raise RuntimeError("refusing to write a row containing the server URL/credentials")
    with (OUT / name).open("a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def load_qa() -> list[dict[str, Any]]:
    qa = json.loads(QA_PATH.read_text(encoding="utf-8"))["qa_pairs"]
    return [dict(q, id=f"qa{i:03d}") for i, q in enumerate(qa)]


# ----------------------------------------------------------------------------- server calls
def _post(path: str, body: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    base = os.environ["OLLAMA_URL"].rstrip("/")
    try:
        r = requests.post(f"{base}{path}", json=body, timeout=(10, timeout))
        r.raise_for_status()
        return r.json()
    except (requests.ConnectionError, requests.ConnectTimeout) as exc:
        raise Unreachable(scrub(f"{type(exc).__name__}")) from None
    except requests.RequestException as exc:
        raise RuntimeError(scrub(f"{type(exc).__name__}: {exc}")[:300]) from None


def slm_rewrite(q: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    r = _post("/api/chat", {"model": SLM_MODEL, "stream": False, "options": {"temperature": 0},
                            "messages": [{"role": "system", "content": PROD_EXTRACTION}, {"role": "user", "content": q}]})
    return r["message"]["content"].strip(), (time.perf_counter() - t0) * 1000


def generate(q: str, texts: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = _post("/api/chat", {"model": CHAT_MODEL, "stream": False, "think": False,
                            "options": {"temperature": CHAT_TEMPERATURE, "seed": SEED},
                            "messages": [{"role": "system", "content": PROD_SYSTEM.format(context="\n\n".join(texts))},
                                         {"role": "user", "content": q}]})
    return {"answer": r["message"]["content"], "gen_ms": round((time.perf_counter() - t0) * 1000),
            "prompt_eval_count": r.get("prompt_eval_count"), "eval_count": r.get("eval_count")}


# ----------------------------------------------------------------------------- retrieval (real Chroma)
class RealRetriever:
    def __init__(self, port: int) -> None:
        import chromadb
        self.col = chromadb.HttpClient(host="localhost", port=port).get_collection("cisuc_rag")
        self.corpus = Corpus(PKG / "data")   # same 6,112 chunks: BM25 is rebuilt from the collection, as in production
        self.pos = {cid: i for i, cid in enumerate(self.corpus.ids)}
        self.emb = Embedder(PKG / "data" / "embed_cache.npz")
        self.raw_values: dict[tuple[str, str], list[str]] = defaultdict(list)
        for m in self.corpus.meta:
            for k in ("Entity_Name", "Document_Title", "type", "Section"):
                v = m.get(k)
                if v is not None and v not in self.raw_values[(k, " ".join(str(v).split()))]:
                    self.raw_values[(k, " ".join(str(v).split()))].append(v)

    def dense(self, q: str, where: dict[str, Any] | None, k: int = 10) -> list[int]:
        v = self.emb.embed([q])[0].tolist()
        r = self.col.query(query_embeddings=[v], n_results=k, where=where or None, include=[])
        return [self.pos[i] for i in r["ids"][0] if i in self.pos]

    def prod_search(self, query: str) -> list[int]:
        c = self.corpus
        query = query.replace("'", "").replace('"', "").strip()
        bm = list(np.argsort(c.bm25_prod.get_scores(query.split()))[::-1][:10])
        dv = self.dense(query, None)
        fused: dict[str, dict[str, Any]] = {}
        for docs, w in ((bm, 0.6), (dv, 0.4)):
            for rank, i in enumerate(docs):
                fused.setdefault(c.keys[i], {"i": i, "s": 0.0})["s"] += w / (rank + 1)
        pool = sorted(fused.values(), key=lambda e: e["s"], reverse=True)[: max(TOP_K * 2, 20)]
        from rank_bm25 import BM25Okapi
        cand = [e["i"] for e in pool]
        b = BM25Okapi([c.texts[i].lower().split() for i in cand]).get_scores(query.lower().split())
        r = [e["s"] for e in pool]

        def nz(v: list[float]) -> list[float]:
            lo, hi = min(v), max(v)
            return [0.0] * len(v) if hi - lo < 1e-9 else [(x - lo) / (hi - lo) for x in v]
        comb = [0.5 * x + 0.5 * y for x, y in zip(nz(list(b)), nz(r))]
        return [cand[j] for j in sorted(range(len(cand)), key=lambda j: comb[j], reverse=True)][:TOP_K]

    def prod_path(self, slm_output: str) -> list[int]:
        targets = [a.strip() for a in slm_output.split("|") if a.strip()] or [slm_output]
        return concat_truncate([self.prod_search(t) for t in targets], TOP_K, key=lambda i: self.corpus.keys[i])

    def chroma_where(self, where: dict[str, Any]) -> dict[str, Any] | None:
        conds = []
        for k, v in where.items():
            vals = v if isinstance(v, list) else [v]
            raw = [r for x in vals for r in self.raw_values.get((k, " ".join(str(x).split())), [x])]
            conds.append({k: {"$in": raw}} if len(raw) > 1 else {k: raw[0]})
        return None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}

    def plan_path(self, plan: dict[str, Any], cfg: dict[str, Any]) -> list[int]:
        c = self.corpus
        lists = []
        for sq in plan["sub_queries"]:
            where = dict(cfg["sources"][sq["source"]].get("where", {}))
            where.update(sq["filters"])
            mask = c.mask(where)
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                where, mask, idx = {}, np.ones(len(c.chunks), bool), np.arange(len(c.chunks))
            bs = c.bm25_norm.get_scores(normalize(sq["text"]).split())[idx]
            bm = idx[np.argsort(-bs)[:10]] if bs.max() > 0 else np.array([], dtype=int)
            dv = self.dense(sq["text"], self.chroma_where(where))
            fused: dict[int, float] = {}
            for docs, w in ((list(bm), 0.6), (dv, 0.4)):
                for rank, i in enumerate(docs):
                    fused[int(i)] = fused.get(int(i), 0.0) + w / (rank + 1)
            lists.append([i for i, _ in sorted(fused.items(), key=lambda x: -x[1])])
        return merge_ranked(lists, TOP_K, key=lambda i: c.ids[i])


def make_planner(cfg: dict[str, Any]) -> Planner:
    el = cfg["entity_linking"]
    linker = EntityLinker(load_inventory(), accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy=el["policy"])
    return Planner(cfg, linker, lambda q, h: classify_intent(q, cfg, h)[:2], lambda q, t: classify_topics(q, t),
                   today=date(2026, 10, 14))


# ----------------------------------------------------------------------------- phases
def phase_plan(qa: list[dict[str, Any]], ret: RealRetriever, cfg: dict[str, Any]) -> None:
    done = _load_cache("plan.jsonl")
    pl = make_planner(cfg)
    for q in qa:
        if q["id"] in done:
            continue
        t0 = time.perf_counter()
        plan = pl.plan(q["question"])
        plan_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        ids = ret.plan_path(plan, cfg) if plan["sub_queries"] else []
        _append("plan.jsonl", {"key": q["id"], "intent": plan["intent"], "plan": plan, "plan_ms": round(plan_ms, 2),
                               "ret_ms": round((time.perf_counter() - t1) * 1000, 1),
                               "chunk_ids": [ret.corpus.ids[i] for i in ids]})


def phase_rewrite(qa: list[dict[str, Any]], ret: RealRetriever) -> None:
    done = _load_cache("rewrite.jsonl")
    fails = 0
    for q in qa:
        if q["id"] in done:
            continue
        try:
            s, ms = slm_rewrite(q["question"])
            fails = 0
        except Unreachable:
            fails += 1
            if fails >= 3:
                raise
            continue
        t1 = time.perf_counter()
        ids = ret.prod_path(s)
        _append("rewrite.jsonl", {"key": q["id"], "slm_output": s, "rewrite_ms": round(ms),
                                  "ret_ms": round((time.perf_counter() - t1) * 1000, 1),
                                  "chunk_ids": [ret.corpus.ids[i] for i in ids]})


def phase_generate(qa: list[dict[str, Any]], ret: RealRetriever, workers: int) -> None:
    plans, rews = _load_cache("plan.jsonl"), _load_cache("rewrite.jsonl")
    done = _load_cache("answers.jsonl")
    text_of = {cid: t for cid, t in zip(ret.corpus.ids, ret.corpus.texts)}
    jobs = []
    for q in qa:
        lang = detect_lang(q["question"])
        if q["id"] in rews and f"A|{q['id']}" not in done:
            jobs.append(("A", q, [text_of[c] for c in rews[q["id"]]["chunk_ids"]], None))
        if q["id"] in plans and f"B|{q['id']}" not in done:
            p = plans[q["id"]]
            fixed = None
            if p["intent"] in TEMPLATES:
                fixed = TEMPLATES[p["intent"]][lang]
            elif p["intent"] == "clarification":
                fixed = (p["plan"].get("clarify") or {}).get("question", "")
            jobs.append(("B", q, [text_of[c] for c in p["chunk_ids"]], fixed))

    def run(job: tuple[str, dict[str, Any], list[str], str | None]) -> dict[str, Any]:
        path, q, texts, fixed = job
        if fixed is not None:
            g = {"answer": fixed, "gen_ms": 0, "prompt_eval_count": None, "eval_count": None, "no_llm": True}
        else:
            g = generate(q["question"], texts)
        return {"key": f"{path}|{q['id']}", "path": path, "id": q["id"]} | g

    fails = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(jobs), workers * 4):
            for res in ex.map(lambda j: _safe(run, j), jobs[i: i + workers * 4]):
                if res.get("unreachable"):
                    fails += 1
                    if fails >= 3:
                        raise Unreachable("server unreachable during generation")
                    continue
                fails = 0
                if "error" not in res:
                    _append("answers.jsonl", res)
            print(f"generated {min(i + workers * 4, len(jobs))}/{len(jobs)}", flush=True)


def _safe(fn, job):
    try:
        return fn(job)
    except Unreachable:
        return {"unreachable": True}
    except RuntimeError as exc:
        return {"error": str(exc)}


def phase_score(qa: list[dict[str, Any]], ret: RealRetriever) -> list[dict[str, Any]]:
    plans, rews, ans = _load_cache("plan.jsonl"), _load_cache("rewrite.jsonl"), _load_cache("answers.jsonl")
    text_of = {cid: t for cid, t in zip(ret.corpus.ids, ret.corpus.texts)}
    rows = []
    for q in qa:
        facts = extract_facts(q["ground_truth"])
        row: dict[str, Any] = {"id": q["id"], "topico": q["topico"], "dificuldade": q["dificuldade"],
                               "question": q["question"], "ground_truth": q["ground_truth"], "n_facts": sum(map(len, facts.values()))}
        for path, src in (("A", rews), ("B", plans)):
            if q["id"] not in src:
                continue
            ctx = "\n\n".join(text_of[c] for c in src[q["id"]]["chunk_ids"])
            row[f"{path}_context_recall"] = coverage(facts, ctx)["all"]
            a = ans.get(f"{path}|{q['id']}")
            if a is None:
                continue
            cov = coverage(facts, a["answer"])
            uns = unsupported_facts(a["answer"], ctx, q["question"])
            row |= {f"{path}_answer": a["answer"], f"{path}_cov": cov["all"], f"{path}_cov_names": cov["names"],
                    f"{path}_unsupported_rate": uns["rate"], f"{path}_unsupported": uns["unsupported"][:8],
                    f"{path}_abstain": is_abstention(a["answer"]), f"{path}_lang_ok": detect_lang(a["answer"]) == "pt",
                    f"{path}_gen_ms": a["gen_ms"], f"{path}_prompt_tokens": a.get("prompt_eval_count")}
        if "A" in src and q["id"] in rews:
            row |= {"A_slm_output": rews[q["id"]]["slm_output"], "A_rewrite_ms": rews[q["id"]]["rewrite_ms"],
                    "A_ret_ms": rews[q["id"]]["ret_ms"]}
        if q["id"] in plans:
            p = plans[q["id"]]
            row |= {"B_intent": p["intent"], "B_plan_ms": p["plan_ms"], "B_ret_ms": p["ret_ms"],
                    "B_entities": [e["name"] for e in p["plan"]["entities"]],
                    "B_subqueries": [f"{s['source']}{s['filters']}" for s in p["plan"]["sub_queries"]]}
        rows.append(row)
    # embedding similarity answer <-> reference (same local multilingual embedder)
    emb = ret.emb
    for path in ("A", "B"):
        have = [r for r in rows if f"{path}_answer" in r]
        if have:
            Ea = emb.embed([r[f"{path}_answer"][:2000] for r in have])
            Eg = emb.embed([r["ground_truth"] for r in have])
            sims = (Ea * Eg).sum(1) / (np.linalg.norm(Ea, axis=1) * np.linalg.norm(Eg, axis=1))
            for r, s in zip(have, sims):
                r[f"{path}_sim"] = round(float(s), 4)
    (OUT / "scored.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    return rows


JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["score", "reason"],
                "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 3},
                               "reason": {"type": "string", "maxLength": 300}}}
JUDGE_PROMPT = ("You grade a chatbot answer against a reference answer. Score 0-3: 3 = all key facts of the reference, "
                "nothing contradicting it; 2 = most key facts, minor omissions; 1 = few key facts or partly wrong; "
                "0 = wrong, unrelated, refusal or 'I don't have that information' when the reference has the answer. "
                "Extra correct detail is fine. Return JSON only.")


def stratified_sample(rows: list[dict[str, Any]], n: int = 100, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    by: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by[r["topico"]].append(r["id"])
    total = len(rows)
    pick = []
    for t, ids in sorted(by.items()):
        k = max(1, round(n * len(ids) / total))
        pick += rng.sample(ids, min(k, len(ids)))
    return sorted(pick)[:n]


def phase_judge(rows: list[dict[str, Any]]) -> None:
    done = _load_cache("judge.jsonl")
    sample = set(stratified_sample(rows))
    fails = 0
    for r in rows:
        if r["id"] not in sample:
            continue
        for path in ("A", "B"):
            key = f"{path}|{r['id']}"
            if key in done or f"{path}_answer" not in r:
                continue
            user = (f"Question: {r['question']}\nReference answer: {r['ground_truth']}\n"
                    f"Chatbot answer: {r[f'{path}_answer'][:3000]}")
            try:
                out = _post("/api/chat", {"model": JUDGE_MODEL, "stream": False, "format": JUDGE_SCHEMA, "think": False,
                                          "options": {"temperature": 0},
                                          "messages": [{"role": "system", "content": JUDGE_PROMPT},
                                                       {"role": "user", "content": user}]})
                g = json.loads(out["message"]["content"])
                fails = 0
            except Unreachable:
                fails += 1
                if fails >= 3:
                    raise
                continue
            except (RuntimeError, ValueError, KeyError):
                continue
            _append("judge.jsonl", {"key": key, "path": path, "id": r["id"], "score": int(g["score"]),
                                    "reason": str(g.get("reason", ""))[:300], "judge": JUDGE_MODEL})


def phase_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    both = [r for r in rows if "A_cov" in r and "B_cov" in r]
    rep: dict[str, Any] = {"n_questions": len(rows), "n_both_answered": len(both),
                           "models": {"slm": SLM_MODEL, "chat": CHAT_MODEL, "judge": JUDGE_MODEL,
                                      "chat_temperature": CHAT_TEMPERATURE, "seed": SEED},
                           "retrieval": "real Chroma (cisuc-chromadb:local, HNSW) for dense; BM25 rebuilt from the same collection"}
    if not both:
        rep["note"] = "no question has answers for both paths yet"
        _dump_report(rep)
        return rep

    def agg(sel: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(sel)}
        for p in ("A", "B"):
            for k in ("cov", "cov_names", "context_recall", "sim", "unsupported_rate"):
                vals = [r[f"{p}_{k}"] for r in sel if r.get(f"{p}_{k}") is not None and r[f"{p}_{k}"] == r[f"{p}_{k}"]]
                out[f"{p}_{k}"] = round(float(np.mean(vals)), 3) if vals else None
            out[f"{p}_abstain"] = f"{sum(r[f'{p}_abstain'] for r in sel)}/{len(sel)}"
            out[f"{p}_lang_pt"] = f"{sum(r[f'{p}_lang_ok'] for r in sel)}/{len(sel)}"
        out["wtl_B_vs_A_cov"] = win_tie_loss([r["A_cov"] for r in sel], [r["B_cov"] for r in sel])
        return out

    rep["overall"] = agg(both)
    rep["overall"]["bootstrap_cov_B_minus_A"] = bootstrap_paired([r["A_cov"] for r in both], [r["B_cov"] for r in both])
    rep["overall"]["bootstrap_sim_B_minus_A"] = bootstrap_paired([r["A_sim"] for r in both], [r["B_sim"] for r in both])
    rep["by_topico"] = {t: agg([r for r in both if r["topico"] == t]) for t in sorted({r["topico"] for r in both})}
    rep["by_dificuldade"] = {t: agg([r for r in both if r["dificuldade"] == t]) for t in sorted({r["dificuldade"] for r in both})}
    neither = [r for r in both if r["A_cov"] < 0.3 and r["B_cov"] < 0.3]
    rep["neither_works"] = f"{len(neither)}/{len(both)}"
    rep["neither_works_context_missing"] = f"{sum(r['A_context_recall'] < 0.3 and r['B_context_recall'] < 0.3 for r in neither)}/{len(neither)}"
    rep["B_non_retrieval_plans"] = {k: sum(r.get("B_intent") == k for r in both) for k in ("clarification", "forbidden", "off_topic")}
    lat = {}
    for k in ("A_rewrite_ms", "A_ret_ms", "A_gen_ms", "B_plan_ms", "B_ret_ms", "B_gen_ms"):
        v = [r[k] for r in both if r.get(k) is not None]
        lat[k] = {"p50": round(float(np.percentile(v, 50)), 1), "p95": round(float(np.percentile(v, 95)), 1)} if v else None
    rep["latency_ms"] = lat
    toks = [r[f"{p}_prompt_tokens"] for r in both for p in "AB" if r.get(f"{p}_prompt_tokens")]
    rep["prompt_tokens_p50_max"] = [int(np.percentile(toks, 50)), int(max(toks))] if toks else None
    d = sorted(both, key=lambda r: r["B_cov"] - r["A_cov"])
    cols = ("id", "topico", "question", "ground_truth", "A_slm_output", "B_intent", "B_entities", "B_subqueries",
            "A_context_recall", "B_context_recall", "A_cov", "B_cov", "A_answer", "B_answer")
    rep["top10_regressions"] = [{k: (str(r.get(k))[:400]) for k in cols} for r in d[:10]]
    rep["top10_gains"] = [{k: (str(r.get(k))[:400]) for k in cols} for r in d[::-1][:10]]
    judge = _load_cache("judge.jsonl")
    if judge:
        ids = {v["id"] for v in judge.values()}
        paired = [i for i in ids if f"A|{i}" in judge and f"B|{i}" in judge]
        sa = [judge[f"A|{i}"]["score"] for i in paired]
        sb = [judge[f"B|{i}"]["score"] for i in paired]
        rep["judge"] = {"model": JUDGE_MODEL, "n_paired": len(paired),
                        "mean_A": round(float(np.mean(sa)), 3) if sa else None, "mean_B": round(float(np.mean(sb)), 3) if sb else None,
                        "wtl_B_vs_A": win_tie_loss(sa, sb, tie=0.5) if sa else None,
                        "bootstrap_B_minus_A": bootstrap_paired(sa, sb) if sa else None,
                        "self_preference_risk": "judge is qwen2.5 (not the gemma family that generated both answers) and is path-blind; "
                                                "both answers come from the same generator, so preference for its style cancels out in the A/B difference"}
        # agreement of the rule metric with the judge
        cov_d = [next(r for r in both if r["id"] == i) for i in paired]
        rep["judge"]["agreement_with_rule_metric"] = round(float(np.mean(
            [np.sign(b - a) == np.sign(rb["B_cov"] - rb["A_cov"]) for a, b, rb in zip(sa, sb, cov_d)])), 3) if paired else None
    _dump_report(rep)
    blind_export(both)
    return rep


def blind_export(both: list[dict[str, Any]], n: int = 30, seed: int = 11) -> None:
    rng = random.Random(seed)
    pick = rng.sample(both, min(n, len(both)))
    lines = ["# Avaliação manual às cegas (30 perguntas)", "",
             "Para cada pergunta, classifique cada resposta de 0 a 3 (3 = todos os factos da referência; 0 = errada/recusa)",
             "e indique a preferida (1, 2 ou empate). A ordem das respostas é aleatória; a chave está noutro ficheiro.", ""]
    key = {}
    for k, r in enumerate(pick, 1):
        order = ["A", "B"]
        rng.shuffle(order)
        key[f"Q{k}"] = {"id": r["id"], "resposta_1": order[0], "resposta_2": order[1]}
        lines += [f"## Q{k}", f"**Pergunta:** {r['question']}", "", f"**Referência:** {r['ground_truth']}", "",
                  f"**Resposta 1:** {r[order[0] + '_answer']}", "", f"**Resposta 2:** {r[order[1] + '_answer']}", "",
                  "Nota resposta 1: __  Nota resposta 2: __  Preferida: __", ""]
    (OUT / "blind_grading_30.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "blind_grading_30.KEY.json").write_text(json.dumps(key, indent=1), encoding="utf-8")


def _dump_report(rep: dict[str, Any]) -> None:
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["plan", "rewrite", "generate", "score", "judge", "report", "all"])
    ap.add_argument("--chroma-port", type=int, default=8010)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    if args.workers > 2:
        print("at most 2 concurrent requests on the shared server", file=sys.stderr)
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    qa = load_qa()
    if args.limit:
        qa = qa[: args.limit]
    ret = RealRetriever(args.chroma_port)
    phases = ["plan", "rewrite", "generate", "score", "judge", "report"] if args.phase == "all" else [args.phase]
    rows: list[dict[str, Any]] = []
    try:
        for ph in phases:
            if ph in ("rewrite", "generate", "judge") and not os.environ.get("OLLAMA_URL"):
                print(f"skip {ph}: OLLAMA_URL not set", file=sys.stderr)
                continue
            if ph == "plan":
                phase_plan(qa, ret, cfg)
            elif ph == "rewrite":
                phase_rewrite(qa, ret)
            elif ph == "generate":
                phase_generate(qa, ret, args.workers)
            elif ph == "score":
                rows = phase_score(qa, ret)
            elif ph == "judge":
                phase_judge(rows or phase_score(qa, ret))
            elif ph == "report":
                rep = phase_report(rows or phase_score(qa, ret))
                print(json.dumps({k: rep.get(k) for k in ("n_both_answered", "overall", "neither_works")}, indent=1, default=str))
    except Unreachable as exc:
        print(f"server unreachable ({exc}); cached progress kept in {OUT}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
