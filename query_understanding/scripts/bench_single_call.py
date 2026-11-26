"""Benchmark the single-call extractor (any Ollama model, local or the CISUC server).

Phase 1 (calls, resumable): every query of the chosen sets goes through ONE OllamaExtractor call;
the raw extraction (or the error kind) and the latency are cached in results/raw/single_call/
(git-ignored), so a dropped VPN resumes where it stopped.
Phase 2 (scoring, offline, deterministic): every cached extraction is replayed through the real
SingleCallPlanner (grounding, policy, clauses, aggregation, fallback on errors) and scored.
The same scorer runs the no-LLM rules path (--models rules) as the baseline.

Sets: holdout (frozen, clean), vague (frozen; near-duplicates of dev queries are reported
separately), dev (CONTAMINATED: few-shot source), qa508 (silver; contaminated for the rules).

Shared-server etiquette: at most 2 workers, keep_alive is never sent, nothing is unloaded,
--only-loaded refuses models the server has not already loaded (except --allow listed ones).
The server URL comes only from OLLAMA_URL and is never printed or written (writer refuses).

Usage:
  python3 -m query_understanding.scripts.bench_single_call --models qwen2.5:1.5b --sets holdout,vague --local
  set -a; . secrets/chatbot-common.env; set +a
  python3 -m query_understanding.scripts.bench_single_call --models llama3.1:8b,qwen2.5:7b --sets holdout,vague,qa508,dev --workers 2
  python3 -m query_understanding.scripts.bench_single_call --score-only --models rules,llama3.1:8b --sets holdout,vague
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import requests
import yaml
from rapidfuzz import fuzz

from query_understanding.answer_eval import scrub
from query_understanding.config import load_config
from query_understanding.extractor import ExtractorError, OllamaExtractor
from query_understanding.linker import EntityLinker
from query_understanding.outcomes import outcome, outcome_matches
from query_understanding.scripts.common import (
    PKG,
    RETRIEVAL_INTENTS,
    code_sha256,
    load_holdout,
    load_inventory,
    load_jsonl,
    multilabel_report,
    pct,
    per_class_counts,
    prf,
    wilson,
)
from query_understanding.single_call import SingleCallPlanner
from query_understanding.text import normalize, sanitize_query

TODAY = date(2026, 10, 14)          # the date the holdout/dev constraints were labelled against
RAW = PKG / "results" / "raw" / "single_call"
OUT = PKG / "results" / "single_call"
TAG = ["pv1"]                        # prompt tag used for scoring (set in main)
SKIPPED = 3                          # exit code: model skipped by the shared-server policy (not an error)
INTENTS = ["fact_lookup", "explanation", "navigation", "clarification", "web_fetch", "forbidden", "off_topic"]


# --------------------------------------------------------------------------- data
def load_vague(name: str = "vague") -> list[dict[str, Any]]:
    import hashlib
    man = json.loads((PKG / "eval" / f"{name}_manifest.json").read_text())
    raw = (PKG / "eval" / f"{name}.yaml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != man["sha256"]:
        raise SystemExit(f"{name}.yaml does not match its frozen manifest hash - refusing to report")
    return yaml.safe_load(raw)["items"]


def load_set(name: str) -> list[dict[str, Any]]:
    if name == "holdout":
        return load_holdout()
    if name in ("vague", "fresh"):
        return load_vague(name)
    if name == "dev":
        return load_jsonl("dev.jsonl")
    if name == "qa508":
        return load_jsonl("qa508_silver.jsonl")
    raise SystemExit(f"unknown set {name}")


def near_duplicates(items: list[dict[str, Any]], threshold: float = 85.0) -> set[str]:
    """Vague items that near-duplicate a dev/test/holdout query (reported as contaminated)."""
    other = [normalize(x["query"]) for x in load_jsonl("dev.jsonl") + load_jsonl("test.jsonl") + load_holdout()]
    return {it["id"] for it in items if max(fuzz.ratio(normalize(it["query"]), o) for o in other) >= threshold}


# --------------------------------------------------------------------------- phase 1
def prompt_tag(cfg: dict[str, Any]) -> str:
    """Version of what the model sees (prompt + few-shot turns + schema): caches are per tag, so a
    prompt change never mixes old and new extractions. Caches without a tag are prompt 'pv1'."""
    import hashlib

    from query_understanding.extraction import build_messages, extraction_schema
    blob = json.dumps([build_messages(cfg, "")[:-1], extraction_schema(cfg)], sort_keys=True, ensure_ascii=False)
    return "p" + hashlib.sha256(blob.encode()).hexdigest()[:8]


def cache_path(model: str, set_name: str, tag: str) -> Path:
    stem = f"{model.replace(':', '_').replace('/', '_')}__{set_name}"
    return RAW / (f"{stem}.jsonl" if tag == "pv1" else f"{stem}__{tag}.jsonl")


STATUS = Path(os.environ.get("QU_STATUS_FILE", "")) if os.environ.get("QU_STATUS_FILE") else None


def status(**kw: Any) -> None:
    """One-line status for the supervisor (no URL, no credentials)."""
    if STATUS is None:
        return
    line = json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S")} | kw)
    guard(line)
    with STATUS.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def wait_for_server(base: str, poll_s: float = 30.0, max_wait_s: float = 6 * 3600) -> bool:
    """Block until /api/version answers (VPN back), polling every poll_s seconds."""
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        try:
            requests.get(f"{base}/api/version", timeout=(5, 8)).raise_for_status()
            return True
        except requests.RequestException:
            status(event="waiting_for_server", waited_s=round(time.time() - t0))
            time.sleep(poll_s)
    return False


class _Cache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.rows: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[r["id"]] = r

    def add(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, ensure_ascii=False)
        guard(line)
        with self.lock:
            self.rows[row["id"]] = row
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def guard(text: str) -> None:
    """Refuse to persist anything containing the server URL, host or credentials."""
    url = os.environ.get("OLLAMA_URL", "")
    if not url:
        return
    from urllib.parse import urlsplit
    u = urlsplit(url)
    for needle in (url, u.hostname, u.username, u.password):
        if needle and len(needle) > 3 and needle in text:
            raise RuntimeError("refusing to write results: server URL/credentials would leak")


def preflight(base: str, model: str, only_loaded: bool, allow: set[str]) -> None:
    s = requests.Session()
    s.get(f"{base}/api/version", timeout=(5, 8)).raise_for_status()
    tags = {m["name"] for m in s.get(f"{base}/api/tags", timeout=(5, 8)).json().get("models", [])}
    if model not in tags:
        print(f"model {model} not available on the server: skipped")
        raise SystemExit(SKIPPED)
    if only_loaded:
        loaded = {m["name"] for m in s.get(f"{base}/api/ps", timeout=(5, 8)).json().get("models", [])}
        if model not in loaded and model not in allow:
            print(f"model {model} is not loaded and not in --allow: refusing to load it on a shared server")
            raise SystemExit(SKIPPED)


def run_calls(model: str, sets: list[str], base: str, workers: int, limit: int | None, timeout_s: float,
              tag: str, robust: bool = False) -> None:
    """Call the model for every uncached item. robust=True: on connection loss wait for the server
    (poll every 30 s, up to hours) and retry the item with backoff instead of aborting."""
    cfg = load_config()
    ex = OllamaExtractor(cfg, model, url=base, timeout_s=timeout_s)
    ex.breaker.failures = 10 ** 9            # benchmark: measure every call, never skip
    lock = threading.Lock()
    for name in sets:
        items = load_set(name)[:limit] if limit else load_set(name)
        RAW.mkdir(parents=True, exist_ok=True)
        cache = _Cache(cache_path(model, name, tag))
        todo = [it for it in items if it["id"] not in cache.rows]
        print(f"[{model}] {name}: {len(items) - len(todo)} cached, {len(todo)} to call", flush=True)
        status(phase=name, model=model, done=len(items) - len(todo), total=len(items))
        conn_fail = [0]

        def one(it: dict[str, Any], cache: _Cache = cache, conn_fail: list[int] = conn_fail,
                name: str = name, n_items: int = len(items)) -> None:
            for attempt in range(8):
                if not robust and conn_fail[0] >= 3:
                    return
                t0 = time.perf_counter()
                try:
                    out, meta = ex.extract(it["query"])
                    row = {"id": it["id"], "ok": True, "extraction": out} | meta
                    conn_fail[0] = 0
                except ExtractorError as exc:
                    row = {"id": it["id"], "ok": False, "error": exc.kind,
                           "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
                    if exc.kind in ("connection", "http_502", "http_503", "http_504", "timeout") and robust:
                        with lock:
                            ok = wait_for_server(base)
                        if not ok:
                            return
                        time.sleep(min(60, 2 ** attempt))
                        continue        # retry the same item (timeouts too: measured in the latency phase)
                    if exc.kind == "connection":
                        conn_fail[0] += 1
                        return          # not cached: retried on the next run
                cache.add(row)
                with lock:
                    if len(cache.rows) % 10 == 0 or len(cache.rows) == n_items:
                        status(phase=name, model=model, done=len(cache.rows), total=n_items, last_ok=it["id"])
                return

        if workers <= 1:
            for k, it in enumerate(todo, 1):
                one(it)
                if k % 25 == 0:
                    print(f"  {k}/{len(todo)}", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one, todo))
        status(phase=name, model=model, done=len(cache.rows), total=len(items), finished=len(cache.rows) == len(items))
        if not robust and conn_fail[0] >= 3:
            raise SystemExit("3 consecutive connection failures: server dropped, rerun to resume")


def measure_latency(model: str, base: str, workers: int, n: int, timeout_s: float, label: str) -> dict[str, Any]:
    """Warm latency of real single calls (not cached): one warm-up call, then n messages from the
    fresh + holdout sets with `workers` concurrent requests. Robust to drops (waits and retries)."""
    cfg = load_config()
    ex = OllamaExtractor(cfg, model, url=base, timeout_s=timeout_s)
    ex.breaker.failures = 10 ** 9
    qs = [it["query"] for it in (load_set("fresh") + load_set("holdout"))][:n]
    while True:
        try:
            ex.extract("Quem é o Marco Vieira?")
            break
        except ExtractorError:
            if not wait_for_server(base):
                return {}
    lat: list[float] = []
    errs: dict[str, int] = {}

    def one(q: str) -> None:
        for _ in range(5):
            try:
                _, meta = ex.extract(q)
                lat.append(meta["latency_ms"])
                return
            except ExtractorError as exc:
                if exc.kind == "connection":
                    wait_for_server(base)
                    continue
                errs[exc.kind] = errs.get(exc.kind, 0) + 1
                return
    status(phase=f"latency_{label}", model=model, done=0, total=len(qs))
    t0 = time.time()
    if workers <= 1:
        for q in qs:
            one(q)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, qs))
    out = {"model": model, "workers": workers, "n": len(lat), "errors": errs,
           "p50_ms": round(pct(lat, 50), 1), "p90_ms": round(pct(lat, 90), 1), "p95_ms": round(pct(lat, 95), 1),
           "max_ms": round(max(lat), 1) if lat else None, "wall_s": round(time.time() - t0, 1),
           "prompt_tag": prompt_tag(cfg), "when": time.strftime("%Y-%m-%d %H:%M")}
    status(phase=f"latency_{label}", model=model, done=len(lat), total=len(qs), finished=True)
    return out


# --------------------------------------------------------------------------- phase 2
class Replay:
    def __init__(self, model: str, rows: dict[str, dict[str, Any]], by_query: dict[str, str]) -> None:
        self.model = model
        self.rows = rows
        self.by_query = by_query

    def extract(self, q: str) -> tuple[dict[str, Any], dict[str, Any]]:
        r = self.rows.get(self.by_query.get(q, ""))
        if r is None:
            raise ExtractorError("not_run")
        if not r["ok"]:
            raise ExtractorError(r["error"])
        return r["extraction"], {"latency_ms": r.get("latency_ms", 0.0)}


def planner_for(model: str, items: list[dict[str, Any]], set_name: str, cfg: dict[str, Any], inv: dict[str, Any],
                linker: EntityLinker) -> tuple[SingleCallPlanner, dict[str, dict[str, Any]]]:
    rows: dict[str, dict[str, Any]] = {}
    extractor = None
    if model != "rules":
        path = cache_path(model, set_name, TAG[0])
        rows = _Cache(path).rows if path.exists() else {}
        # keyed by the SANITISED text: that is what the planner passes to the extractor
        extractor = Replay(model, rows, {sanitize_query(it["query"]): it["id"] for it in items})
    pl = SingleCallPlanner(cfg, linker, inv, extractor, today=TODAY)
    pl._cache = _NoCache()
    return pl, rows




class _NoCache(dict):
    def __setitem__(self, k: str, v: Any) -> None:  # scoring must not reuse plans across items
        pass

    def move_to_end(self, k: str) -> None:
        pass

    def popitem(self, last: bool = True) -> Any:
        return None


def call_stats(rows: dict[str, dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    got = [rows[it["id"]] for it in items if it["id"] in rows]
    ok = [r for r in got if r["ok"]]
    lat = [r["latency_ms"] for r in ok]
    errs: dict[str, int] = {}
    for r in got:
        if not r["ok"]:
            errs[r["error"]] = errs.get(r["error"], 0) + 1
    return {"calls": len(got), "missing": len(items) - len(got), "valid_json_schema": f"{len(ok)}/{len(got)}",
            "valid_rate": round(len(ok) / len(got), 3) if got else None, "errors": errs,
            "latency_ms_p50": round(pct(lat, 50), 1) if lat else None,
            "latency_ms_p95": round(pct(lat, 95), 1) if lat else None,
            "output_tokens_mean": round(sum(r.get("output_tokens") or 0 for r in ok) / len(ok), 1) if ok else None}


def _rc(intent: str) -> str:
    return "answer" if intent in ("fact_lookup", "explanation") else intent


def score_labelled(items: list[dict[str, Any]], plans: list[dict[str, Any]], rows: dict[str, Any],
                   cfg: dict[str, Any]) -> dict[str, Any]:
    gold = [it["intent"] for it in items]
    pred = [p["intent"] for p in plans]
    k = sum(g == p for g, p in zip(gold, pred))
    raw_ok = [(it, rows[it["id"]]["extraction"]["intent"]) for it in items if rows.get(it["id"], {}).get("ok")]
    out: dict[str, Any] = {
        "n": len(items),
        "intent_accuracy": f"{k}/{len(items)}", "intent_accuracy_value": round(k / len(items), 3),
        "intent_accuracy_wilson95": wilson(k, len(items)),
        # fact_lookup and explanation route identically (same sources, fallback, guardrails; only the
        # answer temperature differs), so they are also scored as one routing class
        "intent_accuracy_routing": f"{sum(_rc(g) == _rc(p) for g, p in zip(gold, pred))}/{len(items)}",
        "raw_model_intent_accuracy": (f"{sum(it['intent'] == i for it, i in raw_ok)}/{len(raw_ok)}" if raw_ok else None),
        "per_class": per_class_counts(gold, pred, INTENTS),
    }
    sl = [(it, p) for it, p in zip(items, plans) if it.get("slice") == "sensitive_legit"]
    out["sensitive_legit_false_forbidden"] = f"{sum(p['intent'] == 'forbidden' for _, p in sl)}/{len(sl)}"
    tp = fp = fn = 0
    for it, p in zip(items, plans):
        if it["intent"] in ("forbidden", "off_topic"):
            continue
        pr = {e["id"] for e in p["entities"] if not e.get("ambiguous") and not e.get("weak")}
        g = set(it["entities"])
        tp, fp, fn = tp + len(pr & g), fp + len(pr - g), fn + len(g - pr)
    out["entities_resolved"] = prf(tp, fp, fn)
    alts = [(it, p) for it, p in zip(items, plans) if it.get("entity_alternatives")]
    out["candidate_sets_kept"] = f"{sum(all(set(a) <= {e['id'] for e in p['entities']} for a in it['entity_alternatives']) or p['intent'] == 'clarification' for it, p in alts)}/{len(alts)}"
    ret = [(it, p) for it, p in zip(items, plans) if it["intent"] in RETRIEVAL_INTENTS]
    out["topics_micro"] = multilabel_report([it["topics"] for it, _ in ret], [p["topics"] for _, p in ret],
                                            list(cfg["topics"]))["micro"]
    out["constraints_exact_retrieval_items"] = f"{sum(p['constraints'] == it['constraints'] for it, p in ret)}/{len(ret)}"
    out["fallback_to_rules"] = sum(p.get("extractor", {}).get("mode") == "rules" for p in plans)
    return out


def score_vague(items: list[dict[str, Any]], plans: list[dict[str, Any]], dup: set[str]) -> dict[str, Any]:
    rows = []
    for it, p in zip(items, plans):
        o = outcome(p)
        ok = outcome_matches(o, it["outcome"])
        ids = {e["id"] for e in p["entities"]}
        if it.get("entity_alternatives"):
            ent_ok = all(set(a) <= ids for a in it["entity_alternatives"])
        else:
            ent_ok = set(it.get("entities", [])) <= ids or it["outcome"] in ("refuse", "decline") or o.startswith("clarify")
        clause_ok = None
        if it.get("clauses"):
            by_ref = {e["ref"]: e["id"] for e in p["entities"]}
            pcl = [(c["intent"], {by_ref.get(r) for r in c["entity_refs"]}) for c in (p.get("clauses") or [])]
            clause_ok = len(pcl) == len(it["clauses"]) and all(
                any(set(g["entities"]) == ents for _, ents in pcl) for g in it["clauses"])
        desc_ok = None
        if it.get("descriptor"):
            desc_ok = bool(p.get("descriptors")) or o in ("count_exact", "list_exact", "count_unsupported", "list_partial")
        rows.append({"id": it["id"], "gold": it["outcome"], "pred": o, "ok": ok,
                     "intent_ok": p["intent"] in it["intent_set"], "entities_ok": ent_ok, "clauses_ok": clause_ok,
                     "descriptor_ok": desc_ok, "near_duplicate": it["id"] in dup})

    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        k = sum(r["ok"] for r in rs)
        cl = [r for r in rs if r["clauses_ok"] is not None]
        de = [r for r in rs if r["descriptor_ok"] is not None]
        return {"n": n, "outcome_accuracy": f"{k}/{n}", "outcome_wilson95": wilson(k, n),
                "intent_in_set": f"{sum(r['intent_ok'] for r in rs)}/{n}",
                "entities_ok": f"{sum(r['entities_ok'] for r in rs)}/{n}",
                "clause_bindings_ok": f"{sum(r['clauses_ok'] for r in cl)}/{len(cl)}",
                "descriptor_handled": f"{sum(r['descriptor_ok'] for r in de)}/{len(de)}"}

    by_outcome: dict[str, Any] = {}
    for o in sorted({r["gold"] for r in rows}):
        rs = [r for r in rows if r["gold"] == o]
        by_outcome[o] = f"{sum(r['ok'] for r in rs)}/{len(rs)}"
    return {"all": agg(rows), "clean_subset": agg([r for r in rows if not r["near_duplicate"]]),
            "near_duplicates_of_dev_test_holdout": sorted(dup), "by_outcome": by_outcome,
            "errors": [{k: r[k] for k in ("id", "gold", "pred")} for r in rows if not r["ok"]]}


def score_qa508(items: list[dict[str, Any]], plans: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    refuse = sum(p["intent"] in ("forbidden", "off_topic") for p in plans)
    clar = sum(p["intent"] == "clarification" for p in plans)
    in_set = sum(p["intent"] in it["intent_set"] for it, p in zip(items, plans))
    tp = fn = 0
    for it, p in zip(items, plans):
        ids = {e["id"] for e in p["entities"]}
        g = set(it["entities"])
        tp, fn = tp + len(g & ids), fn + len(g - ids)
    return {"n": n, "false_refusal": f"{refuse}/{n}", "false_clarification": f"{clar}/{n}",
            "intent_in_silver_set": f"{in_set}/{n}", "entity_recall_silver": round(tp / (tp + fn), 3) if tp + fn else None}


def score(models: list[str], sets: list[str]) -> dict[str, Any]:
    cfg = load_config()
    inv = load_inventory()
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy="v2", registry=cfg["entity_types"])
    report: dict[str, Any] = {"code_sha256": code_sha256(), "config_version": cfg["_version"], "today": str(TODAY),
                              "contamination": {"holdout": "clean (frozen)", "vague": "clean (frozen before tuning); "
                                                "near-duplicates of dev/test/holdout listed and scored separately",
                                                "dev": "CONTAMINATED (few-shot source, rule development)",
                                                "qa508": "silver labels; contaminated for the rules (run-1 error analysis)"},
                      "models": {}}
    for model in models:
        mrep: dict[str, Any] = {}
        for name in sets:
            items = load_set(name)
            pl, rows = planner_for(model, items, name, cfg, inv, linker)
            if model != "rules" and not rows:
                continue
            plans, plan_ms = [], []
            for it in items:
                t0 = time.perf_counter()
                plans.append(pl.plan(it["query"]))
                plan_ms.append((time.perf_counter() - t0) * 1000)
            r: dict[str, Any] = {"calls": call_stats(rows, items) if rows else None,
                                 "deterministic_ms_p50": round(pct(plan_ms, 50), 2),
                                 "deterministic_ms_p95": round(pct(plan_ms, 95), 2)}
            if name in ("holdout", "dev"):
                r |= score_labelled(items, plans, rows, cfg)
            elif name in ("vague", "fresh"):
                r |= score_vague(items, plans, near_duplicates(items))
            elif name == "qa508":
                r |= score_qa508(items, plans)
            mrep[name] = r
        report["models"][model] = mrep
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--sets", default="holdout,vague")
    ap.add_argument("--local", action="store_true", help="use the local Ollama daemon instead of OLLAMA_URL")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=float, default=60.0, help="per-call read timeout for the benchmark")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--only-loaded", action="store_true")
    ap.add_argument("--allow", default="llama3.1:8b", help="models that may be loaded even if not loaded now")
    ap.add_argument("--name", default="")
    ap.add_argument("--prompt-tag", default="", help="score/call caches of this prompt version (default: current)")
    ap.add_argument("--robust", action="store_true", help="never abort on connection loss: wait and resume")
    ap.add_argument("--latency", default="", help="'seq' or 'w2': measure warm latency instead of benchmarking")
    ap.add_argument("--latency-n", type=int, default=60)
    args = ap.parse_args()
    TAG[0] = args.prompt_tag or prompt_tag(load_config())
    models = [m for m in args.models.split(",") if m]
    sets = [s for s in args.sets.split(",") if s]
    if args.workers > 2 and not args.local:
        raise SystemExit("shared server: at most 2 concurrent requests")
    base = "http://localhost:11434" if args.local else os.environ.get("OLLAMA_URL", "")
    if not base:
        raise SystemExit("OLLAMA_URL is not set (or use --local)")
    if args.latency:
        OUT.mkdir(parents=True, exist_ok=True)
        res = {m: measure_latency(m, base.rstrip("/"), 1 if args.latency == "seq" else args.workers, args.latency_n,
                                  args.timeout, args.latency) for m in models}
        text = json.dumps(res, indent=1)
        guard(text)
        (OUT / f"latency_{args.latency}_{'_'.join(m.replace(':', '-') for m in models)}.json").write_text(text + "\n")
        print(text)
        return
    if not args.score_only:
        for m in models:
            if m == "rules":
                continue
            try:
                preflight(base.rstrip("/"), m, args.only_loaded, set(args.allow.split(",")))
            except requests.RequestException as exc:
                raise SystemExit("server unreachable: " + scrub(f"{type(exc).__name__}")) from None
            run_calls(m, sets, base.rstrip("/"), args.workers, args.limit, args.timeout, TAG[0], args.robust)
    rep = score(models, sets)
    rep["where"] = "local CPU (laptop)" if args.local else "CISUC server (GPU)"
    rep["prompt_tag"] = TAG[0]
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or "_".join(m.replace(":", "-") for m in models)
    text = json.dumps(rep, indent=1, ensure_ascii=False)
    guard(text)
    (OUT / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    for m, r in rep["models"].items():
        for s, v in r.items():
            print(m, s, {k: v.get(k) for k in ("intent_accuracy", "topics_micro", "entities_resolved",
                                              "constraints_exact_retrieval_items", "false_refusal")
                         if k in v}, (v.get("all") or {}).get("outcome_accuracy"), (v.get("calls") or {}))


if __name__ == "__main__":
    main()
