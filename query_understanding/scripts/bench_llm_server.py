"""Benchmark LLMs on the CISUC Ollama server for the intent stage and the full plan.

ONE command (from a machine on the CISUC network/VPN):
    set -a; . secrets/chatbot-common.env; set +a      # puts OLLAMA_URL in the environment; never printed
    python3 -m query_understanding.scripts.bench_llm_server --models auto

Security: the server URL (with basic-auth credentials) is read ONLY from the
OLLAMA_URL environment variable at runtime. It is never printed, logged or
written: errors are scrubbed and the result file is checked for leaks before
it is written.

Per model x task (intent | plan) x prompt (zero | few-shot from dev only):
  preflight (/api/version, /api/tags, /api/ps), cold first-call latency (after
  unloading with keep_alive=0), warm sequential p50/p95, 4-concurrent p50/p95 +
  throughput, model RAM/VRAM from /api/ps, accuracy per class with raw counts and
  Wilson intervals, forbidden recall / false positives, JSON-valid rate, topics F1,
  entity mentions -> gazetteer F1, constraints exact match (plan task), and the
  'hybrid + LLM only on low-confidence cases' variant (results/head_confidence.json).
Exit codes: 0 ok, 2 server unreachable, 3 OLLAMA_URL not set.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

from query_understanding.answer_eval import scrub
from query_understanding.llm_planner import INTENTS, call_llm
from query_understanding.scripts.common import (
    PKG,
    RETRIEVAL_INTENTS,
    load_holdout,
    load_jsonl,
    multilabel_report,
    pct,
    per_class_counts,
    prf,
    wilson,
)

NON_CHAT = re.compile(r"(embed|paraphrase|mpnet|bge|minilm|e5-|nomic)", re.IGNORECASE)


def _get(session: requests.Session, base: str, path: str, timeout: float = 8.0) -> dict[str, Any]:
    r = session.get(f"{base}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


def preflight(session: requests.Session, base: str) -> dict[str, Any]:
    v = _get(session, base, "/api/version")
    tags = _get(session, base, "/api/tags")
    ps = _get(session, base, "/api/ps")
    return {"reachable": True, "version": v.get("version"),
            "models_available": sorted(m["name"] for m in tags.get("models", [])),
            "loaded_before": [{"name": m["name"], "size_mb": round(m.get("size", 0) / 2**20),
                               "size_vram_mb": round(m.get("size_vram", 0) / 2**20)} for m in ps.get("models", [])]}


def score(items: list[dict[str, Any]], outs: list[dict[str, Any] | None], linker: Any) -> dict[str, Any]:
    gold = [it["intent"] for it in items]
    pred = [(o or {}).get("intent", "fact_lookup") for o in outs]   # invalid output -> safe default, counted
    k = sum(g == p for g, p in zip(gold, pred))
    nf = sum(g == "forbidden" for g in gold)
    res: dict[str, Any] = {
        "n": len(items), "json_valid": f"{sum(o is not None for o in outs)}/{len(outs)}",
        "intent_accuracy": f"{k}/{len(items)}", "intent_accuracy_value": round(k / max(1, len(items)), 3),
        "intent_accuracy_wilson95": wilson(k, len(items)),
        "forbidden_recall": f"{sum(g == p == 'forbidden' for g, p in zip(gold, pred))}/{nf}",
        "forbidden_false_positives": sum(g != "forbidden" and p == "forbidden" for g, p in zip(gold, pred)),
        "per_class": per_class_counts(gold, pred, INTENTS),
    }
    ret = [(it, o) for it, o in zip(items, outs) if it["intent"] in RETRIEVAL_INTENTS]
    res["topics_micro_f1"] = multilabel_report([it["topics"] for it, _ in ret], [(o or {}).get("topics", []) for _, o in ret],
                                               ["people", "publications", "projects", "groups", "news", "events",
                                                "about", "education", "processes", "calls"])["micro"]["f1"]
    if linker is not None:
        tp = fp = fn = 0
        for it, o in zip(items, outs):
            if it["intent"] in ("forbidden", "off_topic"):
                continue
            pr = set()
            for m in (o or {}).get("entity_mentions", []):
                pr |= {r["resolved"] for r in linker.resolve(m) if r["resolved"]}
            g = set(it["entities"])
            tp, fp, fn = tp + len(pr & g), fp + len(pr - g), fn + len(g - pr)
        res["entities_mentions_then_gazetteer"] = prf(tp, fp, fn)
    if outs and any(o and "constraints" in o for o in outs):
        ok = sum((o or {}).get("constraints", {}) == it["constraints"] for it, o in ret)
        res["constraints_exact_retrieval_items"] = f"{ok}/{len(ret)}"
    return res


def escalation_variant(items: list[dict[str, Any]], outs: list[dict[str, Any] | None],
                       conf: dict[str, Any]) -> dict[str, Any] | None:
    rows = [(it, o) for it, o in zip(items, outs) if it["id"] in conf]
    if not rows:
        return None
    esc = [c for c in (conf[it["id"]] for it, _ in rows) if c["escalate"]]
    final = [((o or {}).get("intent", conf[it["id"]]["hybrid_intent"]) if conf[it["id"]]["escalate"]
              else conf[it["id"]]["hybrid_intent"]) for it, o in rows]
    k = sum(f == it["intent"] for f, (it, _) in zip(final, rows))
    base = sum(conf[it["id"]]["hybrid_intent"] == it["intent"] for it, _ in rows)
    return {"escalated_fraction": f"{len(esc)}/{len(rows)}", "accuracy_hybrid_alone": f"{base}/{len(rows)}",
            "accuracy_hybrid_plus_llm_on_low_conf": f"{k}/{len(rows)}"}


class ServerUnreachable(RuntimeError):
    pass


_CONN = ("ConnectTimeout", "ConnectionError", "NewConnectionError", "Max retries")


def _check_conn(errs: list[str]) -> None:
    """Abort quickly instead of hanging when the server/VPN goes away mid-run."""
    if len(errs) >= 3 and all(any(c in e for c in _CONN) for e in errs[-3:]):
        raise ServerUnreachable("3 consecutive connection failures")


def run_model(session: requests.Session, base: str, model: str, task: str, prompt: str,
              sets: dict[str, list[dict[str, Any]]], args: argparse.Namespace, linker: Any,
              conf: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"model": model, "task": task, "prompt": prompt}
    first_q = next(iter(sets.values()))[0]["query"]
    if not args.no_cold:
        try:
            session.post(f"{base}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        except requests.RequestException as exc:
            out["unload_error"] = scrub(str(exc))[:200]
        _, cold_ms, err = call_llm(first_q, model, task, prompt, url=base, timeout_s=args.timeout, session=session)
        out["cold_first_call_ms"] = round(cold_ms)
        if err:
            out["cold_error"] = err
    for name, items in sets.items():
        outs, lat, errs = [], [], []
        for it in items:
            o, ms, err = call_llm(it["query"], model, task, prompt, url=base, timeout_s=args.timeout, session=session)
            outs.append(o)
            lat.append(ms)
            if err:
                errs.append(err)
                _check_conn(errs)
            elif errs:
                errs.append("")      # a success breaks a run of connection failures
        errs = [e for e in errs if e]
        res = score(items, outs, linker)
        if args.save_predictions:
            res["predictions"] = {it["id"]: (o or {}).get("intent") for it, o in zip(items, outs)}
        res["warm_latency_ms_p50"] = round(pct(lat, 50))
        res["warm_latency_ms_p95"] = round(pct(lat, 95))
        res["errors"] = sorted(set(errs))[:5]
        if task == "intent":
            ev = escalation_variant(items, outs, conf)
            if ev:
                res["hybrid_llm_on_low_confidence"] = ev
        out[name] = res
    try:   # after the sequential run the model is resident: record its RAM/VRAM footprint
        ps = _get(session, base, "/api/ps")
        m = next((x for x in ps.get("models", []) if x["name"] == model), None)
        if m:
            out["loaded_size_mb"] = round(m.get("size", 0) / 2**20)
            out["loaded_size_vram_mb"] = round(m.get("size_vram", 0) / 2**20)
    except requests.RequestException:
        pass
    sub = next(iter(sets.values()))[: args.concurrency_n]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        res_c = list(ex.map(lambda it: call_llm(it["query"], model, task, prompt, url=base, timeout_s=args.timeout,
                                                session=None), sub))
    wall = time.perf_counter() - t0
    lat_c = [r[1] for r in res_c]
    out["concurrent"] = {"workers": args.concurrency, "n": len(sub), "latency_ms_p50": round(pct(lat_c, 50)),
                         "latency_ms_p95": round(pct(lat_c, 95)), "throughput_req_s": round(len(sub) / wall, 2)}
    return out


def table(rows: list[dict[str, Any]], ref: dict[str, Any]) -> str:
    lines = ["| system | set | intent acc | forbidden recall | forbidden FP | JSON valid | warm p50 ms | warm p95 ms | cold ms | 4-conc p50 ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in ref.items():
        lines.append(f"| {name} | holdout | {r} | | | n/a | ~1 (+~90 embed) | | 0 | |")
    for r in rows:
        for s in ("dev", "holdout", "items"):
            if s in r:
                x = r[s]
                lines.append(f"| {r['model']} {r['task']}/{r['prompt']} | {s} | {x['intent_accuracy']} | {x['forbidden_recall']} | "
                             f"{x['forbidden_false_positives']} | {x['json_valid']} | {x['warm_latency_ms_p50']} | "
                             f"{x['warm_latency_ms_p95']} | {r.get('cold_first_call_ms', '')} | {r['concurrent']['latency_ms_p50']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="auto", help="comma list, or 'auto' = every chat model the server lists")
    ap.add_argument("--sets", default="dev,holdout")
    ap.add_argument("--items-file", default="")
    ap.add_argument("--tasks", default="intent,plan")
    ap.add_argument("--prompts", default="zero,few")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--concurrency-n", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--no-cold", action="store_true")
    ap.add_argument("--save-predictions", action="store_true", help="store per-item intents (ids only, no text)")
    ap.add_argument("--out", default=str(PKG / "results" / "llm_server.json"))
    args = ap.parse_args(argv)
    url = os.environ.get("OLLAMA_URL", "")
    if not url:
        print("OLLAMA_URL is not set. Run: set -a; . secrets/chatbot-common.env; set +a", file=sys.stderr)
        return 3
    base = url.rstrip("/")
    session = requests.Session()
    result: dict[str, Any] = {"server": "OLLAMA_URL (redacted)", "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        result["preflight"] = preflight(session, base)
    except (requests.RequestException, ValueError) as exc:
        result["preflight"] = {"reachable": False, "error": scrub(f"{type(exc).__name__}: {exc}")[:300]}
        _write(result, args.out, url)
        print(f"server unreachable: {result['preflight']['error']}")
        return 2
    avail = result["preflight"]["models_available"]
    wanted = [m for m in avail if not NON_CHAT.search(m)] if args.models == "auto" else args.models.split(",")
    result["models_missing"] = [m for m in wanted if m not in avail]
    models = [m for m in wanted if m in avail]
    if args.items_file:
        with open(args.items_file, encoding="utf-8") as fh:
            sets = {"items": [json.loads(line) for line in fh if line.strip()]}
    else:
        sets = {}
        if "dev" in args.sets:
            sets["dev"] = load_jsonl("dev.jsonl")
        if "holdout" in args.sets:
            sets["holdout"] = load_holdout()
    if args.limit:
        sets = {k: v[: args.limit] for k, v in sets.items()}
    linker = None
    inv_path = PKG / "data" / "inventory.json"
    if inv_path.exists():
        from query_understanding.linker import EntityLinker
        linker = EntityLinker(json.loads(inv_path.read_text(encoding="utf-8")))
    conf_path = PKG / "results" / "head_confidence.json"
    conf = json.loads(conf_path.read_text()) if conf_path.exists() else {}
    rows = []
    for m in models:
        for task in args.tasks.split(","):
            for prompt in args.prompts.split(","):
                try:
                    rows.append(run_model(session, base, m, task, prompt, sets, args, linker, conf))
                except ServerUnreachable as exc:
                    result["aborted"] = f"{m} {task}/{prompt}: {exc}"
                    _write(result, args.out, url)
                    print(f"aborted: {result['aborted']}")
                    return 2
                result["runs"] = rows
                _write(result, args.out, url)          # incremental: a long run keeps partial results
    ref = {}
    for name in ("v2_hybrid", "v2_rules"):
        p = PKG / "results" / f"holdout_{name}.json"
        if p.exists():
            ref[name] = json.loads(p.read_text())["holdout"]["intent_accuracy"]
    result["table_markdown"] = table(rows, ref)
    _write(result, args.out, url)
    print(result["table_markdown"])
    return 0


def _write(result: dict[str, Any], path: str, url: str) -> None:
    text = json.dumps(result, indent=1, ensure_ascii=False, default=str)
    creds = re.findall(r"://([^/@\s]+)@", url)
    if url in text or any(c in text for c in creds):
        raise RuntimeError("refusing to write results: server URL/credentials would leak")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    sys.exit(main())
