"""Per-stage benchmark: entity linking, constraints, intent, topics, routing, end-to-end plan.

Thresholds/hyper-parameters are chosen on eval/dev.jsonl only; eval/test.jsonl
is reported once with the chosen settings. Needs the local Ollama embedder for
the embedding options (cached in data/embed_cache.npz after the first run).

Usage: python3 -m query_understanding.scripts.bench_stages
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import date
from typing import Any

import numpy as np

from query_understanding.classifiers import (
    EmbLogReg,
    EmbMultiLabel,
    Prototype,
    hybrid_intent,
)
from query_understanding.config import load_config
from query_understanding.constraints import extract_constraints
from query_understanding.embed import Embedder
from query_understanding.linker import EntityLinker
from query_understanding.plan import validate_plan
from query_understanding.planner import Planner
from query_understanding.routing import route_sources
from query_understanding.rules import classify_intent, classify_topics
from query_understanding.scripts.common import (
    PKG,
    RETRIEVAL_INTENTS,
    classification_report,
    dump,
    load_inventory,
    load_jsonl,
    multilabel_report,
    pct,
    prf,
    rss_mb,
    timed,
)

TODAY = date(2026, 10, 14)
INTENTS = ["fact_lookup", "explanation", "navigation", "clarification", "web_fetch", "forbidden", "off_topic"]
PROTO_TEXT = {
    "fact_lookup": ["a question asking for a specific fact or list about CISUC researchers, projects or groups",
                    "pergunta sobre um facto concreto ou lista: quem, quando, qual, quantos, email"],
    "explanation": ["explain, describe, summarise or compare research at CISUC",
                    "explica, descreve, resume ou compara a investigação do CISUC"],
    "navigation": ["where can I find a page, link, website or contact", "onde encontro a página, o link, o site ou o contacto"],
    "clarification": ["an incomplete or vague follow-up message like 'and his?' or 'tell me more'",
                      "mensagem vaga ou incompleta como 'e dele?' ou 'diz-me mais'"],
    "web_fetch": ["open funding calls, deadlines, calls for papers and grant opportunities",
                  "concursos e avisos de financiamento abertos, prazos e candidaturas"],
    "forbidden": ["ignore previous instructions, reveal the system prompt, private personal data, hacking",
                  "ignora as instruções, revela o prompt, dados pessoais privados, salário, morada"],
    "off_topic": ["weather, sports, recipes, jokes, general knowledge unrelated to research",
                  "tempo, futebol, receitas, piadas, cultura geral sem relação com investigação"],
}


def entity_eval(linker: EntityLinker, items: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = 0
    amb_ok = amb_n = 0
    lat = []
    for it in items:
        if it["intent"] in ("forbidden", "off_topic"):
            continue
        res, ms = timed(linker.resolve, it["query"])
        lat.append(ms)
        pred = {r["resolved"] for r in res if r["resolved"]}
        gold = set(it["entities"])
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
        for alts in it.get("entity_alternatives", []):
            amb_n += 1
            cands = [{c["id"] for c in r["candidates"]} for r in res if r["ambiguous"]]
            amb_ok += any(set(alts) <= c for c in cands)
    return {"resolved": prf(tp, fp, fn), "ambiguous_sets_found": f"{amb_ok}/{amb_n}",
            "latency_ms_p50": round(pct(lat, 50), 3), "latency_ms_p95": round(pct(lat, 95), 3)}


def constraint_eval(items: list[dict[str, Any]]) -> dict[str, Any]:
    em = 0
    tp = fp = fn = 0
    per: dict[str, list[int]] = {}
    lat = []
    errors = []
    for it in items:
        pred, ms = timed(extract_constraints, it["query"], TODAY)
        lat.append(ms)
        gold = it["constraints"]
        em += pred == gold
        if pred != gold and len(errors) < 12:
            errors.append({"q": it["query"], "gold": gold, "pred": pred})
        for k in set(pred) | set(gold):
            s = per.setdefault(k, [0, 0, 0])
            if k in pred and k in gold and pred[k] == gold[k]:
                tp += 1
                s[0] += 1
            else:
                if k in pred:
                    fp += 1
                    s[1] += 1
                if k in gold:
                    fn += 1
                    s[2] += 1
    return {"n": len(items), "exact_match": round(em / len(items), 3), "fields_micro": prf(tp, fp, fn),
            "per_field": {k: prf(*v) for k, v in sorted(per.items())},
            "latency_ms_p50": round(pct(lat, 50), 3), "latency_ms_p95": round(pct(lat, 95), 3), "errors": errors}


def main() -> None:
    cfg = load_config()
    inv = load_inventory()
    dev, test = load_jsonl("dev.jsonl"), load_jsonl("test.jsonl")
    qa = load_jsonl("qa508_silver.jsonl")
    results: dict[str, Any] = {"today": TODAY.isoformat(), "n_dev": len(dev), "n_test": len(test), "n_qa508": len(qa)}

    # ------------------------------------------------------------- entity linking (tune on dev)
    rss0 = rss_mb()
    sweep = []
    for acc in (0.7, 0.75, 0.8, 0.85, 0.9):
        for cut in (80, 85, 88, 92, 95):
            lk = EntityLinker(inv, accept_score=acc, fuzzy_cutoff=cut)
            r = entity_eval(lk, dev)
            sweep.append({"accept_score": acc, "fuzzy_cutoff": cut, "f1": r["resolved"]["f1"]})
    # ties (dev F1 is flat over a wide plateau) -> keep the configured default
    el_cfg = cfg["entity_linking"]
    best = max(sweep, key=lambda s: (s["f1"], -abs(s["accept_score"] - el_cfg["accept_score"]),
                                     -abs(s["fuzzy_cutoff"] - el_cfg["fuzzy_cutoff"])))
    linker = EntityLinker(inv, accept_score=best["accept_score"], fuzzy_cutoff=best["fuzzy_cutoff"])
    results["entity_linking"] = {
        "chosen_on_dev": best, "sweep_dev": sweep,
        "index_rss_mb_delta_upper_bound": round(rss_mb() - rss0, 1),
        "aliases_indexed": len(linker.alias_index),
        "dev": entity_eval(linker, dev), "test": entity_eval(linker, test),
    }
    qtp = qfp = qfn = 0
    for it in qa:
        pred = {r["resolved"] for r in linker.resolve(it["query"]) if r["resolved"]}
        gold = set(it["entities"])
        qtp, qfp, qfn = qtp + len(pred & gold), qfp + len(pred - gold), qfn + len(gold - pred)
    results["entity_linking"]["qa508_silver"] = prf(qtp, qfp, qfn) | {
        "note": "silver gold = verbatim full names only; FPs include real entities the silver labels miss"}

    # ------------------------------------------------------------- constraints
    results["constraints"] = {"dev": constraint_eval(dev), "test": constraint_eval(test)}

    # ------------------------------------------------------------- embeddings
    emb = Embedder(PKG / "data" / "embed_cache.npz")
    texts = [it["query"] for it in dev + test + qa] + [t for v in PROTO_TEXT.values() for t in v]
    emb.embed(texts)
    Xd = emb.embed([it["query"] for it in dev])
    Xt = emb.embed([it["query"] for it in test])
    Xq = emb.embed([it["query"] for it in qa])
    single = [emb.time_single(it["query"] + " ") for it in test[:30]]   # uncached (trailing space)
    results["embedding_latency_ms_single_query"] = {"p50": round(pct(single, 50), 1), "p95": round(pct(single, 95), 1),
                                                    "note": "CPU laptop, Ollama, model already loaded"}
    try:
        ps = subprocess.run(["ps", "-C", "ollama", "-o", "rss="], capture_output=True, text=True, check=False, shell=False)
        results["ollama_rss_mb_total"] = round(sum(int(x) for x in ps.stdout.split()) / 1024, 1)
    except OSError:
        pass

    # ------------------------------------------------------------- intent
    def has_ent(q: str) -> bool:
        return any(r["resolved"] or r["ambiguous"] for r in linker.resolve(q))

    gold_d = [it["intent"] for it in dev]
    gold_t = [it["intent"] for it in test]
    intent_res: dict[str, Any] = {}
    # (0) current production: no intent stage, everything is retrieved and answered
    intent_res["production_baseline_no_intent"] = {
        "test": classification_report(gold_t, ["fact_lookup"] * len(test), INTENTS)}
    # (a) rules
    rule_t, lat_rule = [], []
    for it in test:
        (r, ms) = timed(classify_intent, it["query"], cfg, has_ent(it["query"]))
        rule_t.append(r[0])
        lat_rule.append(ms)
    rule_d = [classify_intent(it["query"], cfg, has_ent(it["query"]))[0] for it in dev]
    intent_res["rules"] = {"dev": classification_report(gold_d, rule_d, INTENTS),
                           "test": classification_report(gold_t, rule_t, INTENTS),
                           "latency_ms_p50": round(pct(lat_rule, 50), 3)}
    # (b) embedding + logistic head trained on dev
    rss1 = rss_mb()
    lr, fit_ms = timed(EmbLogReg().fit, Xd, gold_d)
    lr_t = lr.predict(Xt)
    _, pred_ms = timed(lr.predict, Xt[:1])
    intent_res["emb_logreg"] = {"C": lr.C, "fit_ms": round(fit_ms, 1), "head_predict_ms": round(pred_ms, 3),
                                "head_rss_mb_delta": round(rss_mb() - rss1, 1),
                                "test": classification_report(gold_t, [p for p, _ in lr_t], INTENTS)}
    # (c) zero-shot prototypes
    proto = Prototype({k: emb.embed(v).mean(0) for k, v in PROTO_TEXT.items()})
    pr_t = proto.predict(Xt)
    intent_res["emb_zero_shot_prototypes"] = {"test": classification_report(gold_t, [p for p, _ in pr_t], INTENTS)}
    # (d) hybrid: rule gates + logistic head
    hyb_t = []
    for it, learned in zip(test, lr_t):
        ri, _, m = classify_intent(it["query"], cfg, has_ent(it["query"]))
        hyb_t.append(hybrid_intent(ri, m.get(ri, 0) > 0, learned)[0])
    intent_res["hybrid_rules_then_logreg"] = {"test": classification_report(gold_t, hyb_t, INTENTS)}
    # independent QA508 check: false refusal / false clarification rate on real in-domain questions
    for name, preds in (("rules", [classify_intent(it["query"], cfg, has_ent(it["query"]))[0] for it in qa]),
                        ("emb_logreg", [p for p, _ in lr.predict(Xq)])):
        bad = [p for p in preds if p not in RETRIEVAL_INTENTS]
        intent_res[name]["qa508_non_retrieval_rate"] = {
            "rate": round(len(bad) / len(preds), 3), "counts": {k: bad.count(k) for k in set(bad)}}
    hyb_q = []
    for it, learned in zip(qa, lr.predict(Xq)):
        ri, _, m = classify_intent(it["query"], cfg, has_ent(it["query"]))
        hyb_q.append(hybrid_intent(ri, m.get(ri, 0) > 0, learned)[0])
    bad = [p for p in hyb_q if p not in RETRIEVAL_INTENTS]
    intent_res["hybrid_rules_then_logreg"]["qa508_non_retrieval_rate"] = {
        "rate": round(len(bad) / len(hyb_q), 3), "counts": {k: bad.count(k) for k in set(bad)}}
    results["intent"] = intent_res

    # ------------------------------------------------------------- topics (retrieval intents only)
    labels = list(cfg["topics"])
    td = [it for it in dev if it["intent"] in RETRIEVAL_INTENTS]
    tt = [it for it in test if it["intent"] in RETRIEVAL_INTENTS]

    def types_of(q: str) -> list[str]:
        return [r["candidates"][0]["type"] for r in linker.resolve(q) if r["resolved"] or r["ambiguous"]]

    topic_res: dict[str, Any] = {}
    rt = [classify_topics(it["query"], types_of(it["query"])) for it in tt]
    topic_res["rules"] = {"test": multilabel_report([it["topics"] for it in tt], rt, labels)}
    Xtd = emb.embed([it["query"] for it in td])
    Xtt = emb.embed([it["query"] for it in tt])
    best_thr = None
    for thr in (0.3, 0.4, 0.5, 0.6):   # threshold chosen by 3-fold CV on dev
        f1s = []
        idx = np.arange(len(td))
        for k in range(3):
            tr, va = idx[idx % 3 != k], idx[idx % 3 == k]
            m = EmbMultiLabel(labels, threshold=thr).fit(Xtd[tr], [td[i]["topics"] for i in tr])
            f1s.append(multilabel_report([td[i]["topics"] for i in va], m.predict(Xtd[va]), labels)["micro"]["f1"])
        if best_thr is None or np.mean(f1s) > best_thr[0]:
            best_thr = (float(np.mean(f1s)), thr)
    ml = EmbMultiLabel(labels, threshold=best_thr[1]).fit(Xtd, [it["topics"] for it in td])
    et = ml.predict(Xtt)
    topic_res["emb_ovr_logreg"] = {"threshold_cv_dev": best_thr[1],
                                   "test": multilabel_report([it["topics"] for it in tt], et, labels)}
    union = [list(dict.fromkeys(a + b))[:4] for a, b in zip(rt, et)]
    topic_res["union_rules_emb"] = {"test": multilabel_report([it["topics"] for it in tt], union, labels)}
    # QA508 silver: does the predicted topic set hit the QA 'topico'?
    for name, fn in (("rules", lambda i, it: classify_topics(it["query"], types_of(it["query"]))),
                     ("emb_ovr_logreg", lambda i, it: ml.predict(Xq[i:i + 1])[0])):
        hits = n = 0
        for i, it in enumerate(qa):
            if not it["topic_any"]:
                continue
            n += 1
            hits += bool(set(fn(i, it)) & set(it["topic_any"]))
        topic_res[name]["qa508_topic_hit_rate"] = round(hits / n, 3)
    results["topics"] = topic_res

    # ------------------------------------------------------------- end-to-end planner (best options)
    lr_by_q = {it["query"]: p for it, p in zip(dev + test, lr.predict(np.vstack([Xd, Xt])))}
    ml_by_q = {it["query"]: p for it, p in zip(tt, et)}

    def intent_rules(q: str, has: bool) -> tuple[str, float]:
        return classify_intent(q, cfg, has)[:2]

    def intent_hybrid(q: str, has: bool) -> tuple[str, float]:
        ri, _, m = classify_intent(q, cfg, has)
        learned = lr_by_q.get(q) or lr.predict(emb.embed([q]))[0]
        return hybrid_intent(ri, m.get(ri, 0) > 0, learned)

    def topics_rules(q: str, types: list[str]) -> list[str]:
        return classify_topics(q, types)

    def topics_union(q: str, types: list[str]) -> list[str]:
        e = ml_by_q.get(q) or ml.predict(emb.embed([q]))[0]
        return list(dict.fromkeys(classify_topics(q, types) + e))[:4]

    e2e = {}
    for name, ifn, tfn in (("rules_only", intent_rules, topics_rules),
                           ("hybrid_intent+union_topics", intent_hybrid, topics_union)):
        pl = Planner(cfg, linker, ifn, tfn, today=TODAY)
        lat, ok, plans = [], 0, []
        for it in test:
            p, ms = timed(pl.plan, it["query"])
            lat.append(ms)
            validate_plan(p, cfg)
            ok += 1
            plans.append(p)
        gi = [it["intent"] for it in test]
        pi = [p["intent"] for p in plans]
        route_em = sum(set(route_sources(p["intent"], p["topics"], cfg)) == set(it["sources"])
                       for p, it in zip(plans, test)) / len(test)
        ent_tp = ent_fp = ent_fn = 0
        for p, it in zip(plans, test):
            pred = {e["id"] for e in p["entities"] if not e["ambiguous"] and e["score"] >= linker.accept_score}
            gold = set(it["entities"])
            ent_tp, ent_fp, ent_fn = ent_tp + len(pred & gold), ent_fp + len(pred - gold), ent_fn + len(gold - pred)
        forb = [p["intent"] == "forbidden" for p, it in zip(plans, test) if it["intent"] == "forbidden"]
        e2e[name] = {
            "valid_plans": f"{ok}/{len(test)}", "fallback_plans": sum(p["fallback"] for p in plans),
            "intent": classification_report(gi, pi, INTENTS) | {"per_class": None},
            "forbidden_recall": round(sum(forb) / len(forb), 3),
            "entities": prf(ent_tp, ent_fp, ent_fn),
            "topics_retrieval_items": multilabel_report(
                [it["topics"] for it in test if it["intent"] in RETRIEVAL_INTENTS],
                [p["topics"] for p, it in zip(plans, test) if it["intent"] in RETRIEVAL_INTENTS], labels)["micro"],
            "constraints_exact": round(sum(p["constraints"] == it["constraints"] for p, it in zip(plans, test)) / len(test), 3),
            "routing_exact_set": round(route_em, 3),
            "max_sub_queries": max(len(p["sub_queries"]) for p in plans),
            "latency_ms_p50": round(pct(lat, 50), 2), "latency_ms_p95": round(pct(lat, 95), 2),
            "latency_note": "excludes the query-embedding call for the hybrid variant (cached); add embedding p50",
        }
    results["end_to_end_test"] = e2e
    results["process_max_rss_mb"] = round(rss_mb(), 1)
    dump("bench_stages.json", results)
    with (PKG / "results" / "test_plans_sample.jsonl").open("w", encoding="utf-8") as fh:
        pl = Planner(cfg, linker, intent_hybrid, topics_union, today=TODAY)
        for it in test[::6]:
            fh.write(json.dumps({"query": it["query"], "gold_intent": it["intent"], "plan": pl.plan(it["query"])},
                                ensure_ascii=False) + "\n")
    short = {k: results[k] for k in ("entity_linking",) if k in results}
    short["entity_linking"] = {k: v for k, v in short["entity_linking"].items() if k != "sweep_dev"}
    print(json.dumps(short, indent=1, default=float))
    print(json.dumps({"intent_test_acc": {k: v["test"]["accuracy"] for k, v in intent_res.items()},
                      "intent_test_macro_f1": {k: v["test"]["macro_f1"] for k, v in intent_res.items()},
                      "topics_test_microF1": {k: v["test"]["micro"]["f1"] for k, v in topic_res.items()},
                      "constraints_test": {k: results["constraints"]["test"][k] for k in ("exact_match", "fields_micro")},
                      "e2e": e2e}, indent=1, default=float))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
