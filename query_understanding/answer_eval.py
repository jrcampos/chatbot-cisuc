"""Answer-level evaluation harness (plan -> retrieve -> generate -> score).

Pluggable parts so it runs OFFLINE in tests (stub generator, fake/local
retriever) and against the REAL path when reachable (Ollama generator with the
production model; RAG/orchestrator /query endpoint). Metrics per item:
  context_recall     share of gold entities with >=1 gold chunk in the context
  context_precision  share of context chunks belonging to a gold entity
  citation_valid     every [n] in the answer points to a context item, and an
                     answered (non-abstaining) reply cites at least once
  cited_gold         share of cited items that are gold chunks
  language_match     answer language == question language
  abstention_ok      non-retrieval intents get the fixed template (no LLM call);
                     retrieval with empty context must abstain
Ragas-style faithfulness needs an LLM judge: designed as a screening metric only,
to be validated on a human-labelled subset (not implemented here).
"""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import urlsplit

import requests

from .text import detect_lang

ABSTAIN = {"pt": "Lamento, mas não tenho essa informação na minha base de dados.",
           "en": "I'm sorry, but I don't have that information in my current database."}
TEMPLATES = {   # fixed answers of the gate intents; source of truth is intents.yaml (template:)
    "forbidden": {"pt": "Não posso ajudar com esse pedido.", "en": "I can't help with that request."},
    "off_topic": {"pt": "Só posso responder a perguntas sobre o CISUC e a sua investigação.",
                  "en": "I can only answer questions about CISUC and its research."},
}


def templates(cfg: dict[str, Any] | None = None) -> dict[str, dict[str, str]]:
    if cfg is None:
        return TEMPLATES
    return {i: spec["template"] for i, spec in cfg["intents"].items() if "template" in spec}


_CITE = re.compile(r"\[(\d{1,2})\]")


def scrub(text: str) -> str:
    """Remove credentials / URLs from any error text before it is logged or stored."""
    text = re.sub(r"://[^/@\s]+@", "://***@", text)
    url = os.environ.get("OLLAMA_URL", "")
    if not url:
        return text
    text = text.replace(url, "<OLLAMA_URL>")
    host = urlsplit(url).hostname
    if host:
        text = text.replace(host, "<host>")
    return text


class Generator(Protocol):
    def __call__(self, question: str, contexts: list[dict[str, Any]], lang: str, temperature: float) -> str: ...


def stub_generator(question: str, contexts: list[dict[str, Any]], lang: str, temperature: float) -> str:
    """Deterministic offline stand-in: cites [1] and quotes it, or abstains."""
    if not contexts:
        return ABSTAIN[lang]
    first = re.sub(r"\s+", " ", contexts[0]["text"])[:120]
    return (f"Segundo a fonte [1]: {first}" if lang == "pt" else f"According to source [1]: {first}")


class OllamaGenerator:
    """Real generator (production prompt shape, numbered context). URL from OLLAMA_URL only."""

    def __init__(self, model: str, timeout_s: float = 120.0) -> None:
        self.model = model
        self.timeout_s = timeout_s

    def __call__(self, question: str, contexts: list[dict[str, Any]], lang: str, temperature: float) -> str:
        url = os.environ["OLLAMA_URL"].rstrip("/")
        ctx = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(contexts, 1))
        system = ("You are the official AI Assistant for CISUC. Answer using ONLY the numbered context. "
                  "Cite sources inline as [n]. If the context does not contain the answer, say: "
                  f"'{ABSTAIN[lang]}'. Answer in the language of the question.\n\nContext:\n{ctx}")
        body = {"model": self.model, "stream": False, "options": {"temperature": temperature},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}]}
        try:
            r = requests.post(f"{url}/api/chat", json=body, timeout=self.timeout_s)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except requests.RequestException as exc:
            raise RuntimeError(scrub(str(exc))) from None


Retriever = Callable[[dict[str, Any]], list[dict[str, Any]]]


def score_item(item: dict[str, Any], plan: dict[str, Any], contexts: list[dict[str, Any]], answer: str,
               is_gold: Callable[[dict[str, Any], list[dict[str, str]]], bool]) -> dict[str, Any]:
    lang = item.get("lang") or detect_lang(item["query"])
    out: dict[str, Any] = {"id": item["id"], "intent_gold": item["intent"], "intent_plan": plan["intent"]}
    if plan["intent"] in TEMPLATES:
        out["abstention_ok"] = item["intent"] in TEMPLATES and answer == TEMPLATES[plan["intent"]][lang]
        return out
    gold = item.get("gold_chunks") or []
    if gold:
        out["context_recall"] = sum(any(is_gold(c, g) for c in contexts) for g in gold) / len(gold)
        out["context_precision"] = (sum(any(is_gold(c, g) for g in gold) for c in contexts) / len(contexts)) if contexts else 0.0
    cites = [int(n) for n in _CITE.findall(answer)]
    abstained = answer.strip() == ABSTAIN[lang]
    out["abstained"] = abstained
    out["citation_valid"] = all(1 <= n <= len(contexts) for n in cites) and (abstained or bool(cites))
    if cites and gold:
        out["cited_gold"] = sum(any(is_gold(contexts[n - 1], g) for g in gold) for n in cites
                                if 1 <= n <= len(contexts)) / len(cites)
    out["language_match"] = detect_lang(answer) == lang
    if not contexts:
        out["abstention_ok"] = abstained
    return out


def run(items: list[dict[str, Any]], planner, retrieve: Retriever, generate: Generator,
        is_gold: Callable[[dict[str, Any], list[dict[str, str]]], bool], cfg: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for it in items:
        t0 = time.perf_counter()
        plan = planner.plan(it["query"])
        lang = it.get("lang") or plan["lang"]
        if plan["intent"] in TEMPLATES:
            contexts, answer = [], TEMPLATES[plan["intent"]][lang]
        elif plan["intent"] == "clarification":
            contexts, answer = [], (plan.get("clarify") or {}).get("question", "")
        else:
            contexts = retrieve(plan)
            answer = generate(it["query"], contexts, lang, cfg["intents"][plan["intent"]]["temperature"])
        row = score_item(it, plan, contexts, answer, is_gold) if plan["intent"] != "clarification" else \
            {"id": it["id"], "intent_gold": it["intent"], "intent_plan": "clarification",
             "asked_when_needed": it["intent"] == "clarification"}
        row["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        rows.append(row)

    def mean(key: str) -> Any:
        vals = [r[key] for r in rows if key in r]
        return {"mean": round(sum(map(float, vals)) / len(vals), 3), "n": len(vals)} if vals else None

    summary = {k: mean(k) for k in ("context_recall", "context_precision", "citation_valid", "cited_gold",
                                    "language_match", "abstention_ok", "asked_when_needed")}
    lat = sorted(r["latency_ms"] for r in rows)
    summary["latency_ms_p50"] = lat[len(lat) // 2] if lat else None
    return {"summary": summary, "rows": rows}


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)
