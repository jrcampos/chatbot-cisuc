"""
Query understanding in the Orchestrator.

QU_MODE
  off     the Base path: keyword extraction + source tag (recuperar_contexto in orchestrator.py).
  on      the plan drives the answer: fixed answers and clarification questions without retrieval,
          sets and relations from the entity index, topic matching inside a set, entity-filtered
          retrieval for evidence, the funding calls searched with the research profile of the
          named group/person, and a per-intent generation temperature.

The entity index (GET /entities on the RAG) is loaded in a background thread at start-up, and the
linker is built from it; until then, and whenever the planner returns no plan (the model is slow,
down, or not Ollama), the Base path answers. No user text is logged unless QU_LOG_QUERY_TEXT=true.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests
import yaml

from query_understanding.config import CONFIG_DIR, load_config
from query_understanding.entity_store import EntityStore
from query_understanding.extractor import OllamaExtractor
from query_understanding.inventory import inventory_from_index
from query_understanding.linker import EntityLinker
from query_understanding.planner import Planner, plan_failure
from query_understanding.structured import Budget, StructuredPlan, compile_plan
from query_understanding.text import normalize

QU_MODES = ("off", "on")


@dataclass(frozen=True)
class QUSettings:
    mode: str
    model: str
    timeout_s: float
    log_query_text: bool
    provider: str
    rag_base_url: str
    budget: Budget

    @classmethod
    def from_env(cls) -> QUSettings:
        mode = os.environ["QU_MODE"].strip().lower()
        if mode not in QU_MODES:
            raise ValueError(f"QU_MODE must be one of {QU_MODES}, got {mode!r}")
        timeout_s = float(os.environ["QU_TIMEOUT_S"])
        if not 0.1 <= timeout_s <= 30:
            raise ValueError("QU_TIMEOUT_S must be between 0.1 and 30 seconds")
        return cls(
            mode=mode,
            model=os.environ["QU_MODEL"],
            timeout_s=timeout_s,
            log_query_text=os.environ["QU_LOG_QUERY_TEXT"].strip().lower() == "true",
            provider=os.environ["LLM_PROVIDER"].strip().lower(),
            rag_base_url=os.environ["RAG_API_URL"].rsplit("/", 1)[0],
            budget=Budget(
                max_rows=int(os.environ["QU_FACT_MAX_ROWS"]),
                max_fact_tokens=int(os.environ["QU_FACT_MAX_TOKENS"]),
                evidence_entities=int(os.environ["QU_EVIDENCE_ENTITIES"]),
                top_k=int(os.environ["RAG_TOP_K"]),
            ),
        )


class QueryUnderstanding:
    def __init__(self, settings: QUSettings, ollama_url: str | None = None) -> None:
        self.s = settings
        self.cfg = load_config()
        self._ollama_url = ollama_url
        self.planner: Planner | None = None
        self.store: EntityStore | None = None
        self.error: str | None = None
        self._salt = secrets.token_hex(8)

    # ------------------------------------------------------------------ start-up
    def build(self) -> None:
        r = requests.get(f"{self.s.rag_base_url}/entities", timeout=120)
        r.raise_for_status()
        self.build_from_index(r.json()["index"])

    def build_from_index(self, index: dict[str, Any]) -> None:
        """The linker, the entity store and the planner from an entity index. Also used offline, with the
        index file, by tests/diagnostics/eval_planner.py: the same construction as in the service."""
        if not index.get("people"):
            raise RuntimeError("empty entity index from RAG")
        el = self.cfg["entity_linking"]
        linker = EntityLinker(inventory_from_index(index, self.cfg), self.cfg["entity_types"],
                              accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                              ambiguity_margin=el["ambiguity_margin"], min_margin=el["min_margin"],
                              policy=el["policy"])
        extractor = None
        if self.s.provider == "ollama" and self.s.model:
            extractor = OllamaExtractor(self.cfg, self.s.model, url=self._ollama_url, timeout_s=self.s.timeout_s)
        with (CONFIG_DIR / "taxonomy.yaml").open(encoding="utf-8") as fh:
            taxonomy = yaml.safe_load(fh)
        self.store = EntityStore(index, taxonomy, programmes=self.cfg["programmes"])
        self.planner = Planner(self.cfg, linker, extractor)
        print(f"[QU] pronto: modo={self.s.mode} modelo={self.s.model or '-'} "
              f"entidades={index.get('counts')}", flush=True)

    def start(self, retries: int = 30, delay_s: float = 10.0) -> threading.Thread:
        def run() -> None:
            for attempt in range(1, retries + 1):
                try:
                    self.build()
                    self.error = None
                    return
                except Exception as exc:  # noqa: BLE001 - keep retrying; the Base path answers meanwhile
                    self.error = type(exc).__name__
                    print(f"[QU] a aguardar o RAG (tentativa {attempt}/{retries}): {type(exc).__name__}", flush=True)
                    time.sleep(delay_s)
        t = threading.Thread(target=run, name="qu-build", daemon=True)
        t.start()
        return t

    @property
    def ready(self) -> bool:
        return self.planner is not None and self.store is not None

    # ------------------------------------------------------------------ request path
    def plan(self, query: str) -> dict[str, Any] | None:
        if self.planner is None:
            return None
        try:
            return self.planner.plan(query)
        except Exception as exc:  # noqa: BLE001 - query understanding never takes the request down
            plan_failure.set("planner_error")
            print(f"[QU] erro no planeamento: {type(exc).__name__}", flush=True)
            return None

    def compile(self, plan: dict[str, Any], calls_enabled: bool) -> StructuredPlan:
        if self.store is None:
            raise RuntimeError("entity index not loaded")
        return compile_plan(plan, self.store, self.s.budget, calls_enabled=calls_enabled)

    def direct_answer(self, plan: dict[str, Any]) -> str | None:
        """Refusal / decline / clarification text for intents that do not retrieve."""
        spec = self.cfg["intents"][plan["intent"]]
        if spec.get("retrieval"):
            return None
        if plan.get("clarify"):
            return plan["clarify"]["question"]
        tpl = spec.get("template")
        if tpl:
            return tpl.get(plan["lang"], tpl[self.cfg["default_language"]])
        return self.cfg["clarify_templates"]["generic"][plan["lang"]]

    def temperature(self, plan: dict[str, Any]) -> float:
        return float(self.cfg["intents"][plan["intent"]]["temperature"])

    def notes(self, plan: dict[str, Any]) -> str:
        """Instructions for the answer model that do not come from the structured index."""
        out = []
        if len(plan.get("clauses") or []) > 1:
            out.append("The message asks several things; answer each part: "
                       + " | ".join(f"({i}) {c['text']}" for i, c in enumerate(plan["clauses"], 1)))
        amb = [e["name"] for e in plan.get("entities", []) if e.get("ambiguous")]
        if amb:
            out.append("Several people match these names; say which one each fact refers to: " + "; ".join(amb))
        if plan.get("unapplied_constraints"):
            out.append("These conditions could not be applied as filters; say so if they matter: "
                       + ", ".join(plan["unapplied_constraints"]))
        return ("Notes for the answer:\n- " + "\n- ".join(out)) if out else ""

    # ------------------------------------------------------------------ logging
    def log_record(self, plan: dict[str, Any], query: str, mode: str, plan_ms: float,
                   sp: StructuredPlan | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "qu_mode": mode, "qhash": hashlib.sha256((self._salt + normalize(query)).encode()).hexdigest()[:16],
            "qlen": len(query), "lang": plan.get("lang"), "intent": plan["intent"], "operation": plan.get("operation"),
            "topics": plan.get("topics", []),
            "entities": [{"id": e["id"], "type": e["type"], "ambiguous": bool(e.get("ambiguous"))}
                         for e in plan.get("entities", [])],
            "clauses": [{"mode": c.mode, "target": c.target, "n": len(c.ids), "exact": c.exact}
                        for c in (sp.clauses if sp else [])],
            "calls_profile": bool(sp and sp.calls_query),
            "extractor": plan.get("extractor", {}),
            "plan_ms": round(plan_ms, 1),
        }
        if self.s.log_query_text:
            rec["query"] = query[:500]
        return rec

    def log(self, plan: dict[str, Any], query: str, mode: str, plan_ms: float, sp: StructuredPlan | None = None) -> None:
        print("[QU_PLAN] " + json.dumps(self.log_record(plan, query, mode, plan_ms, sp), ensure_ascii=False), flush=True)
