"""Small, hand-made inventory for single-call tests (no generated data needed)."""
from __future__ import annotations

from datetime import date
from typing import Any

from query_understanding.config import load_config
from query_understanding.inventory import generate_person_aliases
from query_understanding.linker import EntityLinker
from query_understanding.single_call import SingleCallPlanner

TODAY = date(2026, 10, 28)

PEOPLE = [(2, "Henrique Madeira", "sse"), (5, "Marco Vieira", "sse"), (90, "Raul Barbosa", "sse"),
          (2528, "Ana Boavida", "cms"), (36, "Penousal Machado", "cms"), (87, "João Carlos Cunha", "sse"),
          (2188, "João Miguel Cunha", "cms"), (11, "João Barata", "is"), (12, "João Correia", "bai"),
          (20, "Fernando Boavida", "ncs"), (24, "Paulo Simões", "ncs"), (129, "Bernardete Ribeiro", "ac"),
          (149, "Licínio Roque", "is")]
GROUPS = [("sse", "SSE", "Software and Systems Engineering", ["engenharia de software e sistemas"]),
          ("cms", "CMS", "Cognitive and Media Systems", ["sistemas cognitivos e de media"]),
          ("is", "IS", "Information Systems", ["sistemas de informacao"]),
          ("ncs", "NCS", "Laboratory of Communications and Telematics", ["laboratorio de comunicacoes e telematica"]),
          ("ac", "AC", "Adaptive Computation", ["computacao adaptativa"]),
          ("bai", "bAI", "Evolutionary and Complex Systems", [])]
PROJECTS = [(287, "AIDA: Adaptive, Intelligent and Distributed Assurance Platform", "aida", ["fct", "compete"]),
            (260, "AI4EU - A European AI On Demand Platform and Ecosystem", "ai4eu", ["h2020"]),
            (320, "ARCADIAN-IoT: Autonomous Trust, Security and Privacy Management", "arcadian iot", ["h2020"]),
            (206, "SOCIALITE - Social-Oriented Internet of Things Architecture", "socialite", ["fct"])]


def inventory() -> dict[str, Any]:
    people = [{"id": f"person:{i}", "type": "person", "name": n, "entity_name": n, "group": g,
               "aliases": generate_person_aliases(n)} for i, n, g in PEOPLE]
    groups = [{"id": f"group:{k}", "type": "group", "name": name, "entity_name": f"Group: {acr}", "acronym": acr,
               "aliases": [[name.lower(), "group_name"], [k, "acronym"]] + [[a, "group_name"] for a in extra]}
              for k, acr, name, extra in GROUPS]
    projects = [{"id": f"project:{i}", "type": "project", "name": n, "entity_name": n, "programmes": progs,
                 "aliases": [[acr, "acronym"]]} for i, n, acr, progs in PROJECTS]
    return {"people": people, "groups": groups, "projects": projects, "programmes": []}


class FakeExtractor:
    """In-process extractor: returns the scripted extraction for a message (or raises)."""
    model = "fake-model"

    def __init__(self, table: dict[str, dict[str, Any]] | None = None, error: Exception | None = None) -> None:
        self.table = table or {}
        self.error = error
        self.calls: list[str] = []

    def extract(self, q: str) -> tuple[dict[str, Any], dict[str, Any]]:
        self.calls.append(q)
        if self.error:
            raise self.error
        return self.table[q], {"latency_ms": 3.0}


def ext(intent: str = "fact_lookup", operation: str = "lookup", topics=(), entities=(), constraints=None,
        sub_queries=(), ambiguity: str = "none", confidence: str = "high") -> dict[str, Any]:
    return {"intent": intent, "operation": operation, "topics": list(topics), "entities": list(entities),
            "constraints": constraints or {}, "sub_queries": list(sub_queries), "ambiguity": ambiguity,
            "confidence": confidence}


def ent(span: str, type_: str = "person", role: str = "subject", criteria: dict | None = None) -> dict[str, Any]:
    e = {"span": span, "type": type_, "role": role}
    if criteria:
        e["criteria"] = criteria
    return e


def make_planner(extractor=None, cfg=None) -> SingleCallPlanner:
    cfg = cfg or load_config()
    inv = inventory()
    el = cfg["entity_linking"]
    linker = EntityLinker(inv, accept_score=el["accept_score"], fuzzy_cutoff=el["fuzzy_cutoff"],
                          min_margin=el["min_margin"], policy="v2", registry=cfg["entity_types"])
    return SingleCallPlanner(cfg, linker, inv, extractor, today=TODAY)
