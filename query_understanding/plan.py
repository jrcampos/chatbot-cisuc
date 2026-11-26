"""Plan contract: ONE flat JSON object per user message.

Guarantees enforced here (in code, not by prompt):
- size and depth limits are checked BEFORE schema validation (cheap DoS guard);
- JSON-schema validation with additionalProperties:false everywhere, so a
  sub-query can never carry its own intent/topics/sub_queries (no nesting);
- hard cap on sub-queries (oversized plans are rejected, not truncated);
- cross-field rules: entity refs must resolve, sources must exist and be
  available, non-retrieval intents carry zero sub-queries;
- any failure -> caller uses ``fallback_plan`` (= today's single search path).
"""
from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator

from .text import detect_lang, sanitize_query


class PlanError(ValueError):
    pass


def json_depth(obj: Any) -> int:
    if isinstance(obj, dict):
        return 1 + max((json_depth(v) for v in obj.values()), default=0)
    if isinstance(obj, list):
        return 1 + max((json_depth(v) for v in obj), default=0)
    return 0


def _schema_with_limits(cfg: dict[str, Any]) -> dict[str, Any]:
    schema = json.loads(json.dumps(cfg["_schema"]))
    lim = cfg["limits"]
    props = schema["properties"]
    props["sub_queries"]["maxItems"] = lim["max_sub_queries"]
    props["entities"]["maxItems"] = lim["max_entities"]
    props["topics"]["maxItems"] = lim["max_topics"]
    props["query"]["maxLength"] = lim["max_query_chars"]
    props["sub_queries"]["items"]["properties"]["text"]["maxLength"] = lim["max_subquery_chars"]
    return schema


def validate_plan(plan: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    lim = cfg["limits"]
    if not isinstance(plan, dict):
        raise PlanError("plan must be a JSON object")
    # depth 1 = plan, 2 = sub_queries list, 3 = item, 4 = filters, 5 = list value in filters
    depth = json_depth(plan)
    if depth > lim["max_json_depth"] + 1:
        raise PlanError(f"plan depth {depth} exceeds max_json_depth")
    errors = sorted(Draft202012Validator(_schema_with_limits(cfg)).iter_errors(plan), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.path) or "<root>"
        raise PlanError(f"schema: {where}: {e.message[:200]}")

    intent_spec = cfg["intents"][plan["intent"]]
    if not intent_spec["retrieval"] and plan["sub_queries"]:
        raise PlanError(f"intent {plan['intent']} has retrieval:false but plan has sub_queries")
    refs = {e["ref"] for e in plan["entities"]}
    if len(refs) != len(plan["entities"]):
        raise PlanError("duplicate entity ref")
    ids = [sq["id"] for sq in plan["sub_queries"]]
    if len(set(ids)) != len(ids):
        raise PlanError("duplicate sub_query id")
    for sq in plan["sub_queries"]:
        src = cfg["sources"].get(sq["source"])
        if src is None:
            raise PlanError(f"unknown source {sq['source']}")
        if not src["available"]:
            raise PlanError(f"source {sq['source']} is unavailable")
        for r in sq["entity_refs"]:
            if r not in refs:
                raise PlanError(f"dangling entity_ref {r}")
    c = plan["constraints"]
    if "year_from" in c and "year_to" in c and c["year_from"] > c["year_to"]:
        raise PlanError("year_from > year_to")
    return plan


def parse_plan_json(raw: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Parse untrusted planner output (e.g. from an LLM) and validate it."""
    if not isinstance(raw, str):
        raise PlanError("plan payload must be text")
    if len(raw.encode("utf-8")) > cfg["limits"]["max_plan_bytes"]:
        raise PlanError("plan exceeds max_plan_bytes")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PlanError(f"malformed JSON: {exc.msg}") from exc
    return validate_plan(obj, cfg)


def fallback_plan(query: str, cfg: dict[str, Any], reason: str = "fallback") -> dict[str, Any]:
    """Safe plan equivalent to today's production path: one unfiltered hybrid search."""
    q = sanitize_query(query)
    text = q[: cfg["limits"]["max_subquery_chars"]] or "CISUC"
    return {
        "version": 1,
        "query": q[: cfg["limits"]["max_query_chars"]],
        "lang": detect_lang(q),
        "intent": cfg["default_intent"],
        "intent_confidence": 0.0,
        "entities": [],
        "topics": [],
        "constraints": {},
        "sub_queries": [{"id": "q1", "source": "cisuc.all", "text": text, "filters": {}, "entity_refs": []}],
        "fallback": True,
        "notes": [reason[:200]],
    }
