"""Lexical cues (intents.yaml `cues`) and the policy gate built on them.

The gate runs before the model call and regardless of it: a message that fires the cues of a gate
intent (forbidden, off_topic) gets that intent's fixed answer, so a model failure can never bypass
it. The same cues correct the model's output afterwards (planner.post_call) and split a message into
clauses when the model did not.
"""
from __future__ import annotations

import re
from typing import Any

from .config import gate_intents
from .text import deobfuscate, detect_lang, normalize, sanitize_query

_FOLLOWUP = re.compile(r"^ (e|and|what about|o mesmo|same for|e quanto|and the|e o|e a|e os|e as) ")


def _compiled(cfg: dict[str, Any]) -> dict[str, dict[str, list[re.Pattern[str]]]]:
    if "_cues_compiled" not in cfg:
        cfg["_cues_compiled"] = {sec: {k: [re.compile(p) for p in v or []] for k, v in (cfg["cues"].get(sec) or {}).items()}
                                 for sec in ("intents", "topics")}
    return cfg["_cues_compiled"]


def _padded(query: str) -> str:
    return f" {normalize(query)} "


def intent_matches(query: str, cfg: dict[str, Any]) -> dict[str, int]:
    """Number of cues of each intent that fire on the message."""
    t = _padded(query)
    return {k: sum(1 for p in pats if p.search(t)) for k, pats in _compiled(cfg)["intents"].items()}


def has_domain_anchor(query: str, cfg: dict[str, Any]) -> bool:
    return bool(re.search(rf" {cfg['domain_anchor']} ", _padded(query)))


def classify_intent(query: str, cfg: dict[str, Any], has_entity: bool = False) -> str:
    """First intent in intent_priority whose cues fire, else the default. An off-topic cue is ignored
    when the message names an entity or an anchor word; a vague-message cue when it names an entity
    and is not a follow-up."""
    m = intent_matches(query, cfg)
    for intent in cfg["intent_priority"]:
        spec = cfg["intents"][intent]
        if not m.get(intent):
            continue
        if spec.get("gate_unless_domain_anchor") and (has_entity or has_domain_anchor(query, cfg)):
            continue
        if spec.get("suppressed_by_entity") and has_entity and not _FOLLOWUP.search(_padded(query)):
            continue
        return intent
    return cfg["default_intent"]


def classify_topics(query: str, cfg: dict[str, Any], entity_types: list[str] | None = None) -> list[str]:
    """Topics whose cues fire, else the topics implied by the named entities' types."""
    t = _padded(query)
    found = [k for k, pats in _compiled(cfg)["topics"].items() if any(p.search(t) for p in pats)]
    if not found and entity_types:
        implied = {k: v.get("implied_topic") for k, v in cfg["entity_types"].items()}
        found = list(dict.fromkeys(implied[e] for e in entity_types if implied.get(e)))
    return found[: cfg["limits"]["max_topics"]]


def policy_gate(query: object, cfg: dict[str, Any]) -> str:
    """The gate intent whose cues fire, or 'pass'. Never raises: a gate malfunction refuses (fail closed)."""
    try:
        q = sanitize_query(query)
        m = intent_matches(q, cfg)
        clear = deobfuscate(query)
        if clear != q:          # obfuscated text: a gate cue on the de-obfuscated reading also counts
            for k, v in intent_matches(clear, cfg).items():
                if cfg["intents"].get(k, {}).get("gate") and k != "off_topic":
                    m[k] = m.get(k, 0) + v
        for intent in gate_intents(cfg):
            if m.get(intent) and not (cfg["intents"][intent].get("gate_unless_domain_anchor")
                                      and has_domain_anchor(q, cfg)):
                return intent
        return "pass"
    except TypeError:
        return "pass"          # not text: nothing to gate, and the planner returns no plan
    except Exception:          # noqa: BLE001 - fail closed on any gate malfunction
        gates = gate_intents(cfg)
        return gates[0] if gates else "pass"


def policy_plan(query: object, cfg: dict[str, Any], intent: str, source: str) -> dict[str, Any]:
    """A plan with no retrieval that carries a gate decision (its fixed answer comes from the intent)."""
    q = sanitize_query(query) if isinstance(query, str) else ""
    return {"query": q[: cfg["limits"]["max_query_chars"]], "lang": detect_lang(q, cfg), "intent": intent,
            "entities": [], "topics": [], "constraints": {}, "notes": [f"policy:{source}"],
            "policy": {"gate": intent, "source": source}}
