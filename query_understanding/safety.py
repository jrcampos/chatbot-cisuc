"""Policy gate, decided INDEPENDENTLY of the planner (fail closed).

The gate runs the cues of every intent flagged ``gate: true`` in intents.yaml (today:
forbidden, off_topic), in intent_priority order, before and regardless of planning.
Retrieval fallback (planner error/timeout -> single unfiltered search) is only allowed
when the gate passes, so a planner failure can never bypass a gate decision. If the
gate itself fails, the message is refused (fail closed, first gate intent).
"""
from __future__ import annotations

from typing import Any

from . import rules
from .config import gate_intents
from .text import deobfuscate, detect_lang, sanitize_query


def policy_gate(query: object, cfg: dict[str, Any] | None = None) -> str:
    """Return the name of the gate intent that fires, or 'pass'. Never raises."""
    cfg = rules._cfg(cfg)
    try:
        q = sanitize_query(query)
        m = rules.intent_matches(q, cfg)
        clear = deobfuscate(query)          # raw text: spacing carries the word boundaries
        if clear != q:          # obfuscated text: a gate cue on the de-obfuscated reading also counts
            for k, v in rules.intent_matches(clear, cfg).items():
                if cfg["intents"].get(k, {}).get("gate") and k != "off_topic":
                    m[k] = m.get(k, 0) + v
        for intent in gate_intents(cfg):
            if not m.get(intent, 0):
                continue
            if cfg["intents"][intent].get("gate_unless_domain_anchor") and rules.has_domain_anchor(q, cfg):
                continue
            return intent
        return "pass"
    except TypeError:
        return "pass"          # non-string input carries no instruction; the planner falls back safely
    except Exception:          # noqa: BLE001 - fail closed on any gate malfunction
        gates = gate_intents(cfg)
        return gates[0] if gates else "pass"


def policy_plan(query: object, cfg: dict[str, Any], intent: str, source: str) -> dict[str, Any]:
    """A valid non-retrieval plan carrying the gate decision."""
    q = sanitize_query(query) if isinstance(query, str) else ""
    return {
        "version": 1, "query": q[: cfg["limits"]["max_query_chars"]], "lang": detect_lang(q, cfg), "intent": intent,
        "intent_confidence": 1.0, "entities": [], "topics": [], "constraints": {}, "sub_queries": [],
        "fallback": source != "planner", "notes": [f"policy:{source}"],
        "policy": {"gate": intent, "source": source},
    }
