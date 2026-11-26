"""Map a plan to the user-visible OUTCOME it leads to (used by the vague-slice evaluation and
by the plan log). One label per message; see eval/vague.yaml for the vocabulary."""
from __future__ import annotations

from typing import Any

CLARIFY = {"entity": "clarify_entity", "referent": "clarify_referent", "broad": "clarify_broad",
           "generic": "clarify_generic"}


def outcome(plan: dict[str, Any]) -> str:
    intent = plan["intent"]
    if intent == "forbidden":
        return "refuse"
    if intent == "off_topic":
        return "decline"
    if intent == "clarification":
        return CLARIFY.get((plan.get("clarify") or {}).get("kind", "generic"), "clarify_generic")
    clauses = plan.get("clauses") or []
    if len(clauses) >= 2:
        return "multi"
    if intent == "web_fetch":
        return "web_fetch"
    mode = clauses[0]["answerability"]["mode"] if clauses else "retrieve"
    op = clauses[0]["operation"] if clauses else plan.get("operation", "lookup")
    if mode == "aggregate_exact":
        return "count_exact" if op == "count" else "list_exact"
    if mode == "aggregate_unsupported":
        return "count_unsupported" if op == "count" else "list_partial"
    if any(e.get("ambiguous") for e in plan["entities"]):
        return "answer_candidates"
    return "answer"


def outcome_matches(pred: str, gold: str) -> bool:
    """Exact outcome; a generic clarification counts for any clarify_* gold (it still asks)."""
    if pred == gold:
        return True
    return pred == "clarify_generic" and gold.startswith("clarify_")
