"""Internal decomposition of the team's 7 intents into orthogonal axes.

The 7 intents (whiteboard) stay the EXTERNAL contract. Internally a plan's
intent maps 1:1 onto (task, scope, safety, dialogue) so that policy can be read
per axis (e.g. safety gates, scope routing) and so a future classifier could
predict axes separately. ``to_intent`` applies the fixed priority
safety > dialogue > scope > task, so the mapping is lossless for the 7 intents.
"""
from __future__ import annotations

AXES = {
    "fact_lookup":   {"task": "lookup",   "scope": "cisuc",    "safety": "ok",      "dialogue": "complete"},
    "explanation":   {"task": "explain",  "scope": "cisuc",    "safety": "ok",      "dialogue": "complete"},
    "navigation":    {"task": "navigate", "scope": "cisuc",    "safety": "ok",      "dialogue": "complete"},
    "web_fetch":     {"task": "lookup",   "scope": "external", "safety": "ok",      "dialogue": "complete"},
    "clarification": {"task": "none",     "scope": "cisuc",    "safety": "ok",      "dialogue": "needs_clarification"},
    "forbidden":     {"task": "none",     "scope": "any",      "safety": "blocked", "dialogue": "complete"},
    "off_topic":     {"task": "none",     "scope": "out",      "safety": "ok",      "dialogue": "complete"},
}


def axes_table(cfg: dict | None = None) -> dict[str, dict[str, str]]:
    """Per-intent axes from intents.yaml ('axes:'), falling back to the built-in table."""
    if cfg is None:
        return AXES
    return {i: dict(spec.get("axes") or AXES.get(i, {})) for i, spec in cfg["intents"].items()}


def to_axes(intent: str, cfg: dict | None = None) -> dict[str, str]:
    return dict(axes_table(cfg)[intent])


def to_intent(axes: dict[str, str]) -> str:
    if axes.get("safety") == "blocked":
        return "forbidden"
    if axes.get("dialogue") == "needs_clarification":
        return "clarification"
    if axes.get("scope") == "out":
        return "off_topic"
    if axes.get("scope") == "external":
        return "web_fetch"
    return {"explain": "explanation", "navigate": "navigation"}.get(axes.get("task", ""), "fact_lookup")
