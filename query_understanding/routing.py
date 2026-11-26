"""Deterministic intent+topics -> sources routing (driven by config/intents.yaml)."""
from __future__ import annotations

from typing import Any


def route_sources(intent: str, topics: list[str], cfg: dict[str, Any], available_only: bool = False) -> list[str]:
    spec = cfg["intents"][intent]
    if not spec["retrieval"]:
        return []
    out: list[str] = []

    def add(src: str) -> None:
        if src not in out and (not available_only or cfg["sources"][src]["available"]):
            out.append(src)

    if spec.get("sources", "from_topics") != "from_topics":
        for s in spec["sources"]:
            add(s)
    for t in topics:
        for s in cfg["topics"][t]["sources"]:
            add(s)
    for s in spec.get("extra_sources", []):
        add(s)
    requested = spec.get("sources", "from_topics") != "from_topics" or bool(topics)
    if not out and not requested:
        for s in cfg["default_topic_sources"]:
            add(s)
    return out


def fallback_sources(intent: str, cfg: dict[str, Any]) -> list[str]:
    """Sources named in the intent's fallback chain (actions are skipped)."""
    return [f for f in cfg["intents"][intent]["fallback"] if f in cfg["sources"]]
