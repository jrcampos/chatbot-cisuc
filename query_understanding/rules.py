"""Rule/keyword baselines for intent and topics. All vocabulary is configuration:
cues per intent/topic in cues.yaml, gating behaviour per intent in intents.yaml,
implied topics per entity type in entities.yaml."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import load_config, load_cues
from .text import normalize

_OVERRIDE: list[Path | None] = [None]          # ablation hook: use another cue file
_CACHE: dict[tuple[str, str], dict[str, dict[str, list[re.Pattern[str]]]]] = {}
_FOLLOWUP = re.compile(r"^ (e|and|what about|o mesmo|same for|e quanto|and the|e o|e a|e os|e as) ")
_DEFAULT: list[dict[str, Any]] = []


def use_cues(path: Path | None) -> None:
    """Select the cue file for ablations (cues_v1.yaml vs cues.yaml); None = the config's own cues."""
    _OVERRIDE[0] = path
    _CACHE.clear()


def _cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if cfg is not None:
        return cfg
    if not _DEFAULT:
        _DEFAULT.append(load_config())
    return _DEFAULT[0]


def _compile(cues: dict[str, Any]) -> dict[str, dict[str, list[re.Pattern[str]]]]:
    return {sec: {k: [re.compile(p) for p in (v or [])] for k, v in (cues.get(sec) or {}).items()}
            for sec in ("intents", "topics")}


def _compiled(cfg: dict[str, Any] | None = None) -> dict[str, dict[str, list[re.Pattern[str]]]]:
    cfg = _cfg(cfg)
    if _OVERRIDE[0]:
        key = ("override", str(_OVERRIDE[0]))
        if key not in _CACHE:
            _CACHE[key] = _compile(load_cues(_OVERRIDE[0]))
        return _CACHE[key]
    if "_cues_compiled" not in cfg:          # compiled once per loaded config object
        cfg["_cues_compiled"] = _compile(cfg["_cues"])
    return cfg["_cues_compiled"]


def _padded(query: str) -> str:
    return f" {normalize(query)} "


def intent_matches(query: str, cfg: dict[str, Any] | None = None) -> dict[str, int]:
    t = _padded(query)
    return {k: sum(1 for p in pats if p.search(t)) for k, pats in _compiled(cfg)["intents"].items()}


def has_domain_anchor(query: str, cfg: dict[str, Any] | None = None) -> bool:
    return bool(re.search(rf" {_cfg(cfg)['domain_anchor']} ", _padded(query)))


def classify_intent(query: str, cfg: dict[str, Any], has_entity: bool = False) -> tuple[str, float, dict[str, int]]:
    """First matching intent in cfg['intent_priority'] wins; default otherwise.

    Per-intent flags (intents.yaml): gate_unless_domain_anchor -> skipped when an entity
    or an anchor word is present; suppressed_by_entity -> skipped when an entity is
    present and the message is not a follow-up. Confidence is a fixed heuristic.
    """
    m = intent_matches(query, cfg)
    for intent in cfg["intent_priority"]:
        if m.get(intent, 0) == 0:
            continue
        spec = cfg["intents"][intent]
        if spec.get("gate_unless_domain_anchor") and (has_entity or has_domain_anchor(query, cfg)):
            continue
        if spec.get("suppressed_by_entity") and has_entity and not _FOLLOWUP.search(_padded(query)):
            continue
        return intent, 0.9 if spec.get("gate") else 0.7, m
    return cfg["default_intent"], 0.5, m


def classify_topics(query: str, entity_types: list[str] | None = None, max_topics: int = 4,
                    cfg: dict[str, Any] | None = None) -> list[str]:
    cfg = _cfg(cfg)
    t = _padded(query)
    found = [k for k, pats in _compiled(cfg)["topics"].items() if any(p.search(t) for p in pats)]
    if not found and entity_types:
        implied = {k: v.get("implied_topic") for k, v in cfg["entity_types"].items()}
        found = list(dict.fromkeys(implied[e] for e in entity_types if implied.get(e)))
    return found[:max_topics]
