"""Load and check the query-understanding configuration.

    intents.yaml     intents, topics, cues of the rule gate, entity linking, clarification texts, languages
    entities.yaml    entity types, set populations and attributes, constraint fields, funding programmes
    extraction.yaml  the model call: settings, output vocabulary, deterministic corrections, few-shot examples
    taxonomy.yaml    research areas (read by the entity store)

The three first files are merged into one dict. The check fails at start-up on a missing section, an
intent or topic named in one place but not defined, a template without every language, or a regex that
does not compile, so a bad edit never reaches a request.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "config"
FILES = ("intents.yaml", "entities.yaml", "extraction.yaml")


class ConfigError(ValueError):
    pass


def _yaml(path: Path) -> dict[str, Any]:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        raise ConfigError(f"missing config file {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from None


def _require(section: dict[str, Any], keys: tuple[str, ...], where: str) -> None:
    missing = [k for k in keys if k not in section]
    if missing:
        raise ConfigError(f"{where}: missing {missing}")


def _regexes(where: str, patterns: Any) -> None:
    """Every string inside `patterns` (nested lists and dicts) must compile."""
    if isinstance(patterns, str):
        try:
            re.compile(patterns)
        except re.error as exc:
            raise ConfigError(f"{where}: invalid regex {patterns!r}: {exc}") from None
    elif isinstance(patterns, dict):
        for k, v in patterns.items():
            _regexes(f"{where}.{k}", v)
    elif isinstance(patterns, list):
        for i, v in enumerate(patterns):
            _regexes(f"{where}[{i}]", v)


def _check(cfg: dict[str, Any]) -> None:
    _require(cfg, ("limits", "entity_linking", "topics", "intents", "domain_anchor", "clarify_templates",
                   "intent_priority", "default_intent", "default_language", "languages", "cues"), "intents.yaml")
    _require(cfg, ("entity_types", "populations", "attributes", "constraint_fields", "programmes"), "entities.yaml")
    _require(cfg["extraction"], ("llm", "operations", "default_operation", "operation_cues", "ambiguity_kinds",
                                 "confidence_levels", "entity_roles", "max_clauses", "max_entities", "max_span_chars",
                                 "span_min_similarity", "post_call"), "extraction.yaml")
    intents, langs = set(cfg["intents"]), set(cfg["languages"])
    if set(cfg["intent_priority"]) != intents or cfg["default_intent"] not in intents:
        raise ConfigError("intents.yaml: intent_priority must list every intent; default_intent must be one")
    if cfg["default_language"] not in langs:
        raise ConfigError("intents.yaml: default_language is not a listed language")
    for name, spec in cfg["intents"].items():
        _require(spec, ("description", "temperature", "retrieval"), f"intents.yaml: intents.{name}")
        if "template" in spec and set(spec["template"]) != langs:
            raise ConfigError(f"intents.yaml: intents.{name}.template must define {sorted(langs)}")
    for name, tpl in cfg["clarify_templates"].items():
        if set(tpl) != langs:
            raise ConfigError(f"intents.yaml: clarify_templates.{name} must define {sorted(langs)}")
    for section, known in (("intents", intents), ("topics", set(cfg["topics"]))):
        unknown = set(cfg["cues"].get(section) or {}) - known
        if unknown:
            raise ConfigError(f"intents.yaml: cues for unknown {section} {sorted(unknown)}")
    for pop, spec in cfg["populations"].items():
        if spec["topic"] not in cfg["topics"]:
            raise ConfigError(f"entities.yaml: population {pop} has unknown topic {spec['topic']}")
    ex = cfg["extraction"]
    if ex["default_operation"] not in ex["operations"] or not set(ex["operation_cues"]) <= set(ex["operations"]):
        raise ConfigError("extraction.yaml: default_operation and operation_cues must name operations")
    for i, shot in enumerate(cfg["examples"]):
        _require(shot, ("query", "output"), f"extraction.yaml: examples[{i}]")
    _regexes("intents.yaml:cues", cfg["cues"])
    _regexes("intents.yaml:domain_anchor", cfg["domain_anchor"])
    _regexes("entities.yaml:constraint_fields", [s.get("values", {}) for s in cfg["constraint_fields"].values()])
    _regexes("entities.yaml:programmes", [p["patterns"] for p in cfg["programmes"]])
    _regexes("extraction.yaml:operation_cues", ex["operation_cues"])
    _regexes("extraction.yaml:post_call", ex["post_call"])


def load_config(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """The merged configuration; `_version` (a hash of the files) is part of the plan-cache key."""
    cfg = _yaml(config_dir / "intents.yaml") | _yaml(config_dir / "entities.yaml")
    cfg["extraction"] = _yaml(config_dir / "extraction.yaml")
    cfg["examples"] = cfg["extraction"].pop("examples", [])
    _check(cfg)
    digest = hashlib.sha256()
    for name in FILES:
        digest.update((config_dir / name).read_bytes())
    cfg["_version"] = digest.hexdigest()[:12]
    return cfg


def gate_intents(cfg: dict[str, Any]) -> list[str]:
    """Intents the policy gate enforces before (and regardless of) the model call, in priority order."""
    return [i for i in cfg["intent_priority"] if cfg["intents"][i].get("gate")]


def rule_gate_intents(cfg: dict[str, Any]) -> list[str]:
    """Intents whose cues may decide the intent on their own, in priority order."""
    return [i for i in cfg["intent_priority"] if cfg["intents"][i].get("rule_gate")]
