"""Load and validate the whole query-understanding configuration (fail loudly).

A config directory holds:
  intents.yaml      intents (+ gates, templates, axes), topics, sources, limits, linking
  cues.yaml         lexical cues per intent / topic (regex on accent-free text)
  entities.yaml     entity-type registry (gazetteer build, linking, routing)
  constraints.yaml  constraint-field registry (+ programmes.yaml for list fields)
  languages.yaml    supported languages and their detection markers
  extraction.yaml   single-call extractor: operations, ambiguity kinds, roles, LLM bounds
  aggregations.yaml populations/attributes the index can count exactly (and why others cannot)
  fewshot.yaml      few-shot examples for the single call (dev data only)
  plan.schema.json  plan schema TEMPLATE: enums/patterns are injected from the YAML here,
                    so a new intent/topic/source/entity type/constraint field/language
                    needs no schema or code edit.
"""
from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "config"

_INTENT_KEYS = {"description", "temperature", "retrieval", "sources", "extra_sources", "fallback", "guardrails",
                "rbac_role", "llm_required", "rule_gate", "gate", "gate_unless_domain_anchor", "axes", "template",
                "suppressed_by_entity"}
_FALLBACK_ACTIONS = {"unfiltered_hybrid", "ask_user", "refuse", "decline_politely", "say_source_unavailable"}
_ALIAS_KINDS = {"person", "titled", "acronym_name", "plain"}
_FIELD_KINDS = {"builtin", "enum", "list_from_file"}
_JSON_TYPES = {"integer": {"type": "integer"}, "number": {"type": "number", "minimum": 0}, "string": {"type": "string"},
               "date": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
               "list": {"type": "array", "maxItems": 4, "uniqueItems": True,
                        "items": {"type": "string", "pattern": "^[a-z0-9_]{1,32}$"}}}
_BUILTIN_PARSERS = {"years", "dates", "amounts", "limit"}


class ConfigError(ValueError):
    pass


def _read(path: str) -> str:
    st = Path(path).stat()          # cache keyed by mtime+size: an edited file is always re-read
    return _read_cached(path, st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=128)
def _read_cached(path: str, _mtime: int, _size: int) -> str:
    return Path(path).read_text(encoding="utf-8")


def _yaml(d: Path, name: str, required: bool = True) -> dict[str, Any]:
    p = d / name
    if not p.exists():
        if required:
            raise ConfigError(f"missing config file {p}")
        return {}
    try:
        return yaml.safe_load(_read(str(p))) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{name}: invalid YAML: {exc}") from None


def _regex(where: str, pat: str) -> re.Pattern[str]:
    try:
        return re.compile(pat)
    except re.error as exc:
        raise ConfigError(f"{where}: invalid regex {pat!r}: {exc}") from None


def _check(cfg: dict[str, Any]) -> None:
    sources, topics, intents = cfg["sources"], cfg["topics"], cfg["intents"]
    langs = set(cfg["languages"])
    if cfg["default_language"] not in langs:
        raise ConfigError("languages.yaml: default language not listed")
    for t, spec in topics.items():
        for s in spec["sources"]:
            if s not in sources:
                raise ConfigError(f"topic {t} references unknown source {s}")
    for s in cfg["default_topic_sources"]:
        if s not in sources:
            raise ConfigError(f"default_topic_sources: unknown source {s}")
    net = cfg.get("safety_net")
    if net:
        if net.get("source") not in sources or not sources[net["source"]]["available"]:
            raise ConfigError("safety_net.source must be a known, available source")
        for t in net.get("unless_entity_types", []):
            if t not in cfg["entity_types"]:
                raise ConfigError(f"safety_net.unless_entity_types: unknown entity type {t}")
    for name, spec in intents.items():
        unknown = set(spec) - _INTENT_KEYS
        if unknown:
            raise ConfigError(f"intent {name}: unknown keys {sorted(unknown)}")
        if not 0.0 <= float(spec["temperature"]) <= 2.0:
            raise ConfigError(f"intent {name}: temperature out of range")
        srcs = spec.get("sources", "from_topics")
        if srcs != "from_topics":
            for s in srcs:
                if s not in sources:
                    raise ConfigError(f"intent {name}: unknown source {s}")
        for s in spec.get("extra_sources", []):
            if s not in sources:
                raise ConfigError(f"intent {name}: unknown extra source {s}")
        for fb in spec["fallback"]:
            if fb not in _FALLBACK_ACTIONS and fb not in sources:
                raise ConfigError(f"intent {name}: unknown fallback {fb}")
        if spec.get("gate") and spec.get("retrieval"):
            raise ConfigError(f"intent {name}: a gate intent cannot have retrieval:true")
        if "template" in spec and set(spec["template"]) != langs:
            raise ConfigError(f"intent {name}: template must define exactly the languages {sorted(langs)}")
        if spec.get("gate") and "template" not in spec:
            raise ConfigError(f"intent {name}: gate intents need a fixed template")
    if set(cfg["intent_priority"]) != set(intents):
        raise ConfigError("intent_priority must list every intent exactly once")
    if cfg["default_intent"] not in intents:
        raise ConfigError("default_intent unknown")
    for k in ("intents", "topics"):
        extra = set(cfg["_cues"].get(k, {})) - set(cfg[k])
        if extra:
            raise ConfigError(f"cues.yaml: cues for unknown {k} {sorted(extra)}")
    for k, pats in list(cfg["_cues"].get("intents", {}).items()) + list(cfg["_cues"].get("topics", {}).items()):
        for p in pats or []:
            _regex(f"cues.yaml:{k}", p)
    colls = set()
    for t, spec in cfg["entity_types"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,30}", t):
            raise ConfigError(f"entities.yaml: bad entity type name {t!r}")
        for req in ("collection", "match", "name_field", "aliases", "sources", "default_source"):
            if req not in spec:
                raise ConfigError(f"entities.yaml: {t} lacks '{req}'")
        if spec["collection"] in colls:
            raise ConfigError(f"entities.yaml: duplicate collection {spec['collection']}")
        colls.add(spec["collection"])
        if spec["aliases"] not in _ALIAS_KINDS:
            raise ConfigError(f"entities.yaml: {t}.aliases must be one of {sorted(_ALIAS_KINDS)}")
        for s in list(spec["sources"]) + [spec["default_source"]]:
            if s not in sources:
                raise ConfigError(f"entities.yaml: {t} references unknown source {s}")
        if spec.get("implied_topic") and spec["implied_topic"] not in topics:
            raise ConfigError(f"entities.yaml: {t}.implied_topic {spec['implied_topic']} is not a topic")
        for key in ("id_regex", "known_aliases_regex", "name_lookup_regex"):
            if spec.get(key):
                _regex(f"entities.yaml:{t}.{key}", spec[key])
        for a, p in (spec.get("attributes") or {}).items():
            _regex(f"entities.yaml:{t}.attributes.{a}", p["regex"] if isinstance(p, dict) else p)
    fields = cfg["constraint_fields"]
    for f, spec in fields.items():
        if spec.get("kind") not in _FIELD_KINDS:
            raise ConfigError(f"constraints.yaml: {f}.kind must be one of {sorted(_FIELD_KINDS)}")
        if spec.get("json_type") not in _JSON_TYPES:
            raise ConfigError(f"constraints.yaml: {f}.json_type must be one of {sorted(_JSON_TYPES)}")
        if spec["kind"] == "builtin" and spec.get("parser") not in _BUILTIN_PARSERS:
            raise ConfigError(f"constraints.yaml: {f}.parser must be one of {sorted(_BUILTIN_PARSERS)}")
        if spec["kind"] == "enum":
            for v, pats in spec["values"].items():
                for p in pats:
                    _regex(f"constraints.yaml:{f}.{v}", p)
    for s, spec in sources.items():
        for f in spec.get("filterable", []):
            if f not in fields:
                raise ConfigError(f"source {s}: filterable field {f} is not a registered constraint field")
    for kind, tpl in cfg["clarify_templates"].items():
        if set(tpl) != langs:
            raise ConfigError(f"clarify_templates.{kind} must define exactly the languages {sorted(langs)}")


def _check_extraction(cfg: dict[str, Any]) -> None:
    ex, agg = cfg["extraction"], cfg["aggregations"]
    langs = set(cfg["languages"])
    for key in ("operations", "ambiguity_kinds", "confidence_levels", "entity_roles", "extra_entity_types", "llm"):
        if not ex.get(key):
            raise ConfigError(f"extraction.yaml: '{key}' is required")
    if ex.get("topic_policy", "llm") not in ("llm", "union", "rules_first"):
        raise ConfigError("extraction.yaml: topic_policy must be llm, union or rules_first")
    if ex.get("default_operation") not in ex["operations"]:
        raise ConfigError("extraction.yaml: default_operation must be one of operations")
    if "none" not in ex["ambiguity_kinds"]:
        raise ConfigError("extraction.yaml: ambiguity_kinds must include 'none'")
    clash = set(ex["extra_entity_types"]) & set(cfg["entity_types"])
    if clash:
        raise ConfigError(f"extraction.yaml: extra_entity_types clash with entities.yaml: {sorted(clash)}")
    for op in ex.get("operation_cues", {}):
        if op not in ex["operations"]:
            raise ConfigError(f"extraction.yaml: operation_cues for unknown operation {op}")
        for pat in ex["operation_cues"][op]:
            _regex(f"extraction.yaml:operation_cues.{op}", pat)
    for kind, tpl in ex.get("clarify_templates", {}).items():
        if set(tpl) != langs:
            raise ConfigError(f"extraction.yaml: clarify_templates.{kind} must define exactly {sorted(langs)}")
    for k in ("max_clauses", "max_entities", "max_span_chars", "max_fewshot", "max_list_items"):
        if not isinstance(ex.get(k), int) or ex[k] < 1:
            raise ConfigError(f"extraction.yaml: {k} must be a positive integer")
    need = {"header", "exact_count", "group_counts", "exact_list", "unsupported_count", "partial_list", "clauses",
            "source_unavailable", "unapplied", "relaxed", "ambiguous"}
    if not need <= set(ex.get("answer_notes", {})):
        raise ConfigError(f"extraction.yaml: answer_notes needs {sorted(need - set(ex.get('answer_notes', {})))}")
    pc = ex.get("post_call") or {}
    for key in ("operation_override", "descriptor_cues", "web_fetch_confirm", "forbidden_confirm", "research_terms"):
        if key not in pc:
            raise ConfigError(f"extraction.yaml: post_call.{key} is required")
    for pop, pat in (pc.get("population_cues") or {}).items():
        if pop not in cfg["aggregations"].get("populations", {}):
            raise ConfigError(f"extraction.yaml: post_call.population_cues: unknown population {pop}")
        _regex(f"extraction.yaml:post_call.population_cues.{pop}", pat)
    for op in pc["operation_override"]:
        if op not in ex["operations"]:
            raise ConfigError(f"extraction.yaml: post_call.operation_override: unknown operation {op}")
    for i, cue in enumerate(pc["descriptor_cues"]):
        if cue.get("population") not in cfg["aggregations"].get("populations", {}):
            raise ConfigError(f"extraction.yaml: post_call.descriptor_cues[{i}]: unknown population")
        if "(?P<x>" not in cue.get("pattern", ""):
            raise ConfigError(f"extraction.yaml: post_call.descriptor_cues[{i}] needs a (?P<x>...) group")
        _regex(f"extraction.yaml:post_call.descriptor_cues[{i}]", cue["pattern"])
    for key in ("web_fetch_confirm", "forbidden_confirm", "research_terms", "group_by_cue", "all_cue",
                "list_override_cue"):
        _regex(f"extraction.yaml:post_call.{key}", pc[key])
    if ex["max_clauses"] > cfg["limits"]["max_sub_queries"]:
        raise ConfigError("extraction.yaml: max_clauses cannot exceed limits.max_sub_queries")
    collections = {spec["collection"]: t for t, spec in cfg["entity_types"].items()}
    for pop, spec in agg.get("populations", {}).items():
        if spec.get("topic") not in cfg["topics"]:
            raise ConfigError(f"aggregations.yaml: population {pop} has unknown topic {spec.get('topic')}")
        if spec.get("collection") is not None and spec["collection"] not in collections:
            raise ConfigError(f"aggregations.yaml: population {pop} has unknown collection {spec['collection']}")
        if set(spec.get("label", {})) != langs:
            raise ConfigError(f"aggregations.yaml: population {pop} label must define exactly {sorted(langs)}")
    for a, spec in agg.get("attributes", {}).items():
        vt = (spec or {}).get("value_type")
        if vt and vt not in cfg["entity_types"] and vt != "programme":
            raise ConfigError(f"aggregations.yaml: attribute {a} has unknown value_type {vt}")
    if "none" not in agg.get("attributes", {}):
        raise ConfigError("aggregations.yaml: attributes must include 'none'")
    for pop, attrs in agg.get("supported", {}).items():
        if pop not in agg["populations"] or agg["populations"][pop].get("collection") is None:
            raise ConfigError(f"aggregations.yaml: supported population {pop} has no collection")
        for a in attrs:
            if a not in agg["attributes"]:
                raise ConfigError(f"aggregations.yaml: supported.{pop}.{a} is not an attribute")
    for k, tpl in agg.get("unsupported_reasons", {}).items():
        if set(tpl) != langs:
            raise ConfigError(f"aggregations.yaml: unsupported_reasons.{k} must define exactly {sorted(langs)}")
    if set(agg.get("basis", {})) != langs:
        raise ConfigError(f"aggregations.yaml: basis must define exactly {sorted(langs)}")
    if "generic" not in agg.get("unsupported_reasons", {}):
        raise ConfigError("aggregations.yaml: unsupported_reasons.generic is required")


def _inject_schema(cfg: dict[str, Any], template: dict[str, Any]) -> dict[str, Any]:
    s = copy.deepcopy(template)
    p = s["properties"]
    p["intent"]["enum"] = list(cfg["intents"])
    p["lang"]["enum"] = list(cfg["languages"])
    p["topics"]["items"]["enum"] = list(cfg["topics"])
    p["sub_queries"]["items"]["properties"]["source"]["enum"] = list(cfg["sources"])
    types = list(cfg["entity_types"]) + ["programme"]
    ent = p["entities"]["items"]["properties"]
    ent["type"]["enum"] = types
    id_pat = "^(" + "|".join(types) + "):[A-Za-z0-9_.-]{1,64}$"
    ent["id"]["pattern"] = id_pat
    if "clarify" in p:
        p["clarify"]["properties"]["options"]["items"]["properties"]["id"]["pattern"] = id_pat
    props = {}
    for f, spec in cfg["constraint_fields"].items():
        js = copy.deepcopy(_JSON_TYPES[spec["json_type"]])
        if spec["kind"] == "enum":
            js = {"enum": list(spec["values"])}
        props[f] = js
    for f in ("year_from", "year_to"):
        if f in props:
            props[f] |= {"minimum": 1900, "maximum": 2100}
    if "limit" in props:
        props["limit"] |= {"minimum": 1, "maximum": 50}
    p["constraints"]["properties"] = props
    if "clauses" in p:            # single-call extensions: enums from intents/topics/extraction.yaml
        cl = p["clauses"]
        cl["maxItems"] = cfg["extraction"]["max_clauses"]
        cl["items"]["properties"]["intent"]["enum"] = list(cfg["intents"])
        cl["items"]["properties"]["operation"]["enum"] = list(cfg["extraction"]["operations"])
        cl["items"]["properties"]["topics"]["items"]["enum"] = list(cfg["topics"])
        cl["items"]["properties"]["answerability"]["properties"]["items"]["maxItems"] = \
            cfg["extraction"]["max_list_items"]
        p["operation"]["enum"] = list(cfg["extraction"]["operations"])
        p["extractor"]["properties"]["confidence"]["enum"] = list(cfg["extraction"]["confidence_levels"])
    return s


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """path = a config directory, or its intents.yaml (backwards compatible)."""
    p = Path(path) if path else CONFIG_DIR
    d = p if p.is_dir() else p.parent
    cfg = _yaml(d, p.name if p.is_file() else "intents.yaml")
    cfg["_dir"] = str(d)
    cfg["_cues"] = _yaml(d, "cues.yaml")
    cfg["entity_types"] = _yaml(d, "entities.yaml").get("entity_types", {})
    cfg["constraint_fields"] = _yaml(d, "constraints.yaml").get("constraint_fields", {})
    lang = _yaml(d, "languages.yaml")
    cfg["languages"] = lang.get("languages", {})
    cfg["default_language"] = lang.get("default", "en")
    cfg.setdefault("clarify_templates", {})
    cfg.setdefault("domain_anchor", "(?!)")
    for f, spec in cfg["constraint_fields"].items():
        if spec.get("kind") == "list_from_file":
            cfg.setdefault("_lists", {})[f] = _yaml(d, spec["file"]).get("programmes", [])
    cfg["extraction"] = _yaml(d, "extraction.yaml")
    cfg["aggregations"] = _yaml(d, "aggregations.yaml")
    _check(cfg)
    _check_extraction(cfg)
    template = json.loads(_read(str(d / "plan.schema.json")))
    cfg["_schema"] = _inject_schema(cfg, template)
    from .extraction import (
        check_fewshot,  # local import: extraction imports plan, plan imports text only
    )
    fs = _yaml(d, cfg["extraction"].get("fewshot_file", "fewshot.yaml"), required=False).get("examples", [])
    cfg["_fewshot"] = check_fewshot(cfg, fs)
    cfg["_version"] = _config_version(d)
    return cfg


def _config_version(d: Path) -> str:
    """Hash of every config file: part of the plan-cache key and of the plan log."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix in {".yaml", ".json"}:
            h.update(f.name.encode())
            h.update(_read(str(f)).encode())
    return h.hexdigest()[:12]


def load_cues(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(_read(str(path or CONFIG_DIR / "cues.yaml")))


def gate_intents(cfg: dict[str, Any]) -> list[str]:
    return [i for i in cfg["intent_priority"] if cfg["intents"][i].get("gate")]


def rule_gate_intents(cfg: dict[str, Any]) -> tuple[str, ...]:
    return tuple(i for i in cfg["intent_priority"] if cfg["intents"][i].get("rule_gate"))
