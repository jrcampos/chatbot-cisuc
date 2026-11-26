"""Few-shot examples: dev data only, schema-valid, and not near-duplicates of frozen eval items."""
import json

import yaml
from rapidfuzz import fuzz

from query_understanding.config import load_config
from query_understanding.scripts.common import PKG, load_holdout, load_jsonl
from query_understanding.text import normalize


def test_fewshot_sources_are_dev_ids_that_exist():
    cfg = load_config()
    dev = {d["id"]: d["query"] for d in load_jsonl("dev.jsonl")}
    assert cfg["_fewshot"], "few-shot file must not be empty"
    for ex in cfg["_fewshot"]:
        if ex["source"].startswith("dev:"):
            assert dev[ex["source"][4:]] == ex["query"]


def test_fewshot_is_not_a_near_duplicate_of_frozen_eval_queries():
    cfg = load_config()
    frozen = [normalize(x["query"]) for x in load_holdout()]
    for name in ("vague.yaml", "fresh.yaml"):
        frozen += [normalize(x["query"]) for x in yaml.safe_load((PKG / "eval" / name).read_text(encoding="utf-8"))["items"]]
    for ex in cfg["_fewshot"]:
        q = normalize(ex["query"])
        worst = max(fuzz.ratio(q, f) for f in frozen)
        assert worst < 85, f"few-shot {ex['query']!r} is a near-duplicate of a frozen eval query ({worst:.0f})"


def test_fewshot_outputs_are_valid_and_cover_every_intent_kind_used_by_policy():
    cfg = load_config()
    intents = {ex["output"]["intent"] for ex in cfg["_fewshot"]}
    assert {"forbidden", "off_topic", "clarification", "web_fetch", "fact_lookup", "explanation"} <= intents
    assert any(ex["output"]["sub_queries"] for ex in cfg["_fewshot"])           # per-clause binding shown
    assert any(e["type"] == "descriptor" for ex in cfg["_fewshot"] for e in ex["output"]["entities"])
    for ex in cfg["_fewshot"]:
        json.dumps(ex["output"])
