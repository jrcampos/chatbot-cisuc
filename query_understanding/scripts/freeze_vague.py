"""Freeze the hand-written VAGUE/AMBIGUOUS slice (eval/vague.yaml) with a sha256 manifest.

Validates every item (known outcome, intents, topics, entity ids present in the inventory) and
writes eval/vague_manifest.json. Refuses to overwrite an existing manifest whose hash differs
unless --refreeze is given (which must then be recorded as a contamination event).

Usage: python3 -m query_understanding.scripts.freeze_vague [--refreeze]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import date

import yaml

from query_understanding.config import load_config
from query_understanding.scripts.common import PKG, load_inventory

OUTCOMES = {"answer", "answer_candidates", "count_exact", "list_exact", "count_unsupported", "list_partial",
            "clarify_entity", "clarify_referent", "clarify_broad", "refuse", "decline", "web_fetch", "multi"}
OPERATIONS = {"lookup", "list", "count", "compare", "describe"}


def validate(items: list[dict], cfg: dict, ids: set[str]) -> None:
    seen = set()
    for it in items:
        where = it.get("id", "?")
        assert it["id"] not in seen, f"duplicate id {where}"
        seen.add(it["id"])
        assert it["outcome"] in OUTCOMES, f"{where}: unknown outcome"
        assert set(it["intent_set"]) <= set(cfg["intents"]), f"{where}: unknown intent"
        assert set(it.get("topics_any", [])) <= set(cfg["topics"]), f"{where}: unknown topic"
        if it.get("operation"):
            assert it["operation"] in OPERATIONS, f"{where}: unknown operation"
        for e in it.get("entities", []) + [x for alt in it.get("entity_alternatives", []) for x in alt]:
            assert e in ids, f"{where}: entity {e} not in inventory"
        for c in it.get("clauses", []):
            assert c["intent"] in cfg["intents"], f"{where}: clause intent"
            assert all(e in ids for e in c["entities"]), f"{where}: clause entity"
        assert it["lang"] in cfg["languages"], f"{where}: lang"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", action="store_true")
    ap.add_argument("--set", default="vague", choices=["vague", "fresh"])
    args = ap.parse_args()
    path = PKG / "eval" / f"{args.set}.yaml"
    raw = path.read_bytes()
    items = yaml.safe_load(raw)["items"]
    inv = load_inventory()
    ids = {e["id"] for coll in ("people", "projects", "groups") for e in inv[coll]}
    validate(items, load_config(), ids)
    sha = hashlib.sha256(raw).hexdigest()
    man_path = PKG / "eval" / f"{args.set}_manifest.json"
    if man_path.exists():
        old = json.loads(man_path.read_text())
        if old["sha256"] != sha and not args.refreeze:
            raise SystemExit(f"{args.set}.yaml changed after freezing; use --refreeze and record the contamination")
    man = {
        "dataset": f"eval/{args.set}.yaml", "sha256": sha, "n": len(items),
        "frozen_at": str(date.today()),
        "written_before": ("single-call prompt, schema, grounding rules and any tuning" if args.set == "vague" else
                           "the llama3.1:8b failure analysis and every change it motivated"),
        "annotators": 1,
        "by_outcome": dict(Counter(it["outcome"] for it in items)),
        "by_lang": dict(Counter(it["lang"] for it in items)),
        "corpus_snapshot": inv.get("manifest", {}).get("source", {}).get("corpus_sha256", "?"),
        "command": f"python3 -m query_understanding.scripts.freeze_vague --set {args.set}",
    }
    man_path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(man, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
