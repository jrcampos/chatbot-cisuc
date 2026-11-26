"""Build the CLEAN FROZEN HOLDOUT (eval/holdout.jsonl + eval/holdout_manifest.json).

Clean = (1) query FAMILIES never present in dev/test (10 new template families,
held out as whole families, not just new phrasings), (2) template entities drawn
only from people/projects that appear in NO dev/test item (entity-disjoint
slice), (3) 140+ hand-written queries (eval/holdout_handwritten.yaml) written
before the v2 code changes and never used for tuning.

Freeze rule: the manifest stores the sha256 of the jsonl; scripts refuse to
report on a holdout whose hash differs from the manifest (see common.load_holdout).
Second annotator: NOT done (needs a human) - labels are single-annotator.

Usage: python3 -m query_understanding.scripts.build_holdout [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from query_understanding.config import load_config
from query_understanding.routing import route_sources
from query_understanding.scripts.build_eval import PROG_SURFACE, _typo, gold_chunks_for
from query_understanding.text import detect_lang

PKG = Path(__file__).resolve().parents[1]
SEED = 15102026
TAXONOMY_VERSION = "v2 (7 intents, 10 topics; ambiguity policy v2)"
KW = {"pt": ["aprendizagem automática", "redes", "fiabilidade de software", "computação evolucionária", "música"],
      "en": ["machine learning", "networks", "software dependability", "evolutionary computation", "music"]}

# (family, lang, text, intent, topics, constraint kind)
FAMILIES = [
    ("h_pub_topic", "pt", "O {person} publicou algo sobre {kw}?", "fact_lookup", ["publications"], None),
    ("h_pub_topic", "en", "Has {person} published anything on {kw}?", "fact_lookup", ["publications"], None),
    ("h_proj_fund", "pt", "Que entidade financiou o projeto {project_acr} e em que período decorreu?", "fact_lookup", ["projects"], None),
    ("h_proj_fund", "en", "What was the funding source and duration of {project_acr}?", "fact_lookup", ["projects"], None),
    ("h_person_nav", "pt", "Onde está a página pessoal de {person} no site do CISUC?", "navigation", ["people"], None),
    ("h_person_nav", "en", "Where is {person}'s page on the CISUC website?", "navigation", ["people"], None),
    ("h_group_members", "pt", "Que investigadores fazem parte do grupo {group_name}?", "fact_lookup", ["groups", "people"], None),
    ("h_group_members", "en", "List the researchers in the {group_acr} group", "fact_lookup", ["groups", "people"], None),
    ("h_person_overview", "pt", "Resume em poucas linhas o percurso de {person}", "explanation", ["people"], None),
    ("h_person_overview", "en", "Give me a short overview of {person_typo}'s career", "explanation", ["people"], None),
    ("h_two_projects", "pt", "Compara os projetos {project_acr} e {project2_acr}", "explanation", ["projects"], None),
    ("h_two_projects", "en", "How do {project_acr} and {project2_acr} differ?", "explanation", ["projects"], None),
    ("h_pub_count", "pt", "Quantas publicações tem {person} em {year}?", "fact_lookup", ["publications"], "year"),
    ("h_pub_count", "en", "How many papers did {person_lower} publish in {year}?", "fact_lookup", ["publications"], "year"),
    ("h_calls_prog", "pt", "Há avisos {programme} para {kw}?", "web_fetch", ["calls"], "programme"),
    ("h_calls_prog", "en", "Any {programme} calls on {kw} open now?", "web_fetch", ["calls"], "programme_open"),
    ("h_person_projects_group", "pt", "Que projetos do {person} são do tempo em que estava no {group_acr}?", "fact_lookup", ["projects"], None),
    ("h_person_projects_group", "en", "Which of {person}'s projects were funded by {programme}?", "fact_lookup", ["projects"], "programme"),
    ("h_person_email_group", "pt", "Email e grupo de investigação de {person}", "fact_lookup", ["people", "groups"], None),
    ("h_person_email_group", "en", "{person}: email and research group?", "fact_lookup", ["people", "groups"], None),
]
CALL_PROGS = {"horizon_europe": "Horizon Europe", "fct": "FCT", "pt2030": "Portugal 2030", "erc": "ERC", "msca": "MSCA"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite a frozen holdout (never do this after reporting)")
    args = ap.parse_args()
    out = PKG / "eval" / "holdout.jsonl"
    if out.exists() and not args.force:
        raise SystemExit("holdout already frozen; refusing to rebuild (use --force only before any report)")
    cfg = load_config()
    inv = json.loads((PKG / "data" / "inventory.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for k in ("people", "groups", "projects") for e in inv[k]}
    used: set[str] = set()
    for name in ("dev.jsonl", "test.jsonl"):
        for line in (PKG / "eval" / name).open(encoding="utf-8"):
            it = json.loads(line)
            used |= set(it["entities"]) | {e for g in it["entity_alternatives"] for e in g}
    counts = json.loads((PKG / "data" / "chunk_entity_counts.json").read_text())
    alias_owner = Counter(a for p in inv["people"] for a, _ in p["aliases"])
    people = [p for p in inv["people"] if p["id"] not in used and counts.get(p["entity_name"], 0) >= 4
              and all(alias_owner[a] == 1 for a, k in p["aliases"] if k in ("full", "first_last"))]
    projects = [p for p in inv["projects"] if p["id"] not in used and counts.get(p["entity_name"], 0) >= 2
                and any(k == "acronym" for _, k in p["aliases"]) and len(p["name"]) < 90]
    rng = random.Random(SEED)
    items: list[dict[str, Any]] = []
    for fam, lang, text, intent, topics, ck in FAMILIES:
        for _ in range(3):
            p1 = rng.choice(people)
            pj, pj2 = rng.sample(projects, 2)
            g = rng.choice(inv["groups"])
            year = rng.randint(2016, 2025)
            if fam == "h_calls_prog":
                pid = rng.choice(list(CALL_PROGS))
                prog = CALL_PROGS[pid]
            else:
                pid = rng.choice(list(PROG_SURFACE))
                prog = PROG_SURFACE[pid]

            def acr(p: dict[str, Any]) -> str:
                head = p["name"].split()[0].rstrip(":")
                return head

            s = {"person": p1["name"], "person_lower": p1["name"].lower(), "person_typo": _typo(p1["name"], rng),
                 "project_acr": acr(pj), "project2_acr": acr(pj2), "group_acr": g["acronym"] if g["acronym"] != "BAI" else "bAI",
                 "group_name": g["name"], "year": year, "programme": prog, "kw": rng.choice(KW[lang])}
            ents = []
            if "{person" in text:
                ents.append(p1)
            if "{project_acr}" in text:
                ents.append(pj)
            if "{project2_acr}" in text:
                ents.append(pj2)
            if "{group" in text:
                ents.append(g)
            cons = {None: {}, "year": {"year_from": year, "year_to": year}, "programme": {"programme": [pid]},
                    "programme_open": {"programme": [pid], "status": "open"}}[ck]
            items.append({"origin": f"holdout_tpl:{fam}", "lang": lang, "query": text.format(**s), "intent": intent,
                          "topics": topics, "entities": [e["id"] for e in ents], "entity_alternatives": [],
                          "constraints": cons, "v1_out_of_scope": False, "slice": "entity_disjoint_family",
                          "gold_chunks": [gold_chunks_for(e, topics) for e in ents]})
    hw = yaml.safe_load((PKG / "eval" / "holdout_handwritten.yaml").read_text(encoding="utf-8"))["items"]
    for h in hw:
        ents = [by_name[n] for n in h.get("ents", [])]
        topics = h.get("topics", [])
        items.append({"origin": "holdout_handwritten", "lang": detect_lang(h["q"]), "query": h["q"],
                      "intent": h["intent"], "topics": topics, "entities": [e["id"] for e in ents],
                      "entity_alternatives": [[by_name[n]["id"] for n in grp] for grp in h.get("alts", [])],
                      "constraints": h.get("cons", {}), "v1_out_of_scope": bool(h.get("oos", False)),
                      "slice": h.get("slice", ""), "note": h.get("note", ""),
                      "gold_chunks": [gold_chunks_for(e, topics) for e in ents]})
    seen: set[str] = set()
    items = [it for it in items if not (it["query"] in seen or seen.add(it["query"]))]
    for k, it in enumerate(items):
        it["id"] = f"h{k:04d}"
        it["split"] = "holdout"
        it["sources"] = route_sources(it["intent"], it["topics"], cfg)
    with out.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "eval/holdout.jsonl", "sha256": sha256_file(out), "n": len(items),
        "handwritten_sha256": sha256_file(PKG / "eval" / "holdout_handwritten.yaml"),
        "taxonomy_version": TAXONOMY_VERSION,
        "frozen_at": "2026-10-15", "repo_commit": "358d4ca (query_understanding/ is untracked; see code_sha256 in each report)",
        "corpus_snapshot": "cisuc-chromadb:local dump, 6112 chunks (data/inventory_manifest.json)",
        "embedder": "paraphrase-multilingual:278m-mpnet-base-v2-fp16 (Ollama)",
        "command": "python3 -m query_understanding.scripts.build_holdout",
        "annotators": 1, "second_annotator": "not done (requires a human)",
        "by_intent": dict(Counter(it["intent"] for it in items)),
        "by_lang": dict(Counter(it["lang"] for it in items)),
        "by_slice": dict(Counter(it["slice"] or "-" for it in items)),
        "families_held_out": sorted({f for f, *_ in FAMILIES}),
    }
    (PKG / "eval" / "holdout_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
