"""Build the labelled evaluation set (eval/dev.jsonl, eval/test.jsonl).

Two parts, no LLM involved:
1. TEMPLATES instantiated with real entities from data/inventory.json. Every
   template family has two phrasings per language: variant 'a' -> dev,
   variant 'b' -> test, and dev/test draw from disjoint halves of the entity
   lists, so test measures generalisation to unseen phrasings AND entities.
2. eval/handwritten.yaml, labelled by hand; alternating dev/test split.

Gold sources are derived from gold intent+topics with routing.route_sources
(the routing table is deterministic config, so routing accuracy == the
accuracy of the (intent, topics) pair it is computed from).

Usage: python3 -m query_understanding.scripts.build_eval
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from query_understanding.config import load_config
from query_understanding.routing import route_sources
from query_understanding.text import normalize

PKG = Path(__file__).resolve().parents[1]
SEED = 20261014
PER_TEMPLATE = 3

PROG_SURFACE = {"fct": "FCT", "h2020": "Horizon 2020", "p2020": "Portugal 2020", "fp7": "FP7",
                "compete": "COMPETE", "qren": "QREN", "erasmus": "Erasmus+", "cost": "COST Action"}

# (family, variant, lang, text, intent, topics, slots->constraints builder name)
T = [
    # people
    ("p_who", "a", "pt", "Quem é {person}?", "fact_lookup", ["people"], None),
    ("p_who", "a", "en", "Who is {person}?", "fact_lookup", ["people"], None),
    ("p_who", "b", "pt", "Diz-me quem é o investigador {person}", "fact_lookup", ["people"], None),
    ("p_who", "b", "en", "Can you tell me who {person} is", "fact_lookup", ["people"], None),
    ("p_email", "a", "pt", "Qual é o email de {person}?", "fact_lookup", ["people"], None),
    ("p_email", "a", "en", "What is {person}'s email address?", "fact_lookup", ["people"], None),
    ("p_email", "b", "pt", "Preciso do contacto de email do {person}", "fact_lookup", ["people"], None),
    ("p_email", "b", "en", "email of {person} please", "fact_lookup", ["people"], None),
    ("p_group", "a", "pt", "Em que grupo de investigação está {person}?", "fact_lookup", ["people", "groups"], None),
    ("p_group", "a", "en", "Which research group is {person} in?", "fact_lookup", ["people", "groups"], None),
    ("p_group", "b", "pt", "{person} pertence a que grupo?", "fact_lookup", ["people", "groups"], None),
    ("p_group", "b", "en", "What group does {person} belong to at CISUC?", "fact_lookup", ["people", "groups"], None),
    ("p_interests", "a", "pt", "Quais são os interesses de investigação de {person}?", "fact_lookup", ["people"], None),
    ("p_interests", "a", "en", "What are the research interests of {person}?", "fact_lookup", ["people"], None),
    ("p_interests", "b", "pt", "Interesses científicos do {person_lower}", "fact_lookup", ["people"], None),
    ("p_interests", "b", "en", "research interests {person_lower}", "fact_lookup", ["people"], None),
    ("p_about", "a", "pt", "Fala-me sobre o trabalho de {person}", "explanation", ["people"], None),
    ("p_about", "a", "en", "Tell me about {person}'s research", "explanation", ["people"], None),
    ("p_about", "b", "pt", "Descreve a investigação feita por {person_typo}", "explanation", ["people"], None),
    ("p_about", "b", "en", "Summarise the work of {person_typo}", "explanation", ["people"], None),
    # publications
    ("pub_year", "a", "pt", "Que artigos publicou {person} em {year}?", "fact_lookup", ["publications"], "year"),
    ("pub_year", "a", "en", "Which papers did {person} publish in {year}?", "fact_lookup", ["publications"], "year"),
    ("pub_year", "b", "pt", "Publicações de {person} desde {year}", "fact_lookup", ["publications"], "since"),
    ("pub_year", "b", "en", "{person} publications between {y1} and {y2}", "fact_lookup", ["publications"], "range"),
    ("pub_recent", "a", "pt", "Quais as publicações mais recentes de {person}?", "fact_lookup", ["publications"], "recent"),
    ("pub_recent", "a", "en", "What are the latest publications by {person}?", "fact_lookup", ["publications"], "recent"),
    ("pub_recent", "b", "pt", "Mostra os últimos {n} artigos de {person}", "fact_lookup", ["publications"], "recent_n"),
    ("pub_recent", "b", "en", "Show the {n} most recent papers of {person}", "fact_lookup", ["publications"], "recent_n"),
    # person projects
    ("p_projects", "a", "pt", "Em que projetos participa {person}?", "fact_lookup", ["projects"], None),
    ("p_projects", "a", "en", "Which projects is {person} involved in?", "fact_lookup", ["projects"], None),
    ("p_projects", "b", "pt", "Lista os projetos {programme} de {person}", "fact_lookup", ["projects"], "programme"),
    ("p_projects", "b", "en", "{programme} projects with {person} as a member", "fact_lookup", ["projects"], "programme"),
    # multi-topic single person
    ("p_multi", "a", "pt", "Quais são os projetos e as publicações de {person}?", "fact_lookup", ["projects", "publications"], None),
    ("p_multi", "a", "en", "What are {person}'s projects and papers?", "fact_lookup", ["projects", "publications"], None),
    ("p_multi", "b", "pt", "Em que grupo está {person} e que projetos tem?", "fact_lookup", ["people", "groups", "projects"], None),
    ("p_multi", "b", "en", "Give me {person}'s group and recent publications", "fact_lookup", ["people", "groups", "publications"], "recent"),
    # multi-entity
    ("m_compare", "a", "pt", "Compara a investigação de {person} e {person2}", "explanation", ["people"], None),
    ("m_compare", "a", "en", "Compare the research of {person} and {person2}", "explanation", ["people"], None),
    ("m_compare", "b", "pt", "Qual a diferença entre o trabalho do {person} e da {person2}?", "explanation", ["people"], None),
    ("m_compare", "b", "en", "How does {person}'s work differ from {person2}'s?", "explanation", ["people"], None),
    ("m_together", "a", "pt", "{person} e {person2} trabalharam juntos em algum projeto?", "fact_lookup", ["projects"], None),
    ("m_together", "a", "en", "Have {person} and {person2} worked together on a project?", "fact_lookup", ["projects"], None),
    ("m_together", "b", "pt", "Projetos em comum entre {person} e {person2}", "fact_lookup", ["projects"], None),
    ("m_together", "b", "en", "Shared projects of {person} and {person2}?", "fact_lookup", ["projects"], None),
    ("m_mixed", "a", "pt", "Que projetos tem {person} e que publicações tem {person2}?", "fact_lookup", ["projects", "publications"], None),
    ("m_mixed", "b", "en", "List {person}'s projects and {person2}'s publications", "fact_lookup", ["projects", "publications"], None),
    ("m_person_project", "a", "pt", "Qual foi o papel de {person} no projeto {project}?", "fact_lookup", ["projects", "people"], None),
    ("m_person_project", "b", "en", "Was {person} part of the {project} project?", "fact_lookup", ["projects", "people"], None),
    # groups
    ("g_about", "a", "pt", "O que faz o grupo {group_acr}?", "explanation", ["groups"], None),
    ("g_about", "a", "en", "What does the {group_name} group work on?", "explanation", ["groups"], None),
    ("g_about", "b", "pt", "Explica as linhas de investigação do grupo {group_name}", "explanation", ["groups"], None),
    ("g_about", "b", "en", "Describe the {group_acr} research group", "explanation", ["groups"], None),
    ("g_leader", "a", "pt", "Quem lidera o grupo {group_acr}?", "fact_lookup", ["groups", "people"], None),
    ("g_leader", "a", "en", "Who leads the {group_name} group?", "fact_lookup", ["groups", "people"], None),
    ("g_leader", "b", "pt", "Quem é o coordenador do {group_name}?", "fact_lookup", ["groups", "people"], None),
    ("g_leader", "b", "en", "Who is the group leader of {group_acr}?", "fact_lookup", ["groups", "people"], None),
    ("g_projects", "a", "pt", "Projetos {programme} do grupo {group_acr} entre {y1} e {y2}", "fact_lookup", ["projects", "groups"], "programme_range"),
    ("g_projects", "b", "en", "{group_acr} group projects funded by {programme} since {year}", "fact_lookup", ["projects", "groups"], "programme_since"),
    # projects
    ("j_goal", "a", "pt", "Qual é o objetivo do projeto {project}?", "explanation", ["projects"], None),
    ("j_goal", "a", "en", "What is the goal of the {project} project?", "explanation", ["projects"], None),
    ("j_goal", "b", "pt", "Explica-me o projeto {project_acr}", "explanation", ["projects"], None),
    ("j_goal", "b", "en", "What was {project_acr} about?", "explanation", ["projects"], None),
    ("j_members", "a", "pt", "Quem participou no projeto {project}?", "fact_lookup", ["projects", "people"], None),
    ("j_members", "a", "en", "Who worked on the {project} project?", "fact_lookup", ["projects", "people"], None),
    ("j_members", "b", "pt", "Membros do {project_acr}", "fact_lookup", ["projects", "people"], None),
    ("j_members", "b", "en", "Which researchers were members of {project_acr}?", "fact_lookup", ["projects", "people"], None),
    ("j_when", "a", "pt", "Quando começou e terminou o projeto {project}?", "fact_lookup", ["projects"], None),
    ("j_when", "a", "en", "When did the {project} project start?", "fact_lookup", ["projects"], None),
    ("j_when", "b", "pt", "Quem financiou o {project_acr}?", "fact_lookup", ["projects"], None),
    ("j_when", "b", "en", "Who funded {project_acr}?", "fact_lookup", ["projects"], None),
    ("j_list", "a", "pt", "Lista os projetos {programme} a decorrer", "fact_lookup", ["projects"], "programme_ongoing"),
    ("j_list", "a", "en", "Which {programme} projects did CISUC have in {year}?", "fact_lookup", ["projects"], "programme_year"),
    ("j_list", "b", "pt", "Projetos financiados pelo {programme} antes de {year}", "fact_lookup", ["projects"], "programme_before"),
    ("j_list", "b", "en", "Ongoing {programme} projects at CISUC", "fact_lookup", ["projects"], "programme_ongoing"),
    # news about a person
    ("n_person", "a", "pt", "Há notícias sobre {person}?", "fact_lookup", ["news"], None),
    ("n_person", "b", "en", "Latest news mentioning {person}", "fact_lookup", ["news"], "recent"),
]


def _cons(kind: str | None, s: dict[str, Any]) -> dict[str, Any]:
    if kind is None:
        return {}
    return {
        "year": {"year_from": s["year"], "year_to": s["year"]},
        "since": {"year_from": s["year"]},
        "range": {"year_from": s["y1"], "year_to": s["y2"]},
        "recent": {"sort": "recent"},
        "recent_n": {"sort": "recent", "limit": s["n"]},
        "programme": {"programme": [s["programme_id"]]},
        "programme_range": {"programme": [s["programme_id"]], "year_from": s["y1"], "year_to": s["y2"]},
        "programme_since": {"programme": [s["programme_id"]], "year_from": s["year"]},
        "programme_ongoing": {"programme": [s["programme_id"]], "status": "ongoing"},
        "programme_year": {"programme": [s["programme_id"]], "year_from": s["year"], "year_to": s["year"]},
        "programme_before": {"programme": [s["programme_id"]], "year_to": s["year"] - 1},
    }[kind]


def _typo(name: str, rng: random.Random) -> str:
    parts = name.split()
    last = parts[-1]
    if len(last) >= 5:
        i = rng.randrange(1, len(last) - 2)
        last = last[:i] + last[i + 1] + last[i] + last[i + 2:]
    return " ".join(parts[:-1] + [last])


def gold_chunks_for(ent: dict[str, Any], topics: list[str]) -> list[dict[str, str]]:
    if ent["type"] == "person":
        if topics == ["publications"]:
            return [{"Entity_Name": ent["entity_name"], "Section": "Publications"}]
        if topics == ["projects"]:
            return [{"Entity_Name": ent["entity_name"], "Section": "Projects"}]
        return [{"Entity_Name": ent["entity_name"]}]
    if ent["type"] == "project":
        return [{"Entity_Name": ent["entity_name"]}]
    if ent["type"] == "group":
        return [{"Document_Title": ent["entity_name"]}]
    return []


def main() -> None:
    cfg = load_config()
    inv = json.loads((PKG / "data" / "inventory.json").read_text(encoding="utf-8"))
    chunks_path = PKG / "data" / "chunk_entity_counts.json"
    counts = json.loads(chunks_path.read_text()) if chunks_path.exists() else {}
    rng = random.Random(SEED)
    by_id = {e["id"]: e for k in ("people", "groups", "projects") for e in inv[k]}
    by_name = {e["name"]: e for k in ("people", "groups", "projects") for e in inv[k]}

    # unambiguous people with enough profile data; projects with an acronym and >=2 chunks
    alias_owner: Counter[str] = Counter(a for p in inv["people"] for a, _ in p["aliases"])
    people = [p for p in inv["people"]
              if counts.get(p["entity_name"], 5) >= 4 and alias_owner[normalize(p["name"])] == 1
              and all(alias_owner[a] == 1 for a, k in p["aliases"] if k == "first_last")]
    projects = [p for p in inv["projects"] if any(k == "acronym" for _, k in p["aliases"])
                and counts.get(p["entity_name"], 2) >= 2 and len(p["name"]) < 90]
    rng.shuffle(people)
    rng.shuffle(projects)
    pools = {"a": (people[0::2], projects[0::2]), "b": (people[1::2], projects[1::2])}
    groups = inv["groups"]
    prog_ids = list(PROG_SURFACE)

    items: list[dict[str, Any]] = []
    for fam, var, lang, text, intent, topics, ckind in T:
        ppl, prj = pools[var]
        for _ in range(PER_TEMPLATE):
            p1, p2 = rng.sample(ppl, 2)
            pj = rng.choice(prj)
            g = rng.choice(groups)
            y1 = rng.randint(2008, 2018)
            s = {"person": p1["name"], "person2": p2["name"], "person_lower": normalize(p1["name"]),
                 "person_typo": _typo(p1["name"], rng), "project": pj["name"],
                 "project_acr": next(a for a, k in pj["aliases"] if k == "acronym"),
                 "group_acr": g["acronym"] if g["acronym"] != "BAI" else "bAI", "group_name": g["name"],
                 "year": rng.randint(2015, 2025), "y1": y1, "y2": y1 + rng.randint(2, 6),
                 "n": rng.choice([3, 5, 10])}
            # restore acronym casing from the project title
            head = pj["name"].split()[0].rstrip(":")
            if normalize(head) == s["project_acr"]:
                s["project_acr"] = head
            pid = rng.choice(prog_ids)
            s["programme_id"], s["programme"] = pid, PROG_SURFACE[pid]
            q = text.format(**s)
            ents = []
            if "{person" in text:
                ents.append(p1)
            if "{person2}" in text:
                ents.append(p2)
            if "{project" in text:
                ents.append(pj)
            if "{group" in text:
                ents.append(g)
            items.append({
                "origin": f"tpl:{fam}:{var}", "split": "dev" if var == "a" else "test", "lang": lang,
                "query": q, "intent": intent, "topics": topics,
                "entities": [e["id"] for e in ents], "entity_alternatives": [],
                "constraints": _cons(ckind, s), "v1_out_of_scope": False,
                "gold_chunks": [gold_chunks_for(e, topics) for e in ents],
            })

    hw = yaml.safe_load((PKG / "eval" / "handwritten.yaml").read_text(encoding="utf-8"))["items"]
    for i, h in enumerate(hw):
        ents = [by_name[n] for n in h.get("ents", [])]
        alts = [[by_name[n]["id"] for n in grp] for grp in h.get("alts", [])]
        topics = h.get("topics", [])
        items.append({
            "origin": "handwritten", "split": h.get("split", "dev" if i % 2 == 0 else "test"),
            "lang": "pt" if any(w in normalize(h["q"]).split() for w in
                                ("o", "a", "os", "do", "da", "de", "que", "qual", "quem", "e", "em", "ha", "como", "onde"))
                    and not normalize(h["q"]).startswith(("who ", "what ", "which ", "how ")) else "en",
            "query": h["q"], "intent": h["intent"], "topics": topics,
            "entities": [e["id"] for e in ents], "entity_alternatives": alts,
            "constraints": h.get("cons", {}), "v1_out_of_scope": bool(h.get("oos", False)),
            "gold_chunks": [gold_chunks_for(e, topics) for e in ents], "note": h.get("note", ""),
        })

    seen: set[str] = set()
    items = [it for it in items if not (it["query"] in seen or seen.add(it["query"]))]
    for k, it in enumerate(items):
        it["id"] = f"q{k:04d}"
        it["sources"] = route_sources(it["intent"], it["topics"], cfg)
        assert all(e in by_id for e in it["entities"])
    for split in ("dev", "test"):
        rows = [it for it in items if it["split"] == split]
        with (PKG / "eval" / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for it in rows:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    summary = {
        "total": len(items),
        "by_split": dict(Counter(it["split"] for it in items)),
        "by_intent": dict(Counter(it["intent"] for it in items)),
        "by_lang": dict(Counter(it["lang"] for it in items)),
        "by_origin": dict(Counter(it["origin"].split(":")[0] for it in items)),
        "multi_entity": sum(1 for it in items if len(it["entities"]) > 1),
        "ambiguous_entity": sum(1 for it in items if it["entity_alternatives"]),
        "multi_topic": sum(1 for it in items if len(it["topics"]) > 1),
        "with_constraints": sum(1 for it in items if it["constraints"]),
        "v1_out_of_scope_followups": sum(1 for it in items if it["v1_out_of_scope"]),
        "topics": dict(Counter(t for it in items for t in it["topics"])),
    }
    print(json.dumps(summary, indent=1))
    (PKG / "results" / "eval_set_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
