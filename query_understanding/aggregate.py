"""Deterministic aggregation (count / list) over the closed lists the index holds.

"How many researchers are in SSE?" is answered by counting gazetteer records (built from the same
chunks as the vector store), never by an LLM reading 15 retrieved chunks. When a criterion has no
structured field ("how many people work in AI?": research areas are free text), the answer is
``aggregate_unsupported`` with the configured reason: the generator must say that no exact figure
is available and use the retrieved evidence only as examples. Nothing here calls a model.
"""
from __future__ import annotations

import re
from typing import Any

from .text import normalize

# words that only restate the population or the operation; anything else left in a count/list
# question is an unparsed criterion (used on the no-LLM path, where no descriptor is extracted)
_FILLER_TEXT = """
a o as os um uma de do da dos das e em no na nos nas que qual quais quem quantos quantas qts quanto
tem ha existem existe sao e esta estao no cisuc dei uc coimbra lista listar enumera mostra diz da me
the of and in on at for to is are was were how many much number total list all which who what does do did
there have has had with by any every todos todas os as
investigadores investigadoras investigador investigadora pessoas pessoa membros membro people person
researchers researcher members member staff projetos projeto projects project grupos grupo groups group
research investigacao publicacoes publicacao publications publication papers paper artigos artigo
noticias noticia news centro centre center universidade university trabalham trabalha work works working
mais most maior largest biggest com menos fewest least smallest menor
teve tiveram tem tinha had has have give gives show tell me dar da da-me me mostra diz belong belongs pertencem pertence
participa participam involved envolvido envolvidos existe existem exist exists overall currently atualmente
"""
_FILLER = frozenset(_FILLER_TEXT.split())


class Aggregator:
    def __init__(self, inventory: dict[str, Any], cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.agg = cfg["aggregations"]
        self.inv = inventory
        self.programmes = cfg.get("_lists", {}).get("programme", [])
        self._prog_res = [(p["id"], [re.compile(x) for x in p.get("patterns", [])]) for p in self.programmes]

    # ------------------------------------------------------------------ helpers
    def _reason(self, key: str, lang: str) -> str:
        r = self.agg["unsupported_reasons"]
        return (r.get(key) or r["generic"])[lang]

    def programme_ids(self, text: str) -> list[str]:
        padded = f" {normalize(text)} "
        return [pid for pid, pats in self._prog_res if any(p.search(padded) for p in pats)]

    def population_from(self, topics: list[str], entity_types: list[str]) -> str | None:
        by_topic = {spec["topic"]: pop for pop, spec in self.agg["populations"].items()}
        implied = {self.cfg["entity_types"][t].get("implied_topic") for t in entity_types if t in self.cfg["entity_types"]}
        cands = [by_topic[t] for t in topics if t in by_topic]
        preferred = [p for p in cands if self.agg["populations"][p]["topic"] not in implied]
        return (preferred or cands or [None])[0]

    @staticmethod
    def residual_tokens(query: str, consumed: list[str]) -> list[str]:
        used = {t for c in consumed for t in normalize(c).split()}
        return [t for t in normalize(query).split() if t not in _FILLER and t not in used and not t.isdigit()]

    # ------------------------------------------------------------------ main
    def resolve(self, operation: str, population: str | None, filters: dict[str, Any], unsupported: list[str],
                lang: str, group_by: str | None = None) -> dict[str, Any]:
        """filters: attribute -> grounded value (group id like 'group:sse', programme id like 'fct').
        unsupported: attributes present in the request that have no grounded value / no field."""
        if population is None:
            return {"mode": "aggregate_unsupported", "reason": self._reason("generic", lang)}
        pop = self.agg["populations"][population]
        supported = self.agg.get("supported", {}).get(population)
        if supported is None or pop.get("collection") is None:
            return {"mode": "aggregate_unsupported", "population": population, "reason": self._reason("population", lang)}
        bad = [a for a in unsupported if a != "none"] + [a for a in list(filters) + ([group_by] if group_by else [])
                                                         if a not in supported]
        if bad:
            return {"mode": "aggregate_unsupported", "population": population, "criterion": bad[0],
                    "reason": self._reason(bad[0], lang)}
        records = list(self.inv.get(pop["collection"], []))
        for attr, value in filters.items():
            field = supported[attr]["field"]
            want = value.split(":", 1)[-1]
            records = [r for r in records if (want in r.get(field, []) if isinstance(r.get(field), list)
                                              else r.get(field) == want)]
        out: dict[str, Any] = {"mode": "aggregate_exact", "population": population, "count": len(records),
                               "filters": {k: str(v)[:64] for k, v in filters.items()},
                               "basis": self.agg["basis"][lang]}
        if group_by:
            field = supported[group_by]["field"]
            counts: dict[str, int] = {}
            for r in records:
                vals = r.get(field) if isinstance(r.get(field), list) else [r.get(field)]
                for v in vals or ["?"]:
                    counts[str(v or "?")] = counts.get(str(v or "?"), 0) + 1
            out["group_counts"] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:24])
        if operation == "list":
            limit = int(self.cfg["extraction"]["max_list_items"])
            names = sorted(r["name"] for r in records)
            if not filters and len(names) > limit:
                return {"mode": "too_broad", "population": population, "count": len(names)}
            out["items"] = [n[:200] for n in names[:limit]]
            out["truncated"] = len(names) > limit
        return out
