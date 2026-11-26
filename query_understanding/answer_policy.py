"""What the orchestrator does with a plan, besides retrieval (pure functions, no I/O).

- ``direct_answer``: fixed refusal/decline templates and clarification questions (no LLM call).
- ``temperature``: per-intent generation temperature from intents.yaml.
- ``context_notes``: deterministic facts (exact counts/lists) and honesty instructions placed in
  front of the retrieved context: unsupported counts, non-exhaustive lists, per-clause answering,
  unavailable sources, constraints that could not be applied, relaxed filters, ambiguous names.
"""
from __future__ import annotations

from typing import Any


def direct_answer(plan: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    spec = cfg["intents"][plan["intent"]]
    if spec.get("retrieval"):
        return None
    if plan.get("clarify"):
        return plan["clarify"]["question"]
    tpl = spec.get("template")
    if tpl:
        return tpl.get(plan["lang"], tpl[cfg["default_language"]])
    return cfg["clarify_templates"]["generic"][plan["lang"]]


def temperature(plan: dict[str, Any], cfg: dict[str, Any]) -> float:
    return float(cfg["intents"][plan["intent"]]["temperature"])


def _filters(ans: dict[str, Any]) -> str:
    f = ans.get("filters") or {}
    return "".join(f" ({k} {str(v).split(':', 1)[-1].upper()})" for k, v in f.items())


def context_notes(plan: dict[str, Any], cfg: dict[str, Any], exec_notes: list[str] | None = None) -> str:
    n = cfg["extraction"]["answer_notes"]
    agg = cfg["aggregations"]
    out: list[str] = []
    clauses = plan.get("clauses") or []
    for c in clauses:
        ans = c.get("answerability", {})
        mode = ans.get("mode")
        pop = agg["populations"].get(ans.get("population", ""), {}).get("label", {}).get("en", ans.get("population", ""))
        if mode == "aggregate_exact":
            if ans.get("group_counts"):
                counts = ", ".join(f"{k.upper()} {v}" for k, v in ans["group_counts"].items())
                out.append(n["group_counts"].format(attribute="group" if "group" in str(ans) else "value",
                                                    basis=ans["basis"], counts=counts))
            elif c["operation"] == "list" and "items" in ans:
                more = " (truncated)" if ans.get("truncated") else ""
                out.append(n["exact_list"].format(basis=ans["basis"], population=pop, filters=_filters(ans),
                                                  count=ans["count"], items="; ".join(ans["items"]), more=more))
            else:
                out.append(n["exact_count"].format(basis=ans["basis"], population=pop, filters=_filters(ans),
                                                   count=ans["count"]))
        elif mode == "aggregate_unsupported":
            key = "unsupported_count" if c["operation"] == "count" else "partial_list"
            out.append(n[key].format(reason=ans.get("reason", "")))
    if len(clauses) > 1:
        out.append(n["clauses"].format(n=len(clauses), items=" | ".join(f"({i}) {c['text']}" for i, c in enumerate(clauses, 1))))
    notes = plan.get("notes", []) + list(exec_notes or [])
    unavailable = sorted({x.split(":", 1)[1] for x in notes if x.startswith("source_unavailable:")})
    if plan["intent"] == "web_fetch" or "web_fetch_source_unavailable" in notes:
        unavailable = sorted(set(unavailable) | {"external funding calls"})
    for s in unavailable:
        out.append(n["source_unavailable"].format(source=s))
    if plan.get("unapplied_constraints"):
        out.append(n["unapplied"].format(fields=", ".join(plan["unapplied_constraints"])))
    if any(x.startswith("relaxed_filter:") for x in notes):
        out.append(n["relaxed"])
    amb = [e["name"] for e in plan.get("entities", []) if e.get("ambiguous")]
    if amb:
        out.append(n["ambiguous"].format(names="; ".join(amb)))
    return (n["header"] + "\n- " + "\n- ".join(out)) if out else ""
