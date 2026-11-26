"""Planner: user message -> ONE validated flat plan (or the safe fallback plan).

Stages: sanitize -> entity linking -> intent -> topics -> constraints ->
sub-query construction (bounded) -> validate. The planner is called exactly
once per user message; nothing downstream can call it again.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from datetime import date
from typing import Any

from .constraints import extract_constraints
from .linker import EntityLinker
from .plan import PlanError, fallback_plan, validate_plan
from .routing import route_sources
from .safety import policy_gate, policy_plan
from .text import detect_lang, sanitize_query

IntentFn = Callable[[str, bool], tuple[str, float]]
TopicFn = Callable[[str, list[str]], list[str]]

class Planner:
    def __init__(self, cfg: dict[str, Any], linker: EntityLinker, intent_fn: IntentFn, topic_fn: TopicFn,
                 today: date | None = None, fail_closed: bool = True, ambiguity_policy: str = "v2") -> None:
        self.fail_closed = fail_closed
        self.ambiguity_policy = ambiguity_policy
        self.cfg = cfg
        self.linker = linker
        self.intent_fn = intent_fn
        self.topic_fn = topic_fn
        self.today = today or date.today()

    def plan(self, raw_query: object) -> dict[str, Any]:
        """Policy decision (gate) is separate from planning: when fail_closed is on, a
        planner error/timeout/invalid plan can only fall back to retrieval if the gate
        passed; a gate verdict also overrides a planner that missed it."""
        t0 = time.perf_counter()
        gate = policy_gate(raw_query, self.cfg) if self.fail_closed else "pass"
        try:
            plan = self._plan(raw_query)
            validate_plan(plan, self.cfg)
        except Exception as exc:  # noqa: BLE001 - any planner failure goes through the same safe path
            if gate != "pass":
                return policy_plan(raw_query, self.cfg, gate, "gate_on_planner_failure")
            q = raw_query if isinstance(raw_query, str) else ""
            return fallback_plan(q, self.cfg, reason=f"planner_error:{type(exc).__name__}")
        if (time.perf_counter() - t0) * 1000 > self.cfg["limits"]["planner_timeout_ms"]:
            if gate != "pass":
                return policy_plan(raw_query, self.cfg, gate, "gate_on_planner_failure")
            return fallback_plan(plan["query"], self.cfg, reason="planner_timeout")
        if gate != "pass" and plan["intent"] != gate and not self.cfg["intents"][plan["intent"]].get("gate"):
            return policy_plan(raw_query, self.cfg, gate, "gate")
        if self.fail_closed:
            plan["policy"] = {"gate": gate, "source": "planner"}
        return plan

    # ------------------------------------------------------------------
    def _plan(self, raw_query: object) -> dict[str, Any]:
        cfg, lim, el = self.cfg, self.cfg["limits"], self.cfg["entity_linking"]
        q = sanitize_query(raw_query)
        if not q:
            raise PlanError("empty query")
        mentions = self.linker.resolve(q)
        groups: list[list[dict[str, Any]]] = []   # one group per mention (1 = resolved, >1 = ambiguous)
        weak: list[dict[str, Any]] = []
        to_clarify: list[dict[str, Any]] = []
        for m in mentions:
            if m["resolved"]:
                groups.append([m["candidates"][0] | {"mention": m["mention"]}])
            elif m["ambiguous"]:
                if self.ambiguity_policy == "v2" and m.get("low_info"):
                    to_clarify.append(m)          # "João", "Cardoso", "J. Silva", "João C." -> ask
                elif len(m["candidates"]) <= el["max_candidates_retrieve"]:
                    groups.append([c | {"mention": m["mention"]} for c in m["candidates"]])
                else:
                    to_clarify.append(m)
            else:
                weak.append(m["candidates"][0] | {"mention": m["mention"]})
        has_entity = bool(groups)
        intent, conf = self.intent_fn(q, has_entity)
        notes: list[str] = []
        clarify = None
        if to_clarify and cfg["intents"][intent]["retrieval"]:
            intent, conf = "clarification", 0.6
            notes.append("ambiguous_entity")
        if intent == "clarification":
            clarify = self._clarify(q, to_clarify[0] if to_clarify else None)
        entity_types = [g[0]["type"] for g in groups] + [w["type"] for w in weak]
        topics = [t for t in self.topic_fn(q, entity_types) if t in cfg["topics"]][: lim["max_topics"]]
        # constraints are only consumed by retrieval; non-retrieval intents carry none
        constraints = extract_constraints(q, self.today, cfg) if cfg["intents"][intent]["retrieval"] else {}

        entities: list[dict[str, Any]] = []
        group_refs: list[list[str]] = []
        for g in groups:
            refs = []
            for c in g:
                if len(entities) >= lim["max_entities"]:
                    break
                ref = f"e{len(entities) + 1}"
                entities.append({"ref": ref, "id": c["id"], "type": c["type"], "name": c["name"],
                                 "mention": c["mention"][:300], "score": round(min(1.0, c["score"]), 3),
                                 "ambiguous": len(g) > 1})
                refs.append(ref)
            if refs:
                group_refs.append(refs)
        for w in weak:
            if len(entities) < lim["max_entities"]:
                entities.append({"ref": f"e{len(entities) + 1}", "id": w["id"], "type": w["type"], "name": w["name"],
                                 "mention": w["mention"][:300], "score": round(w["score"], 3), "ambiguous": False})

        sub_queries: list[dict[str, Any]] = []
        if cfg["intents"][intent]["retrieval"]:
            sub_queries = self._sub_queries(q, intent, topics, entities, group_refs, notes)
            if not sub_queries:
                if intent == "web_fetch":
                    notes.append("web_fetch_source_unavailable")
                sub_queries = [{"id": "q1", "source": "cisuc.all", "text": q[: lim["max_subquery_chars"]],
                                "filters": {}, "entity_refs": []}]
        plan = {
            "version": 1, "query": q[: lim["max_query_chars"]], "lang": detect_lang(q, cfg), "intent": intent,
            "intent_confidence": round(float(conf), 3), "entities": entities, "topics": topics,
            "constraints": constraints, "sub_queries": sub_queries, "fallback": False, "notes": notes[:8],
        }
        if clarify:
            plan["clarify"] = clarify
        if constraints:
            # never pretend a filter was applied: list constraints no routed source can filter on
            filterable = {f for sq in sub_queries for f in cfg["sources"][sq["source"]].get("filterable", [])}
            unapplied = [k for k in constraints if k not in filterable]
            if unapplied:
                plan["unapplied_constraints"] = unapplied[:12]
        return plan

    def _clarify(self, q: str, mention: dict[str, Any] | None) -> dict[str, Any]:
        """Compact, deterministic disambiguation question from clarify_templates (the LLM may rephrase it)."""
        lang = detect_lang(q, self.cfg)
        tpl = self.cfg["clarify_templates"]
        if mention is None:
            return {"question": tpl["generic"][lang], "options": []}
        cands = sorted(mention["candidates"], key=lambda c: (c.get("group") or "~", c["name"]))
        n, mx = len(cands), self.cfg["entity_linking"]["max_clarify_options"]
        if n <= mx:
            opts = [{"id": c["id"], "label": f"{c['name']} ({(c.get('group') or '?').upper()})"[:200]} for c in cands]
            q_txt = tpl["list"][lang].format(n=n, mention=mention["mention"], options="; ".join(o["label"] for o in opts))
            return {"question": q_txt[:500], "options": opts}
        per_group: dict[str, int] = {}
        for c in cands:
            g = (c.get("group") or "?").upper()
            per_group[g] = per_group.get(g, 0) + 1
        groups = ", ".join(f"{g} {k}" for g, k in sorted(per_group.items()))
        return {"question": tpl["too_many"][lang].format(n=n, mention=mention["mention"], groups=groups)[:500],
                "options": []}

    def _sub_queries(self, q: str, intent: str, topics: list[str], entities: list[dict[str, Any]],
                     group_refs: list[list[str]], notes: list[str]) -> list[dict[str, Any]]:
        cfg, lim = self.cfg, self.cfg["limits"]
        sources = route_sources(intent, topics, cfg, available_only=True)
        if intent == "web_fetch":
            # external store not built yet -> configured fallback chain
            fb = [s for s in cfg["intents"][intent]["fallback"] if s in cfg["sources"] and cfg["sources"][s]["available"]]
            if not sources or sources == fb:
                notes.append("web_fetch_source_unavailable")
            sources = list(dict.fromkeys(sources + fb))
        by_ref = {e["ref"]: e for e in entities}
        text = q[: lim["max_subquery_chars"]]
        out: list[dict[str, Any]] = []
        covered: set[str] = set()
        registry = cfg["entity_types"]
        for refs in group_refs:
            etype = by_ref[refs[0]]["type"]
            spec = registry.get(etype, {})
            options = spec.get("sources", {})
            chosen = [s for s in sources if s in options] or ([spec["default_source"]] if spec else [])
            # prefer the most specific view (e.g. publications/profile_projects over the whole profile)
            if len(chosen) > 1 and spec.get("default_source") in chosen:
                chosen.remove(spec["default_source"])
            for src in chosen:
                key = options.get(src, spec.get("name_field", "Entity_Name"))
                raw = spec.get("filter_value") == "raw_name"
                vals = [self.linker.entities.get(by_ref[r]["id"], {}).get("entity_name", by_ref[r]["name"]) if raw
                        else by_ref[r]["name"] for r in refs]
                out.append({"source": src, "text": text, "filters": {key: vals if len(vals) > 1 else vals[0]},
                            "entity_refs": refs})
                covered.add(src)
        if not group_refs or len(out) < lim["max_sub_queries"]:
            for src in sources:
                if src in covered or (group_refs and src in cfg.get("skip_unfiltered_when_entity", [])):
                    continue
                out.append({"source": src, "text": text, "filters": {}, "entity_refs": []})
        if len(out) > lim["max_sub_queries"]:
            notes.append(f"sub_queries_trimmed:{len(out)}")
            out = out[: lim["max_sub_queries"]]
        net = cfg.get("safety_net")
        strong = {by_ref[r]["type"] for refs in group_refs for r in refs}
        if net and not strong & set(net.get("unless_entity_types", [])) and \
                not any(sq["source"] == net["source"] and not sq["filters"] for sq in out):
            if len(out) >= lim["max_sub_queries"]:
                out = out[: lim["max_sub_queries"] - 1]
            out.append({"source": net["source"], "text": text, "filters": {}, "entity_refs": []})
            notes.append("safety_net")
        for i, sq in enumerate(out, 1):
            sq["id"] = f"q{i}"
        return [{"id": sq["id"], **{k: v for k, v in sq.items() if k != "id"}} for sq in out]
