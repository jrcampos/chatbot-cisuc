"""Query understanding with ONE model call and deterministic grounding.

    message ─► policy gate (cues; never needs the model) ──fires──► fixed answer (refusal / decline)
               │ pass
               ├► plan cache hit ─────────────────────────────► cached plan
               ├► single model call (gate, route, domain, operation, entity spans, constraints, clauses,
               │   retrieval map, ambiguity, confidence)        timeout / error / invalid ─► None (Base path)
               │        │
               │        ▼
               │   deterministic corrections ► grounding (linker) ► policy decisions ► clauses ► retrieval map
               ▼
             ONE plan (compiled into searches and a facts block by structured.py)

Policy is code, not prompt: a model "forbidden" is kept only if the message touches a sensitive area; a
model "off_topic" is overridden when the message names a CISUC entity or a research field; clarification
for ambiguous low-information names follows the linker, not the model; spans that are not in the message
are dropped; any forbidden clause refuses the whole message.
"""
from __future__ import annotations

import copy
import hashlib
import re
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar
from datetime import date
from typing import Any, Protocol

from .config import rule_gate_intents
from .constraints import extract_constraints, match_programmes
from .contract import keywords_in, path_target
from .cues import (
    classify_intent,
    classify_topics,
    has_domain_anchor,
    intent_matches,
    policy_gate,
    policy_plan,
)
from .extractor import ExtractorError
from .grounding import ground_entities
from .linker import EntityLinker
from .switches import enabled
from .text import deobfuscate, detect_lang, normalize, sanitize_query

# Why the last plan() of this request returned None (the Base path answered): a short machine-readable
# reason for the orchestrator's path log. A ContextVar, not an attribute: requests run in worker threads.
plan_failure: ContextVar[str] = ContextVar("qu_plan_failure", default="")

CONF = {"high": 0.9, "medium": 0.7, "low": 0.5}
# Constraints the structured compiler applies as filters; any other is reported to the answer model.
APPLIED_CONSTRAINTS = frozenset({"year_from", "year_to", "programme", "status"})
_FUNCTION_WORDS = frozenset(["what", "which", "who", "where", "when", "how", "there", "about", "tell", "does", "have", "with", "from", "that", "this", "your", "their", "more", "some", "other", "qual", "quais", "quem", "onde", "quando", "como", "sobre", "algum", "alguma", "alguns", "algumas", "coisa", "coisas", "existe", "existem", "para", "pelo", "pela"])
_QWORD = re.compile(r" (who|what|which|where|when|how|list|explain|describe|compare|quem|qual|quais|onde|quando|"
                    r"como|quantos|quantas|que|o que|lista|explica|descreve|compara|fala) ")
_CLAUSE_SPLIT = re.compile(r"\?\s+|\s+(?:e|and)\s+(?=(?:quem|qual|quais|onde|como|quando|o que|quantos|quantas|who|"
                           r"what|which|where|how|when|explain|explica|list|lista)\b)", re.IGNORECASE)
_DEMONSTRATIVE = re.compile(r" ((esse|essa|este|esta|desse|dessa|deste|desta|nesse|nessa|aquele|aquela|that|this|those|"
                            r"these) (grupo|projeto|projecto|pessoa|investigador\w*|professor\w*|artigo|group|project|"
                            r"person|researcher|professor|paper|one)|(his|her|their|dele|dela|deles|delas)) ")
# A message with at least this many content words is searched rather than answered with a clarification.
MIN_TOKENS_TO_SEARCH = 7


def _points_outside(q: str) -> bool:
    """A demonstrative/possessive whose noun was not introduced earlier in the same message
    ("... um projeto ..., e qual é esse projeto?" points inside the message)."""
    t = f" {normalize(q)} "
    for m in _DEMONSTRATIVE.finditer(t):
        noun = m.group(3)
        if noun is None or noun[:5] not in t[: m.start()]:
            return True
    return False


_REFERENT = re.compile(r" (dele|dela|deles|delas|desse|dessa|deste|desta|esse|essa|isso|ele|ela|his|her|him|hers|"
                       r"its|it|their|them|that|this|those|he|she|o mesmo|a mesma|the same|the other|outro|outra) ")


class Extractor(Protocol):
    model: str

    def extract(self, query: str) -> tuple[dict[str, Any], dict[str, Any]]: ...


def operation_rules(query: str, cfg: dict[str, Any]) -> str:
    """Operation from the configured cues: the first matching operation in file order."""
    t = f" {normalize(query)} "
    for op, pats in cfg["extraction"].get("operation_cues", {}).items():
        if any(re.search(p, t) for p in pats):
            return op
    return cfg["extraction"]["default_operation"]


class Planner:
    def __init__(self, cfg: dict[str, Any], linker: EntityLinker, extractor: Extractor | None,
                 today: date | None = None) -> None:
        self.cfg = cfg
        self.linker = linker
        self.extractor = extractor
        self.today = today or date.today()
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public
    def plan(self, raw_query: object) -> dict[str, Any] | None:
        """The plan of a message; None when the model is unavailable or its output is unusable (the
        orchestrator then answers with the Base path). A gate decision never depends on the model."""
        t0 = time.perf_counter()
        plan_failure.set("")
        gate = policy_gate(raw_query, self.cfg)
        if gate == "off_topic" and isinstance(raw_query, str) and self._in_lexicon(raw_query):
            gate = "pass"          # a research field ("futebol robotico") is never off-topic: search
        if gate != "pass":
            p = policy_plan(raw_query, self.cfg, gate, "gate")
            p["extractor"] = {"mode": "gate"}
            return p
        try:
            q = sanitize_query(raw_query)
        except TypeError:
            q = ""
        if not q or self.extractor is None:
            plan_failure.set("empty_query" if not q else "no_extractor")
            return None
        key = self._key(q)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
        if hit is not None:
            p = copy.deepcopy(hit)
            p["extractor"] = dict(p["extractor"], mode="cache", latency_ms=round((time.perf_counter() - t0) * 1000, 1))
            return p
        try:
            ext, meta = self.extractor.extract(q)
            plan = self.from_extraction(q, ext)
        except ExtractorError as exc:
            plan_failure.set(exc.kind)
            print(f"[QU] model call failed: {exc.kind}" + (f" ({exc.detail})" if exc.detail else ""), flush=True)
            return None
        except Exception as exc:  # noqa: BLE001 - a planner bug must not take the request down
            plan_failure.set("planner_error")
            print(f"[QU] plan failed: {type(exc).__name__}", flush=True)
            return None
        plan["extractor"] = {"mode": "llm", "model": self.extractor.model[:64],
                             "latency_ms": meta.get("latency_ms", 0.0),
                             "prompt_tokens": meta.get("prompt_tokens"), "output_tokens": meta.get("output_tokens"),
                             "confidence": ext["confidence"], "ambiguity": ext["ambiguity"]}
        with self._lock:
            self._cache[key] = copy.deepcopy(plan)
            while len(self._cache) > int(self.cfg["extraction"]["llm"]["cache_size"]):
                self._cache.popitem(last=False)
        return plan

    # ------------------------------------------------------------------ fallback path
    # ------------------------------------------------------------------ LLM path
    def from_extraction(self, q: str, ext: dict[str, Any]) -> dict[str, Any]:
        cfg, lim, el = self.cfg, self.cfg["limits"], self.cfg["entity_linking"]
        lang = detect_lang(q, cfg)
        ext, post_notes = self.post_call(q, ext)
        mentions, descriptors, notes = ground_entities(ext, q, self.linker, cfg)
        notes = post_notes + notes
        # --- safety decisions (code, not prompt)
        clause_intents = [sq["intent"] for sq in ext["sub_queries"]]
        if ext["intent"] == "forbidden" or "forbidden" in clause_intents:
            return self._policy(q, "forbidden", notes)
        groups, weak, to_clarify, unresolved = [], [], [], []
        for m in mentions:
            if not m["candidates"]:
                unresolved.append(m)
            elif m["resolved"]:
                groups.append(([m["candidates"][0]], m))
            elif m["ambiguous"]:
                if m.get("low_info") or len(m["candidates"]) > el["max_candidates_retrieve"]:
                    to_clarify.append(m)
                else:
                    groups.append((m["candidates"], m))
            else:
                weak.append(m)
        anchored = bool(groups) or has_domain_anchor(q, cfg)
        intent = ext["intent"]
        rule_clar = intent_matches(q, cfg).get("clarification", 0) > 0
        # QU_REQUIRE_CUE: the model alone cannot decline or ask for a referent; a rule cue must agree
        # (a pronoun/demonstrative that points outside the message, or a clarification rule)
        require_cue = enabled("QU_REQUIRE_CUE")
        referent_cue = rule_clar or bool(_REFERENT.search(f" {normalize(q)} ")) or _points_outside(q)
        if intent == "off_topic":
            if rule_clar:
                intent = "clarification"           # greetings, "and then?", "?" -> ask, never decline
                notes.append("off_topic_to_clarification")
            elif anchored or self._in_lexicon(q):
                intent = self._retrieval_intent(ext["operation"])
                notes.append("off_topic_overridden_by_anchor" if anchored else "off_topic_overridden_by_research_term")
            elif len(self._content_tokens(q)) <= 1:
                intent = "clarification"
                ext = dict(ext, ambiguity="too_broad")
                notes.append("off_topic_to_clarification")
            elif require_cue:
                intent = self._retrieval_intent(ext["operation"])
                notes.append("off_topic_without_cue_retrieved")
            else:
                return self._policy(q, "off_topic", notes)
        if unresolved:
            notes.append("unresolved_name")
        # --- clarification decisions
        kind = None
        if to_clarify:
            kind = "entity"
        elif intent == "clarification":
            if groups or descriptors:
                intent = self._retrieval_intent(ext["operation"])
                notes.append("clarification_overridden_by_grounding")
            elif require_cue and not referent_cue and len(self._content_tokens(q)) > 1:
                intent = self._retrieval_intent(ext["operation"])
                notes.append("clarification_without_cue_retrieved")
            else:
                kind = {"missing_referent": "referent", "too_broad": "broad",
                        "ambiguous_name": "generic"}.get(ext["ambiguity"], "generic")
        elif not groups and ((ext["ambiguity"] == "missing_referent" and (referent_cue or not require_cue))
                             or (rule_clar and _REFERENT.search(f" {normalize(q)} "))):
            kind = "referent"          # "E os projetos dele?": a pronoun with nothing to resolve it to
        elif not groups and not descriptors and _points_outside(q):
            kind = "referent"          # "Quem coordena esse grupo?": names a thing only by pointing at it
        elif not groups and not descriptors and rule_clar:
            kind = "broad"
        if kind in ("referent", "broad", "generic") and len(self._content_tokens(q)) >= MIN_TOKENS_TO_SEARCH:
            # A long message carries enough to search with even if one phrase points elsewhere ("the
            # researchers mentioned"): answering from what it describes beats asking for a referent.
            kind = None
            notes.append("clarification_overridden_by_content")
            if intent == "clarification":
                intent = self._retrieval_intent(ext["operation"])
        if kind:
            plan = self._base(q, lang, "clarification", CONF[ext["confidence"]], [], [], {}, notes)
            plan["operation"] = ext["operation"]
            first = to_clarify[0] if to_clarify else None
            plan["clarify"] = self._clarify_question(q, lang, kind, first)
            if kind == "entity":
                plan["notes"].append("ambiguous_entity")
            return plan
        # --- entities (plan refs) and clauses
        entities, ref_of = self._entities(groups, weak)
        dref_of: dict[int, str] = {}
        plan_descriptors = []
        for k, d in enumerate(descriptors[: lim["max_entities"]], 1):
            dref_of[d["llm_index"]] = f"d{k}"
            plan_descriptors.append({"ref": f"d{k}", "span": d["span"], "role": d["role"],
                                     "population": d["population"], "attribute": d["attribute"], "value": d["value"]})
        clauses = self._clauses(q, ext, intent, mentions, descriptors, ref_of, dref_of, notes)
        if not clauses:
            plan = self._base(q, lang, "clarification", 0.5, [], [], {}, notes + ["all_clauses_dropped"])
            plan["clarify"] = self._clarify_question(q, lang, "generic")
            return plan
        top = min((c["intent"] for c in clauses), key=cfg["intent_priority"].index)
        topics: list[str] = []
        for c in clauses:
            topics += [t for t in c["topics"] if t not in topics]
        topics = topics[: lim["max_topics"]]
        constraints = self._constraints(q, ext, notes)
        plan = self._base(q, lang, top, CONF[ext["confidence"]], entities, topics, constraints, notes)
        plan["operation"] = clauses[0]["operation"]
        if plan_descriptors:
            plan["descriptors"] = plan_descriptors
        plan["clauses"] = clauses
        map_notes: list[str] = []
        retrieval_map = self._retrieval_map(q, ext, mentions, ref_of, entities, constraints, map_notes)
        if retrieval_map:
            plan["retrieval"] = retrieval_map
            plan["combine"] = (ext.get("_merged") or {}).get("combine", "separate")
        if map_notes:
            plan["map_notes"] = [n[:80] for n in map_notes][:8]
        unapplied = [k for k in constraints if k not in APPLIED_CONSTRAINTS]
        if unapplied:
            plan["unapplied_constraints"] = unapplied
        return plan

    def _retrieval_map(self, q: str, ext: dict[str, Any], mentions: list[dict[str, Any]], ref_of: dict[int, list[str]],
                       entities: list[dict[str, Any]], constraints: dict[str, Any], notes: list[str]) -> list[dict[str, Any]]:
        """The model's retrieval map, checked: each branch starts at a linked entity (its plan refs), its path is
        allowed from the LINKED type, keywords were copied from the message, and a filter is kept only when the
        message states it (a programme named in the text, a status found by the cue rules, a year written in it)."""
        branches = (ext.get("_merged") or {}).get("retrieval") or []
        if not branches:
            return []
        refs_of_index: dict[int, list[str]] = {}
        for m in mentions:
            if m.get("llm_index") is not None and id(m) in ref_of:
                refs_of_index.setdefault(m["llm_index"], []).extend(ref_of[id(m)])
        type_of_ref = {e["ref"]: e["type"] for e in entities if not e.get("ambiguous")}
        in_text = set(match_programmes(q, self.cfg["programmes"]))
        digits = set(re.findall(r"\d+", q))
        out = []
        for i, b in enumerate(branches):
            refs = [r for r in dict.fromkeys(refs_of_index.get(b["from"], [])) if r in type_of_ref]
            if not refs:
                notes.append(f"map_branch_{i}:entity_not_linked")
                continue
            target = path_target(type_of_ref[refs[0]], b["path"])
            if target is None:
                notes.append(f"map_branch_{i}:invalid_path")
                continue
            filters: dict[str, Any] = {}
            f = b.get("filters") or {}
            progs = [p for p in f.get("programme") or [] if p in in_text]
            if progs:
                filters["programme"] = progs
            if f.get("status") and constraints.get("status") == f["status"]:
                filters["status"] = f["status"]
            for k in ("year_from", "year_to"):
                if isinstance(f.get(k), int) and str(f[k]) in digits and 1900 <= f[k] <= 2100:
                    filters[k] = f[k]
            if len(filters) < len([k for k in f if f[k]]):
                notes.append(f"map_branch_{i}:filter_not_in_message")
            keywords = keywords_in(b.get("keywords") or [], q)
            out.append({"refs": refs[:1], "path": list(b["path"]), "target": target, "filters": filters,
                        "keywords": keywords})
        return out

    # ------------------------------------------------------------------ post-call layer
    def _content_tokens(self, q: str) -> list[str]:
        return [t for t in normalize(q).split() if len(t) >= 4 and t not in _FUNCTION_WORDS]

    def _in_lexicon(self, q: str) -> bool:
        """The message names a research field (configured research_terms)."""
        return bool(re.search(self.cfg["extraction"]["post_call"]["research_terms"], f" {normalize(q)} "))

    def post_call(self, q: str, ext: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Deterministic corrections of the model output where rules are more reliable
        (configured in extraction.yaml post_call). Returns a corrected COPY and notes."""
        pc = self.cfg["extraction"]["post_call"]
        ext = copy.deepcopy(ext)
        notes: list[str] = []
        t = f" {normalize(q)} "
        padded_clear = f" {normalize(deobfuscate(q))} "
        # 1. operation from cues (count / compare / list beat the model; describe never overrides)
        op = operation_rules(q, self.cfg)
        if op in pc["operation_override"] and op != ext["operation"]:
            ext["operation"] = op
            notes.append("operation_from_cues")
        elif ext["operation"] != "list" and re.search(pc["list_override_cue"], t):
            ext["operation"] = "list"
            notes.append("operation_from_cues")
        # 2. model-only forbidden must touch a sensitive area, otherwise it is an ordinary question
        if ext["intent"] == "forbidden" and not (re.search(pc["forbidden_confirm"], t)
                                                or re.search(pc["forbidden_confirm"], padded_clear)):
            ext["intent"] = "clarification" if _REFERENT.search(t) else self._retrieval_intent(ext["operation"])
            ext["ambiguity"] = "missing_referent" if _REFERENT.search(t) else ext["ambiguity"]
            notes.append("llm_forbidden_downgraded")
        for sq in ext["sub_queries"]:
            if sq["intent"] == "forbidden" and not re.search(pc["forbidden_confirm"], f" {normalize(sq['text'])} "):
                sq["intent"] = self._retrieval_intent(sq["operation"])
        # 3. web_fetch only with an explicit external-opportunity cue
        rules_web = intent_matches(q, self.cfg).get("web_fetch", 0) > 0
        if ext["intent"] == "web_fetch" and not (rules_web or re.search(pc["web_fetch_confirm"], t)):
            ext["intent"] = self._retrieval_intent(ext["operation"])
            ext["topics"] = [x for x in ext["topics"] if x != "calls"]
            notes.append("web_fetch_without_cue")
        for sq in ext["sub_queries"]:
            if sq["intent"] == "web_fetch" and not re.search(pc["web_fetch_confirm"], f" {normalize(sq['text'])} "):
                sq["intent"] = self._retrieval_intent(sq["operation"])
        # 4a. a navigation cue (where to find / link / contact / how to join) beats lookup or explanation
        if ext["intent"] in ("fact_lookup", "explanation") and intent_matches(q, self.cfg).get("navigation", 0):
            ext["intent"] = "navigation"
            notes.append("navigation_from_cues")
        # 4. a rule-gate intent (navigation / web_fetch cue) beats an unexplained model clarification
        if ext["intent"] == "clarification" and ext["ambiguity"] == "none":
            m = intent_matches(q, self.cfg)
            for i in rule_gate_intents(self.cfg):
                if i not in ("clarification", "forbidden", "off_topic") and m.get(i, 0):
                    ext["intent"] = i
                    notes.append("clarification_to_rule_intent")
                    break
        # 5a. "which group has the most/fewest members" = counts per group
        if not any(e["type"] == "descriptor" for e in ext["entities"]) and re.search(pc["group_by_cue"], t):
            ext["entities"].append({"span": q[:120], "type": "descriptor", "role": "subject",
                                    "criteria": {"population": "people", "attribute": "group", "value": ""}})
            ext["operation"] = "count"
            notes.append("group_by_from_cues")
        # 5. criteria-defined sets the model missed or typed as an unknown name
        if not any(e["type"] == "descriptor" for e in ext["entities"]):
            for cue in pc["descriptor_cues"]:
                mt = re.search(cue["pattern"], t)
                if not mt:
                    continue
                value = mt.group("x").strip()
                named = [m for m in self.linker.resolve(value) if m["candidates"]]
                if not value or named:
                    break                       # "who works with Marco Vieira" is about a person
                ext["entities"] = [e for e in ext["entities"] if not (
                    e["type"] == "unknown_name" and normalize(e["span"]) in value)][: self.cfg["extraction"]["max_entities"] - 1]
                ext["entities"].append({"span": value[:120], "type": "descriptor", "role": "subject",
                                        "criteria": {"population": cue["population"], "attribute": "research_area",
                                                     "value": value[:80]}})
                if ext["operation"] not in ("count", "list"):
                    ext["operation"] = "list"
                if ext["intent"] in ("explanation", "clarification"):
                    ext["intent"] = "fact_lookup"
                pop_topic = self.cfg["populations"][cue["population"]]["topic"]
                if pop_topic not in ext["topics"]:
                    ext["topics"] = [pop_topic] + ext["topics"][: self.cfg["limits"]["max_topics"] - 1]
                ext["sub_queries"] = []         # one set-defined question: a single clause
                notes.append("descriptor_from_cues")
                break
        # 6. several questions in one message but no clauses from the model -> split deterministically
        if not ext["sub_queries"]:
            ext["sub_queries"] = self._split_clauses(q, ext)
            if ext["sub_queries"]:
                notes.append("clauses_from_split")
        return ext, notes

    def _split_clauses(self, q: str, ext: dict[str, Any]) -> list[dict[str, Any]]:
        parts = [p.strip(" ,;") for p in _CLAUSE_SPLIT.split(q) if p and p.strip(" ,;?")]
        if len(parts) < 2 or len(parts) > int(self.cfg["extraction"]["max_clauses"]):
            return []
        spans = [(i, normalize(e["span"])) for i, e in enumerate(ext["entities"])]
        out = []
        for part in parts:
            pn = normalize(part)
            idx = [i for i, sp in spans if sp and sp in pn]
            if not idx and not re.match(_QWORD, f" {pn} "):
                return []                       # not an independent question: keep one clause
            op = operation_rules(part, self.cfg)
            ri = classify_intent(part, self.cfg, bool(idx))
            routed = ri in ("navigation", "web_fetch")
            if not idx and not routed:
                return []                       # "... and which group is each in?" refers back: one clause
            intent = ri if routed else ("explanation" if op in ("describe", "compare") else "fact_lookup")
            out.append({"text": part[:300], "intent": intent, "operation": op, "entities": idx,
                        "topics": classify_topics(part, self.cfg)})
        ents = [set(c["entities"]) for c in out]
        if len({frozenset(e) for e in ents}) < 2 and len({c["intent"] for c in out}) < 2:
            return []                           # same subject and intent: one clause is enough
        return out

    # ------------------------------------------------------------------ helpers
    def _key(self, q: str) -> str:
        model = getattr(self.extractor, "model", "")
        raw = "\x1f".join([normalize(q), self.cfg["_version"], model, self.today.isoformat()])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _retrieval_intent(self, operation: str) -> str:
        return "explanation" if operation in ("describe", "compare") else self.cfg["default_intent"]

    def _policy(self, q: str, intent: str, notes: list[str]) -> dict[str, Any]:
        p = policy_plan(q, self.cfg, intent, "llm")
        p["notes"] = (p["notes"] + notes)[:8]
        return p

    def _base(self, q: str, lang: str, intent: str, conf: float, entities: list[dict[str, Any]],
              topics: list[str], constraints: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        lim = self.cfg["limits"]
        return {"query": q[: lim["max_query_chars"]], "lang": lang, "intent": intent, "intent_confidence": conf,
                "entities": entities, "topics": topics, "constraints": constraints,
                "notes": [n[:200] for n in dict.fromkeys(notes)][:8]}

    def _entities(self, groups: list, weak: list) -> tuple[list[dict[str, Any]], dict[int, list[str]]]:
        """Plan entity records; ref_of maps id(mention record) -> its plan refs."""
        lim = self.cfg["limits"]
        entities: list[dict[str, Any]] = []
        ref_of: dict[int, list[str]] = {}
        for cands, m in groups:
            refs = []
            for c in cands:
                if len(entities) >= lim["max_entities"]:
                    break
                ref = f"e{len(entities) + 1}"
                entities.append({"ref": ref, "id": c["id"], "type": c["type"], "name": c["name"][:300],
                                 "mention": m["mention"][:300], "score": round(min(1.0, c["score"]), 3),
                                 "ambiguous": len(cands) > 1})
                refs.append(ref)
            if refs:
                ref_of[id(m)] = refs
        for m in weak:
            if len(entities) < lim["max_entities"]:
                c = m["candidates"][0]
                entities.append({"ref": f"e{len(entities) + 1}", "id": c["id"], "type": c["type"],
                                 "name": c["name"][:300], "mention": m["mention"][:300],
                                 "score": round(min(1.0, c["score"]), 3), "ambiguous": False, "weak": True})
        return entities, ref_of

    def _clauses(self, q: str, ext: dict[str, Any], intent: str, mentions: list[dict[str, Any]],
                 descriptors: list[dict[str, Any]], ref_of: dict[int, list[str]], dref_of: dict[int, str],
                 notes: list[str]) -> list[dict[str, Any]]:
        cfg = self.cfg
        lim = cfg["limits"]
        raw = ext["sub_queries"] if len(ext["sub_queries"]) >= 2 else []
        if not raw:
            raw = [{"text": q, "intent": intent, "operation": ext["operation"],
                    "entities": list(range(len(ext["entities"]))), "topics": ext["topics"], "_all": True}]
        clauses = []
        for sq in raw:
            ci = sq["intent"]
            text = sq["text"][: lim["max_subquery_chars"]]
            if ci == "off_topic":
                if not has_domain_anchor(text, cfg) and not (enabled("QU_REQUIRE_CUE") and len(raw) == 1):
                    notes.append("declined_clause")
                    continue
                ci = self._retrieval_intent(sq["operation"])
            if ci == "clarification":
                ci = self._retrieval_intent(sq["operation"])
                notes.append("clause_clarification_retrieved")
            idx = set(sq["entities"])
            refs: list[str] = []
            for m in mentions:
                if m["llm_index"] in idx or (sq.get("_all") and m["llm_index"] is None):
                    refs += ref_of.get(id(m), [])
            drefs = [dref_of[d["llm_index"]] for d in descriptors if d["llm_index"] in idx and d["llm_index"] in dref_of]
            clauses.append({"text": text, "intent": ci, "operation": sq["operation"], "entity_refs": refs,
                            "descriptor_refs": drefs, "topics": list(dict.fromkeys(sq["topics"]))[: lim["max_topics"]]})
        if len(raw) > 1 and clauses:
            # gazetteer-only mentions (the model missed them): bind to the clause whose text contains them
            for m in mentions:
                if m["llm_index"] is not None or id(m) not in ref_of:
                    continue
                target = next((c for c in clauses if m["mention"] in normalize(c["text"])), clauses[0])
                target["entity_refs"] += [r for r in ref_of[id(m)] if r not in target["entity_refs"]]
        etypes = {r: t for r, t in self._ref_types(ref_of, mentions).items()}
        for i, c in enumerate(clauses, 1):
            c["id"] = f"c{i}"
            c["entity_refs"] = list(dict.fromkeys(c["entity_refs"]))[: lim["max_entities"]]
            # the topic cues, when they fire, beat the model's topics
            cue = classify_topics(c["text"], cfg, [etypes[r] for r in c["entity_refs"] if r in etypes])
            if cue:
                c["topics"] = cue
            if not c["topics"]:
                implied = [cfg["entity_types"].get(etypes.get(r, ""), {}).get("implied_topic") for r in c["entity_refs"]]
                c["topics"] = [t for t in dict.fromkeys(implied) if t][: lim["max_topics"]]
        return clauses

    @staticmethod
    def _ref_types(ref_of: dict[int, list[str]], mentions: list[dict[str, Any]]) -> dict[str, str]:
        out = {}
        for m in mentions:
            for r, c in zip(ref_of.get(id(m), []), m["candidates"]):
                out[r] = c["type"]
        return out

    def _constraints(self, q: str, ext: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        """Deterministic parser first; model fields only fill gaps and only when grounded in the text."""
        c = extract_constraints(q, self.today, self.cfg)
        digits = set(re.findall(r"\d+", q))
        progs = {p["id"] for p in self.cfg["programmes"]}
        in_text = set(match_programmes(q, self.cfg["programmes"]))
        added = []
        for k, v in ext.get("constraints", {}).items():
            if k in c:
                continue
            if k in ("year_from", "year_to", "limit"):
                if not isinstance(v, int) or str(v) not in digits:
                    continue
                if k != "limit" and not 1900 <= v <= 2100:
                    continue
                if k == "limit" and not 1 <= v <= 50:
                    continue
            elif k == "programme":
                v = [p for p in v if p in progs and p in in_text]
                if not v:
                    continue
            elif self.cfg["constraint_fields"].get(k, {}).get("kind") == "enum":
                continue      # enum values (status, sort...) only from the configured cues: models invent them
            c[k] = v
            added.append(k)
        if "year_from" in c and "year_to" in c and c["year_from"] > c["year_to"]:
            c.pop("year_from")
            c.pop("year_to")
        if added:
            notes.append("llm_constraints:" + ",".join(added)[:180])
        return c

    def _clarify_question(self, q: str, lang: str, kind: str, mention: dict[str, Any] | None = None) -> dict[str, Any]:
        tpl = self.cfg["clarify_templates"]
        if kind == "entity" and mention is not None:
            return dict(self._which_one(lang, mention), kind="entity")
        if kind == "referent":
            return {"kind": "referent", "question": tpl["referent"][lang][:500], "options": []}
        if kind == "broad":
            labels = ", ".join(p["label"][lang] for p in self.cfg["populations"].values())
            return {"kind": "broad", "question": tpl["broad"][lang].format(topics=labels)[:500], "options": []}
        return {"kind": kind, "question": tpl["generic"][lang], "options": []}

    def _which_one(self, lang: str, mention: dict[str, Any]) -> dict[str, Any]:
        """'Which one do you mean?' with the candidates (or, when too many, their count per group)."""
        tpl = self.cfg["clarify_templates"]
        cands = sorted(mention["candidates"], key=lambda c: (c.get("group") or "~", c["name"]))
        n, mx = len(cands), self.cfg["entity_linking"]["max_clarify_options"]
        if n <= mx:
            opts = [{"id": c["id"], "label": f"{c['name']} ({(c.get('group') or '?').upper()})"[:200]} for c in cands]
            text = tpl["list"][lang].format(n=n, mention=mention["mention"], options="; ".join(o["label"] for o in opts))
            return {"question": text[:500], "options": opts}
        per_group: dict[str, int] = {}
        for c in cands:
            g = (c.get("group") or "?").upper()
            per_group[g] = per_group.get(g, 0) + 1
        groups = ", ".join(f"{g} {k}" for g, k in sorted(per_group.items()))
        return {"question": tpl["too_many"][lang].format(n=n, mention=mention["mention"], groups=groups)[:500],
                "options": []}

