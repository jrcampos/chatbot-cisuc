"""Gazetteer entity linking against the closed CISUC inventory.

Exact alias n-gram lookup (longest span first) + RapidFuzz fuzzy matching on
multi-token aliases + "first name + initial" partial matching ("João C.").
Scores are heuristic similarities in [0, 1] (alias-kind prior x match
quality), NOT calibrated probabilities.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz, process

from .inventory import ALIAS_WEIGHTS
from .text import NAME_PARTICLES, normalize, strip_accents

HONORIFICS = frozenset({"prof", "professor", "professora", "dr", "dra", "doutor", "doutora", "eng",
                        "investigador", "investigadora", "researcher", "colega"})

# Tokens that announce a person right after them ("who is joão", "quem é o joao", "do Pedro").
PERSON_CUES = frozenset({"is", "e", "o", "a", "do", "da", "prof", "professor", "professora", "dr", "dra",
                         "about", "sobre", "with", "com", "by", "por", "of", "de"})

# Common PT/EN words; a 1-token alias equal to one of these never fires unless
# capitalised in the original query (or after an honorific).
COMMON_WORDS = frozenset(["a", "o", "e", "de", "da", "do", "the", "of", "and", "in", "on", "for", "to", "is", "as", "os", "um", "uma", "what", "who", "which", "where", "how", "when", "are", "was", "com", "campos", "direito", "estima", "paredes", "curado", "machado", "rocha", "cruz", "torres", "neves", "santos", "costa", "silva", "pereira", "correia", "macas", "jesus", "salazar", "bento", "gil", "martins", "lopes", "gomes", "rodrigues", "ribeiro", "marques", "data", "web", "cloud", "grid", "power", "feed", "base", "safe", "space", "atlas", "aida", "nexus", "metrics", "ai", "ml", "iot", "5g", "leader", "group", "grupo", "project", "projeto", "news"])


# Capitalised words that are not names (sentence starts, question words, honorifics, acronyms of the domain).
NOT_NAMES = frozenset(["quem", "qual", "quais", "que", "o", "a", "os", "as", "e", "em", "no", "na", "do", "da", "de",
                       "who", "what", "which", "where", "when", "how", "is", "are", "the", "tell", "show", "list",
                       "fala", "diz", "lista", "mostra", "onde", "como", "quando", "quantos", "quantas", "ha",
                       "projeto", "projetos", "project", "projects", "grupo", "group", "cisuc", "dei", "uc",
                       "professor", "professora", "prof", "dr", "dra", "eng", "doutor", "doutora", "investigador",
                       "investigadora", "researcher", "has", "have", "does", "did", "will", "e", "se", "por", "para"])


def _is_name_token(tok: str) -> bool:
    return len(tok) > 1 and tok[0].isupper() and not tok.isupper() and tok.lower() not in NOT_NAMES


@dataclass
class Candidate:
    id: str
    type: str
    name: str
    score: float
    kind: str


@dataclass
class Mention:
    start: int
    end: int
    text: str
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def best(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None


class EntityLinker:
    def __init__(self, inventory: dict[str, Any], accept_score: float = 0.8, fuzzy_cutoff: float = 88,
                 ambiguity_margin: float = 0.05, min_margin: float = 0.0, policy: str = "v1",
                 registry: dict[str, Any] | None = None) -> None:
        self.min_margin = min_margin
        self.policy = policy
        self.accept_score = accept_score
        self.fuzzy_cutoff = fuzzy_cutoff
        self.margin = ambiguity_margin
        self.entities: dict[str, dict[str, Any]] = {}
        self.alias_index: dict[str, list[tuple[str, str]]] = {}
        self.case_sensitive: dict[str, list[str]] = {}   # alias -> original surface forms
        first_names: dict[str, list[str]] = {}
        if registry is None:
            from .rules import _cfg
            registry = _cfg(None)["entity_types"]
        self.registry = registry
        self.low_info_types = {t for t, spec in registry.items() if spec.get("low_info_person")}
        for spec in registry.values():
            for e in inventory.get(spec["collection"], []):
                self.entities[e["id"]] = e
                for alias, akind in e["aliases"]:
                    self.alias_index.setdefault(alias, []).append((e["id"], akind))
                if spec["aliases"] == "person":
                    toks = normalize(e["name"]).split()
                    if toks:
                        first_names.setdefault(toks[0], []).append(e["id"])
                elif spec["aliases"] == "titled":
                    head = re.split(r"\s+[-–:]\s+|\s{2,}", e["name"], maxsplit=1)[0].strip()
                    self.case_sensitive.setdefault(normalize(head), []).append(head)
                elif spec["aliases"] == "acronym_name" and e.get("acronym"):
                    self.case_sensitive.setdefault(e["acronym"].lower(), []).append(e["acronym"])
        # unique, distinctive first names act as aliases ("Penousal")
        for fn, ids in first_names.items():
            if len(ids) == 1 and len(fn) >= 5 and fn not in COMMON_WORDS:
                self.alias_index.setdefault(fn, []).append((ids[0], "first_unique"))
        self.first_names = first_names
        # shared surnames ("Silva": 10 people) are deliberately NOT aliases; they are only used to
        # ask "which one?" when a capitalised surname is written alone
        surnames: dict[str, list[str]] = {}
        for eid, e in self.entities.items():
            if registry.get(e["type"], {}).get("aliases") == "person":
                toks = [t for t in normalize(e["name"]).split()[1:] if len(t) > 2 and t not in NAME_PARTICLES]
                for t in dict.fromkeys(toks):
                    surnames.setdefault(t, []).append(eid)
        self.shared_surnames = {t: ids for t, ids in surnames.items() if len(ids) >= 2}
        self.fuzzy_choices = [a for a in self.alias_index if len(a.split()) >= 2 and len(a) >= 8]

    # ------------------------------------------------------------------ helpers
    def _surface_ok(self, alias: str, original: str, prev_tok: str | None) -> bool:
        """Gate for 1-token aliases: needs capitalisation/acronym casing or an honorific."""
        if prev_tok in HONORIFICS or prev_tok in {"grupo", "group", "projeto", "project", "projecto"}:
            return True
        plain = strip_accents(original)
        forms = self.case_sensitive.get(alias)
        if forms:
            if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(strip_accents(f))}(?![A-Za-z0-9])", plain)
                   or re.search(rf"(?<![A-Za-z0-9]){re.escape(strip_accents(f).upper())}(?![A-Za-z0-9])", plain)
                   for f in forms):
                return True
            # acronym typed with its own mixed casing (e.g. 'bAI' for BAI): >= 2 capitals, same letters
            return any(w.lower() == alias and sum(ch.isupper() for ch in w) >= 2
                       for w in re.findall(r"[A-Za-z0-9]+", plain))
        if alias in COMMON_WORDS:
            return bool(re.search(rf"(?<![A-Za-z]){alias.capitalize()}(?![A-Za-z])", plain))
        return True

    def _weight(self, kind: str) -> float:
        return {"first_unique": 0.85}.get(kind, ALIAS_WEIGHTS.get(kind, 0.5))

    def _cands(self, hits: list[tuple[str, str]], quality: float, boost_surname: bool) -> list[Candidate]:
        best: dict[str, Candidate] = {}
        for eid, kind in hits:
            w = self._weight(kind)
            if kind == "surname" and boost_surname and len({h[0] for h in hits}) == 1:
                w = 0.85
            e = self.entities[eid]
            c = Candidate(eid, e["type"], e["name"], round(w * quality, 4), kind)
            if eid not in best or c.score > best[eid].score:
                best[eid] = c
        return sorted(best.values(), key=lambda c: (-c.score, c.id))

    # ------------------------------------------------------------------ main
    def _fragment(self, i: int, cand_ids: list[str], toks: list[str], run_of: dict[int, tuple[int, int]]) -> bool:
        """True when token i is one word of a longer capitalised name the user wrote ("Luís Rosa",
        "Mauro Filipe da Silva Pinto", a typo'd "Henrqiue Madeira") whose other words are mostly
        NOT in any candidate's name: then the single word is neither a first name to clarify nor a
        surname to resolve (v2 policy). Fuzzy matching still sees the whole window."""
        r = run_of.get(i)
        if self.policy != "v2" or r is None:
            return False
        # a sentence-initial capital ("Membros do HeartBit") is not evidence of a longer name
        others = [toks[k] for k in range(*r) if k not in (i, 0) and toks[k] not in NAME_PARTICLES]
        if not others:
            return False
        names: set[str] = set()
        for c in cand_ids:
            names |= set(normalize(self.entities[c]["name"]).split())
        return sum(t in names for t in others) / len(others) < 0.5

    def _run_best(self, i: int, cand_ids: list[str], toks: list[str],
                  run_of: dict[int, tuple[int, int]]) -> str | None:
        """The ONE candidate whose name covers most (>= 2/3) of the other words of the capitalised
        name around token i ("Maria da Graça Cristo dos Santos Lopes Rauno" -> the Maria whose name
        has graca, cristo, santos, lopes). None when no single candidate stands out."""
        r = run_of.get(i)
        if self.policy != "v2" or r is None:
            return None
        others = [toks[k] for k in range(*r) if k != i and toks[k] not in NAME_PARTICLES]
        if len(others) < 2:
            return None
        cov = sorted(((sum(t in set(normalize(self.entities[c]["name"]).split()) for t in others) / len(others), c)
                      for c in cand_ids), reverse=True)
        if cov and cov[0][0] >= 2 / 3 and (len(cov) == 1 or cov[1][0] < cov[0][0]):
            return cov[0][1]
        return None

    def link(self, query: str) -> list[Mention]:
        toks = normalize(query).split()
        used = [False] * len(toks)
        mentions: list[Mention] = []
        runs = self.name_runs(query) if self.policy == "v2" else []
        if runs and runs[-1][1] > len(toks):          # tokenisation mismatch (exotic characters): no runs
            runs = []
        run_of = {k: (a, b) for a, b in runs for k in range(a, b)}
        for n in range(min(8, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                if any(used[i:i + n]):
                    continue
                ng = " ".join(toks[i:i + n])
                hits = self.alias_index.get(ng)
                if not hits:
                    continue
                prev = toks[i - 1] if i else None
                if n == 1 and not self._surface_ok(ng, query, prev):
                    continue
                if n == 1 and len(ng) <= 2 and not self._surface_ok(ng, query, prev):
                    continue
                if n == 1 and self._fragment(i, [h[0] for h in hits], toks, run_of):
                    continue
                cands = self._cands(hits, 1.0, boost_surname=(prev in HONORIFICS or self._capitalised(ng, query)))
                mentions.append(Mention(i, i + n, ng, cands))
                for k in range(i, i + n):
                    used[k] = True
        # "first name + initial" (e.g. "João C.", "Jorge C")
        for i in range(len(toks) - 1):
            if used[i] or used[i + 1]:
                continue
            fn, ini = toks[i], toks[i + 1]
            if fn in self.first_names and len(ini) == 1 and ini.isalpha():
                ids = [pid for pid in self.first_names[fn]
                       if any(t.startswith(ini) for t in normalize(self.entities[pid]["name"]).split()[1:])]
                if ids:
                    cands = [Candidate(pid, self.entities[pid]["type"], self.entities[pid]["name"], 0.6, "first_initial") for pid in ids]
                    mentions.append(Mention(i, i + 2, f"{fn} {ini}", sorted(cands, key=lambda c: c.id)))
                    used[i] = used[i + 1] = True
        # lone shared first name, capitalised ("O que faz o João?") -> all bearers, low score
        for i, tok in enumerate(toks):
            if used[i] or tok not in self.first_names or len(self.first_names[tok]) < 2:
                continue
            prev = toks[i - 1] if i else None
            if not (self._capitalised(tok, query) or (self.policy == "v2" and prev in PERSON_CUES)):
                continue
            if self._fragment(i, self.first_names[tok], toks, run_of):
                continue
            best = self._run_best(i, self.first_names[tok], toks, run_of)
            if best:
                a, b = run_of[i]
                e = self.entities[best]
                mentions.append(Mention(a, b, " ".join(toks[a:b]), [Candidate(best, e["type"], e["name"], 0.85, "name_run")]))
                for k in range(a, b):
                    used[k] = True
                continue
            cands = [Candidate(pid, self.entities[pid]["type"], self.entities[pid]["name"], 0.4, "first_only")
                     for pid in self.first_names[tok]]
            mentions.append(Mention(i, i + 1, tok, sorted(cands, key=lambda c: c.id)))
            used[i] = True
        # lone shared surname, capitalised and not sentence-initial, or after an honorific/person cue
        if self.policy == "v2":
            for i, tok in enumerate(toks):
                if used[i] or tok not in self.shared_surnames or tok in self.alias_index:
                    continue
                prev = toks[i - 1] if i else None
                if not ((i > 0 and self._capitalised(tok, query)) or prev in HONORIFICS):
                    continue
                if self._fragment(i, self.shared_surnames[tok], toks, run_of):
                    continue
                cands = [Candidate(pid, self.entities[pid]["type"], self.entities[pid]["name"], 0.4, "surname_shared")
                         for pid in self.shared_surnames[tok]]
                mentions.append(Mention(i, i + 1, tok, sorted(cands, key=lambda c: c.id)))
                used[i] = True
        # fuzzy on remaining 2-4 token windows
        for n in (4, 3, 2):
            for i in range(len(toks) - n + 1):
                if any(used[i:i + n]):
                    continue
                ng = " ".join(toks[i:i + n])
                if len(ng) < 8:
                    continue
                res = process.extract(ng, self.fuzzy_choices, scorer=fuzz.ratio, score_cutoff=self.fuzzy_cutoff, limit=5)
                if not res:
                    continue
                hits_q: list[Candidate] = []
                for alias, sc, _ in res:
                    hits_q += self._cands(self.alias_index[alias], sc / 100.0 * 0.97, boost_surname=False)
                dedup: dict[str, Candidate] = {}
                for c in hits_q:
                    if c.id not in dedup or c.score > dedup[c.id].score:
                        dedup[c.id] = c
                mentions.append(Mention(i, i + n, ng, sorted(dedup.values(), key=lambda c: (-c.score, c.id))))
                for k in range(i, i + n):
                    used[k] = True
        return sorted(mentions, key=lambda m: m.start)

    @staticmethod
    def _capitalised(alias: str, original: str) -> bool:
        return bool(re.search(rf"(?<![A-Za-z]){re.escape(alias.capitalize())}(?![A-Za-z])", strip_accents(original)))

    @staticmethod
    def name_runs(query: str) -> list[tuple[int, int]]:
        """Token spans (start, end) of capitalised multi-word names as the user wrote them
        ("Mauro Filipe da Silva Pinto"), aligned with ``normalize(query).split()``. Function
        words, question words and honorifics never start or extend a run; lower-case name
        particles (da, de, dos...) may sit between two capitalised words."""
        raw = re.findall(r"[A-Za-z0-9€%]+", strip_accents(query))
        runs: list[tuple[int, int]] = []
        i = 0
        while i < len(raw):
            if not _is_name_token(raw[i]):
                i += 1
                continue
            j, last = i + 1, i
            while j < len(raw) and (_is_name_token(raw[j]) or (raw[j] in NAME_PARTICLES and j + 1 < len(raw)
                                                                and _is_name_token(raw[j + 1]))):
                if _is_name_token(raw[j]):
                    last = j
                j += 1
            if last > i:
                runs.append((i, last + 1))
            i = last + 1
        return runs

    def resolve(self, query: str) -> list[dict[str, Any]]:
        """Return one record per mention: resolved id or scored alternatives.

        v1: alternatives = candidates within ``ambiguity_margin`` of the best.
        v2: additionally requires a margin of ``min_margin`` over the runner-up to
            resolve (so an alias collision is NEVER resolved to its first
            candidate), and flags low-information mentions (one token, or any
            initial) so the planner can ask instead of guessing.
        """
        out = []
        for m in self.link(query):
            best = m.best
            if best is None:
                continue
            width = max(self.margin, self.min_margin) if self.policy == "v2" else self.margin
            alts = [c for c in m.candidates if best.score - c.score < width or best.score == c.score]
            resolved = best.score >= self.accept_score and len(alts) == 1
            toks = m.text.split()
            low_info = len(toks) == 1 or any(len(t) == 1 for t in toks)
            out.append({
                "mention": m.text,
                "start": m.start, "end": m.end,      # token span in normalize(query)
                "resolved": best.id if resolved else None,
                "candidates": [{"id": c.id, "type": c.type, "name": c.name, "score": c.score, "kind": c.kind,
                                "group": self.entities[c.id].get("group")}
                               for c in (alts if len(alts) > 1 else [best])],
                "ambiguous": len(alts) > 1,
                "low_info": low_info and m.best.type in self.low_info_types,
                "margin": round(best.score - (m.candidates[1].score if len(m.candidates) > 1 else 0.0), 3),
                "score": best.score,
            })
        return out
