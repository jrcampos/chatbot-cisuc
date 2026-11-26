"""Reference-based answer metrics by rule (no LLM): key-fact extraction from the
ground truth, fact coverage of answer / context, unsupported-fact proxy for
faithfulness, abstention detection, paired win/tie/loss and bootstrap CI.

Key facts of a reference answer:
  numbers   - digits (years, counts, amounts)
  names     - capitalised spans not at sentence start + acronyms (>=2 capitals)
  keywords  - content words >= 6 letters, not stopwords / generic domain words
A fact is 'present' in a text if (normalised, accent-free) all its tokens occur;
keywords match on a 6-letter prefix (cheap PT stemming).
"""
from __future__ import annotations

import random
import re
from typing import Any

from .text import normalize, strip_accents

_STOP = {"para", "pela", "pelo", "pelas", "pelos", "como", "sobre", "entre", "desde", "tambem", "atraves", "outras", "outros", "outra", "outro", "sendo", "foram", "seriam", "podem", "pode", "deste", "desta", "destes", "destas", "nesse", "nessa", "neste", "nesta", "aquele", "aquela", "quais", "qual", "quando", "onde", "porque", "investigador", "investigadora", "investigadores", "investigacao", "projeto", "projetos", "projecto", "grupo", "grupos", "cisuc", "universidade", "coimbra", "trabalho", "trabalha", "trabalhos", "atividades", "actividades", "desenvolvimento", "objetivo", "principal", "principais", "area", "areas", "relacionados", "relacionadas", "relacionado", "relacionada", "incluindo", "inclui", "include", "about", "which", "their", "research", "project", "projects", "researcher", "researchers", "group", "university", "between", "through", "including", "within"}
ABSTAIN_PATTERNS = [r"don.?t have that information", r"nao tenho (essa|esta|a) informacao", r"nao disponho",
                    r"nao (consigo|foi possivel) encontrar", r"nao tenho informacao", r"nao (ha|existe) informacao",
                    r"i do not have (that|this|the) information", r"no information (available|about)"]


def _sentences_starts(text: str) -> set[int]:
    starts = {0}
    for m in re.finditer(r"[.!?:;]\s+", text):
        starts.add(m.end())
    return starts


def extract_facts(text: str) -> dict[str, list[str]]:
    starts = _sentences_starts(text)
    names: list[str] = []
    for m in re.finditer(r"(?:[A-ZÀ-Ý][\w\-]*(?:\s+(?:de|da|do|dos|das|e|of|and|for)?\s*[A-ZÀ-Ý0-9][\w\-]*)*)", text):
        span = m.group(0).strip()
        if m.start() in starts and " " not in span and not span.isupper():
            continue     # a single capitalised word at sentence start is just grammar
        n = normalize(span)
        if len(n) >= 2 and n not in _STOP:
            names.append(n)
    for m in re.finditer(r"\b[A-Z][A-Z0-9]{1,}\b", text):
        names.append(normalize(m.group(0)))
    numbers = re.findall(r"\b\d+(?:[.,]\d+)?\b", text)
    kws = []
    name_toks = {t for n in names for t in n.split()}
    for t in normalize(text).split():
        if len(t) >= 6 and t not in _STOP and not t.isdigit() and t not in name_toks:
            kws.append(t)
    return {"numbers": sorted(set(numbers)), "names": sorted(set(names)), "keywords": sorted(set(kws))}


def _present(fact: str, toks: set[str], prefixes: set[str], kind: str) -> bool:
    if kind == "keywords":
        return fact[:6] in prefixes
    return all(t in toks for t in normalize(fact).split())


def coverage(facts: dict[str, list[str]], text: str) -> dict[str, float]:
    toks = set(normalize(text).split())
    prefixes = {t[:6] for t in toks if len(t) >= 6}
    out: dict[str, float] = {}
    hit = tot = 0
    for kind in ("numbers", "names", "keywords"):
        fs = facts[kind]
        h = sum(_present(f, toks, prefixes, kind) for f in fs)
        out[kind] = round(h / len(fs), 3) if fs else float("nan")
        hit, tot = hit + h, tot + len(fs)
    out["all"] = round(hit / tot, 3) if tot else 0.0
    out["n_facts"] = tot
    return out


def unsupported_facts(answer: str, context: str, question: str = "") -> dict[str, Any]:
    """Faithfulness proxy: hard facts (numbers, names, acronyms) in the answer that
    appear neither in the retrieved context nor in the question."""
    f = extract_facts(answer)
    hard = f["numbers"] + f["names"]
    support = set(normalize(context + " " + question).split())
    uns = [x for x in hard if not all(t in support for t in normalize(x).split())]
    return {"unsupported": sorted(set(uns)), "rate": round(len(uns) / len(hard), 3) if hard else 0.0,
            "n_hard_facts": len(hard)}


def is_abstention(answer: str) -> bool:
    t = strip_accents(answer.lower())
    return any(re.search(p, t) for p in ABSTAIN_PATTERNS)


def win_tie_loss(a: list[float], b: list[float], tie: float = 0.1) -> dict[str, int]:
    """Paired comparison: 'win' = b better than a by more than `tie`."""
    w = sum(y - x > tie for x, y in zip(a, b))
    lo = sum(x - y > tie for x, y in zip(a, b))
    return {"win": w, "tie": len(a) - w - lo, "loss": lo}


def bootstrap_paired(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> dict[str, Any]:
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]
        means.append(sum(s) / len(s))
    means.sort()
    return {"mean_diff": round(sum(d) / len(d), 4), "ci95": [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)],
            "n": len(d)}
