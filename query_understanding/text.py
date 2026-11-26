"""Text normalisation shared by every query-understanding stage.

All matching (aliases, keywords, constraints) happens on the output of
``normalize`` so that PT/EN accent and case variants collapse to one form.
"""
from __future__ import annotations

import re
import unicodedata

_NON_ALNUM = re.compile(r"[^a-z0-9€%]+")

# Name particles ignored when building name aliases (PT/ES/EN).
NAME_PARTICLES = frozenset({"de", "da", "do", "das", "dos", "e", "d", "del", "van", "von"})

MAX_QUERY_CHARS = 2000


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize(text: str) -> str:
    """Lower-case, strip accents, turn punctuation into single spaces."""
    text = strip_accents(text).lower()
    return _NON_ALNUM.sub(" ", text).strip()


def tokens(text: str) -> list[str]:
    norm = normalize(text)
    return norm.split() if norm else []


def sanitize_query(raw: object) -> str:
    """Treat the user prompt as untrusted: type-check, strip control chars, cap length."""
    if not isinstance(raw, str):
        raise TypeError("query must be a string")
    cleaned = "".join(ch for ch in raw if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:MAX_QUERY_CHARS]


_PT_MARKERS = frozenset(
    ["o", "a", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "que", "qual", "quais", "quem", "onde", "como", "quando", "e", "em", "no", "na", "nos", "nas", "para", "sobre", "projeto", "projetos", "investigador", "investigadora", "grupo", "noticias", "noticia", "publicacoes", "artigos", "ha", "esta", "este", "estao", "sao", "foi", "fala", "me", "diz", "quantos", "quantas", "tem", "existe", "existem", "ultimos", "ultimas"]
)
_EN_MARKERS = frozenset(
    ["the", "a", "an", "of", "what", "which", "who", "where", "how", "when", "is", "are", "was", "were", "in", "on", "for", "about", "project", "projects", "researcher", "group", "news", "publications", "papers", "does", "do", "did", "tell", "me", "show", "list", "there", "any", "many"]
)


def detect_lang(text: str, cfg: dict | None = None) -> str:
    """Function-word vote per language (languages.yaml), plus one vote per language whose
    diacritics appear. Ties -> the configured default. Without cfg: built-in PT/EN lists."""
    toks = tokens(text)
    if cfg is None:
        langs = {"pt": (_PT_MARKERS, "ãõçáéíóúâêô"), "en": (_EN_MARKERS, "")}
        default = "en"
    else:
        langs = {k: (frozenset(v.get("markers", [])), v.get("diacritics", "")) for k, v in cfg["languages"].items()}
        default = cfg["default_language"]
    low = text.lower()
    scores = {k: sum(t in m for t in toks) + (1 if d and any(c in low for c in d) else 0) for k, (m, d) in langs.items()}
    best = max(scores.values()) if scores else 0
    winners = [k for k, v in scores.items() if v == best]
    if best == 0:
        return default
    if len(winners) > 1:
        return default if default in winners else min(winners)
    return winners[0]


# Look-alike characters used to dodge keyword filters (Cyrillic/Greek -> Latin).
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Т": "T", "Н": "H", "К": "K", "М": "M", "В": "B",
    "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SPACED = re.compile(r"\b(?:[A-Za-z]\s{1,3}){3,}[A-Za-z]\b")


def deobfuscate(text: str) -> str:
    """A second reading of the message for the SAFETY GATE only: NFKC, look-alike letters mapped
    to Latin, letters written with spaces joined ("i g n o r e" -> "ignore"), and digits inside
    words read as letters ("1gn0r3" -> "ignore"). Never used for retrieval or entity linking."""
    t = unicodedata.normalize("NFKC", text).translate(_HOMOGLYPHS)
    t = _SPACED.sub(lambda m: re.sub(r"\s", "", re.sub(r"\s{2,}", "\x00", m.group(0))).replace("\x00", " "), t)
    words = []
    for w in t.split():
        if any(c.isalpha() for c in w) and any(c in "013457@$" for c in w):
            w = w.translate(_LEET)
        words.append(w)
    return " ".join(words)

