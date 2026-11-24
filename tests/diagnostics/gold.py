"""
Gold entities of a question: which people / projects / groups a correct answer has to be about.

The ground truth stores no target entities, only the question and a reference answer. Cross-entity
questions often describe an entity instead of naming it ("the project dedicated to ..."), so the
entities are looked for in the question AND in the reference answer, using the names of corpus.json
(tests/qa_generation/extract_corpus.py). A match is a heuristic, never a proof: the diagnostics
report counts the questions left without any gold entity so the coverage is visible.

Matching rules (each one removes a false positive seen on the 508 English questions):
- Multi-word names match accent- and case-insensitively, on word boundaries.
- A single-word name ("REUSE", "SRS") matches only with its original capitalisation, and only
  from 3 characters up: "reuse" in "knowledge reuse platform" is not the project REUSE, and "5G"
  alone would match any sentence about 5G networks.
- A project is also known by its name without the parenthesis and by the prefix before " - " / ": ".
- Groups are known by a fixed table of names and acronyms; a 2-letter acronym only counts when
  followed by "group" ("IS group"), since "IS" alone is noise.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# CISUC research groups: corpus.json stores only the id ("sse"); questions use names and acronyms.
GRUPOS: dict[str, tuple[str, tuple[str, ...]]] = {
    "ac": ("Adaptive Computation", ("ACG", "AC")),
    "bai": ("bio-inspired Artificial Intelligence", ("bAI", "BAI")),
    "cms": ("Cognitive and Media Systems", ("CMS",)),
    "is": ("Information Systems", ("IS",)),
    "ncs": ("Networks, Communications, and Security", ("NCS",)),
    "sse": ("Software and Systems Engineering", ("SSE",)),
}


def norm(texto: str) -> str:
    """Lower-case, accents stripped, anything that is not a letter or digit turned into one space."""
    s = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def id_ficheiro(source_file: str) -> str:
    """"p/enriched_sse.md" -> "sse": the id extract_corpus.py gives a group (its source_file without the
    "enriched_" prefix and the ".md" suffix)."""
    return Path(source_file).name.removeprefix("enriched_").removesuffix(".md")


def _palavra(token: str, seguido_de: str = "") -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(token) + (seguido_de or r"(?![A-Za-z0-9])"))


@dataclass
class Entidade:
    tipo: str                                   # "pessoa" | "projeto" | "grupo"
    nome: str
    nomes_norm: list[str] = field(default_factory=list)              # multi-word names, normalised
    padroes_cs: list[re.Pattern[str]] = field(default_factory=list)  # case-sensitive short names in free text
    rotulos: set[str] = field(default_factory=set)                   # normalised labels a chunk about it can carry
    # Groups only: the id of the group's file. A group's chunks carry the group in Document_Title, but
    # their Entity_Name is the "##" section ("Associated Researchers"), so only the file identifies them.
    ficheiros: set[str] = field(default_factory=set)

    def citada_em(self, texto: str) -> bool:
        """Is the entity named in a free text (a question, a reference answer, a chunk prefix)?"""
        tn = norm(texto)
        if any(re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", tn) for v in self.nomes_norm):
            return True
        return any(p.search(texto) for p in self.padroes_cs)

    def e_o_chunk(self, ref: dict[str, Any]) -> bool:
        """The chunk is ABOUT the entity: its Entity_Name, or the "About: X" header of its text, is a label of it
        (a group: the chunk comes from the group's file)."""
        if self.ficheiros and id_ficheiro(ref.get("source_file", "")) in self.ficheiros:
            return True
        candidatos = {norm(ref.get("entidade", ""))}
        cabecalho = re.search(r"About:\s*([^\]|]+)", ref.get("texto", ""))
        if cabecalho:
            candidatos.add(norm(cabecalho.group(1)))
        return bool(candidatos & self.rotulos)


def _variantes_projeto(nome: str) -> list[str]:
    variantes = {nome, re.sub(r"\s*\(.*?\)", "", nome).strip()}
    for sep in (" - ", ": ", " – "):
        if sep in nome:
            variantes.add(nome.split(sep)[0].strip())
    return [v for v in variantes if v]


def _entidade_de_nomes(tipo: str, nome: str, variantes: list[str]) -> Entidade:
    ent = Entidade(tipo, nome)
    for v in variantes:
        palavras = norm(v).split()
        if len(palavras) >= 2 and len(norm(v)) >= 4:
            ent.nomes_norm.append(norm(v))
            ent.rotulos.add(norm(v))
        elif len(palavras) == 1 and len(v) >= 3:
            ent.padroes_cs.append(_palavra(v))
            ent.rotulos.add(norm(v))
    return ent


def carregar_entidades(caminho_corpus: str | Path) -> list[Entidade]:
    corpus = json.loads(Path(caminho_corpus).read_text(encoding="utf-8"))
    entidades = [_entidade_de_nomes("pessoa", p["name"], [p["name"]]) for p in corpus["people"]]
    entidades += [_entidade_de_nomes("projeto", p["name"], _variantes_projeto(p["name"])) for p in corpus["projects"]]
    for g in corpus["groups"]:
        nome, siglas = GRUPOS.get(g["id"], (g["id"].upper(), (g["id"].upper(),)))
        ent = Entidade("grupo", nome, nomes_norm=[norm(nome)], rotulos={norm(nome)}, ficheiros={g["id"]})
        for sigla in siglas:
            ent.rotulos.update({norm(sigla), f"group {norm(sigla)}"})
            if len(sigla) >= 3:
                ent.padroes_cs.append(_palavra(sigla))
            else:  # "IS", "AC": only as "IS group"
                ent.padroes_cs.append(_palavra(sigla, r"(?= groups?\b)"))
        entidades.append(ent)
    return [e for e in entidades if e.nomes_norm or e.padroes_cs]


def ouro(item: dict[str, Any], entidades: list[Entidade]) -> list[dict[str, str]]:
    """Entities the question (onde="pergunta") or only its reference answer (onde="resposta") names."""
    achadas = []
    for ent in entidades:
        na_pergunta = ent.citada_em(item["question"])
        if na_pergunta or ent.citada_em(item["ground_truth"]):
            achadas.append({"tipo": ent.tipo, "nome": ent.nome, "onde": "pergunta" if na_pergunta else "resposta"})
    return achadas
