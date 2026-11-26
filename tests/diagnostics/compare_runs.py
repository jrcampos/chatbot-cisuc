"""
Paired comparison of diagnostics runs over the same questions; the first folder is the baseline.

For each group and run: questions whose 15 final chunks hold every gold entity, answers that cite every gold
entity, refusals (split by whether the reference answer itself says the text does not hold the information),
the prompt size, and the exact McNemar p-value of each run against the baseline (only questions that changed
state count, so the noise of a single run is not mistaken for an effect).

Usage:  DIAG_CORPUS_FILE=... python3 compare_runs.py BASE_DIR RUN_DIR [RUN_DIR ...]
Writes compare_runs.md in the current folder (override with COMPARE_OUT).
"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_traces as at  # noqa: E402
import gold  # noqa: E402

# The reference answer says the text does not name / give the information (so a refusal is half right).
REF_SEM_INFO = re.compile(
    r"((does not|do not|doesn't) (identify|mention|name|specif|list|provide|state|describe)|not (explicitly )?named|without naming"
    r"|is not (explicitly )?(mentioned|named|identified|specified)|no [^.]{0,60} (is|are) (explicitly )?(named|mentioned|identified)|generically)",
    re.I)


def mcnemar(piora: int, melhora: int) -> float:
    """Exact two-sided McNemar p from the discordant pairs (worse, better)."""
    n = piora + melhora
    if n == 0:
        return 1.0
    k = min(piora, melhora)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def estado(rec: dict[str, Any], entidades, por_chave) -> dict[str, Any]:
    diag = rec["diagnostico"]
    refs = at.refs_da_pergunta(diag)
    ents = [por_chave[(g["tipo"], g["nome"])] for g in gold.ouro({"question": rec["question"], "ground_truth": rec["ground_truth"]}, entidades)]
    finais = [o["id"] for o in diag["intercalacao"]["ordem"]]
    resposta = diag["resposta"] or ""
    return {"tem_ouro": bool(ents),
            "contexto": bool(ents) and all(any(at.chunk_ok(e, refs[i], "estrito") for i in finais) for e in ents),
            "cita": bool(ents) and all(e.citada_em(resposta) for e in ents),
            "recusa": bool(diag["recusa"]), "ref_sem_info": bool(REF_SEM_INFO.search(rec["ground_truth"])),
            "tokens": (diag.get("uso_llm") or {}).get("prompt_tokens")}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    pastas = [Path(a) for a in argv]
    runs = [at.carregar(p / "traces.jsonl") for p in pastas]
    entidades = gold.carregar_entidades(os.environ["DIAG_CORPUS_FILE"])
    por_chave = {(e.tipo, e.nome): e for e in entidades}
    comuns = set.intersection(*(set(r) for r in runs))
    estados = [{i: estado(r[i], entidades, por_chave) for i in comuns} for r in runs]
    L = ["# Comparação de corridas (emparelhada)", "", f"Perguntas comuns às {len(runs)} corridas: {len(comuns)}. Base: `{pastas[0].name}`.",
         "'Recusas ref. sem info' = recusas em perguntas cuja resposta de referência diz que o texto não dá a informação "
         "(regex, aproximado). p = McNemar exato contra a base, só sobre perguntas que mudaram; (−b/+m) = piora/melhora.", ""]
    for g in at.GRUPOS:
        ids = sorted(i for i in comuns if runs[0][i]["grupo"] == g)
        ids_ouro = [i for i in ids if estados[0][i]["tem_ouro"]]
        if not ids:
            continue
        linhas = []
        for pasta, est in zip(pastas, estados):
            def n(campo, est=est):
                return sum(est[i][campo] for i in ids_ouro)

            def p(campo, est=est):
                if est is estados[0]:
                    return "–"
                b = sum(estados[0][i][campo] and not est[i][campo] for i in ids_ouro)
                m = sum(not estados[0][i][campo] and est[i][campo] for i in ids_ouro)
                return f"{mcnemar(b, m):.3f} (−{b}/+{m})"
            sem_info = [i for i in ids if est[i]["ref_sem_info"]]
            com_info = [i for i in ids if not est[i]["ref_sem_info"]]
            toks = sorted(est[i]["tokens"] for i in ids if est[i]["tokens"] is not None)
            linhas.append([pasta.name, at.pct(n("contexto"), len(ids_ouro)), at.pct(n("cita"), len(ids_ouro)), p("cita"),
                           at.pct(sum(est[i]["recusa"] for i in ids), len(ids)), p("recusa"),
                           at.pct(sum(est[i]["recusa"] for i in sem_info), len(sem_info)),
                           at.pct(sum(est[i]["recusa"] for i in com_info), len(com_info)),
                           toks[len(toks) // 2] if toks else "–"])
        L += [f"## {g} ({len(ids)} perguntas, {len(ids_ouro)} com ouro)", ""]
        L += at.tabela(["Corrida", "Contexto completo", "Cita todas", "p (cita)", "Recusas", "p (recusa)",
                        "Recusas ref. sem info", "Recusas ref. com resposta", "Tokens do prompt (mediana)"], linhas)
    texto = "\n".join(L)
    Path(os.environ.get("COMPARE_OUT", "compare_runs.md")).write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
