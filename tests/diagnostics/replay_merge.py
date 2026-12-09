"""
Offline replay of the merge step on the traces of a diagnostics run: what would the 15 final contexts
hold if the per-query lists were combined by another rule? No network, no models, no LLM.

Each query's list is its cross-encoder ranking (trace["rerank"], up to the 30-chunk pool), so every rule
below is applied to the SAME retrieval the real run did. `atual` is the orchestrator's rule
(intercalar_resultados, twice: the keyword lists first, then [question list, keyword result]); the replay
checks it reproduces the recorded final list before trusting the other rules.

Limit: the pool of a real RAG call with top_k=K is max(2K, 20) chunks; the trace holds the 30 of top_k=15,
so K > 15 is slightly understated (the real pool would be larger). Cross-encoder logits are only comparable
inside one query: `ce_global` sorts across queries anyway, as a naive baseline, not as a candidate.

Configuration (environment, same as analyze_traces.py):
  DIAG_OUT_DIR       folder with traces.jsonl; replay_merge.md and replay_merge.csv are written next to it
  DIAG_CORPUS_FILE   corpus.json
"""

from __future__ import annotations

import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_traces as at  # noqa: E402
import gold  # noqa: E402

TOP_K_REAL = 15
GRUPOS_CRUZADAS = ("pessoa_projeto", "grupo_projeto")


# ---------------------------------------------------------------- merge rules (lists of chunk ids)

def intercalar(listas: list[list[str]], k: int) -> list[str]:
    """Round-robin, deduplicated, cut to k: orchestrator.intercalar_resultados on ids."""
    vistos: set[str] = set()
    saida: list[str] = []
    for pos in range(max((len(lista) for lista in listas), default=0)):
        for lista in listas:
            if pos < len(lista) and lista[pos] not in vistos:
                vistos.add(lista[pos])
                saida.append(lista[pos])
    return saida[:k]


# Every rule is called as regra(listas, scores, k, entidade): `entidade` maps chunk id -> what the chunk is about
# (see chave_entidade); only the diversity rules use it.

def chave_entidade(ref: dict[str, Any]) -> str:
    """What a chunk is about, as gold.py sees it: the group's file for a group (its Entity_Name is only a section),
    else the Entity_Name (or the 'About: X' header of the text). Not source_file: all researchers share one file."""
    if ref.get("tipo") == "research_group":
        return ref.get("source_file", "")
    cabecalho = re.search(r"About:\s*([^\]|]+)", ref.get("texto", ""))
    return gold.norm(ref.get("entidade") or (cabecalho.group(1) if cabecalho else ref.get("id", "")))

def atual(listas, _scores, k, _entidade=None):
    return intercalar([listas[0], intercalar(listas[1:], k)], k)


def plano(listas, _scores, k, _entidade=None):
    """Every query on the same footing: the question has 1/(n+1) of the slots, not half."""
    return intercalar(listas, k)


def so_pergunta(listas, _scores, k, _entidade=None):
    return listas[0][:k]


def so_alvos(listas, _scores, k, _entidade=None):
    return intercalar(listas[1:], k)


def rrf_consultas(listas, _scores, k, _entidade=None, c: int = 60):
    """Reciprocal rank fusion ACROSS queries: a chunk several queries return beats one a single query ranks high.
    (Weighting the question more is pointless with c=60: from weight 2 on it is just `so_pergunta`.)"""
    pontos: dict[str, float] = defaultdict(float)
    for lista in listas:
        for rank, id_ in enumerate(lista, 1):
            pontos[id_] += 1.0 / (c + rank)
    return sorted(pontos, key=lambda i: -pontos[i])[:k]


def ce_global(listas, scores, k, _entidade=None):
    """Union sorted by cross-encoder logit across queries (logits are not comparable between queries)."""
    melhor: dict[str, float] = {}
    for lista in listas:
        for id_ in lista:
            melhor[id_] = max(melhor.get(id_, float("-inf")), scores[id_])
    return sorted(melhor, key=lambda i: -melhor[i])[:k]


def com_limite_por_entidade(maximo: int) -> Callable:
    """The current merge order, but at most `maximo` chunks of the same entity come first; the chunks over the
    limit only fill the k slots when too few other entities exist (so the context is never shorter)."""
    def regra(listas, _scores, k, entidade=None):
        entidade = entidade or {}
        ordem = intercalar([listas[0], intercalar(listas[1:], 10**6)], 10**6)
        contagem: dict[str, int] = defaultdict(int)
        dentro, fora = [], []
        for id_ in ordem:
            chave = entidade.get(id_, id_)
            if contagem[chave] < maximo:
                contagem[chave] += 1
                dentro.append(id_)
            else:
                fora.append(id_)
        return (dentro + fora)[:k]
    return regra


REGRAS: dict[str, Callable] = {
    "atual": atual, "plano": plano, "rrf_consultas": rrf_consultas, "ce_global": ce_global,
    "so_pergunta": so_pergunta, "so_alvos": so_alvos,
    "max1": com_limite_por_entidade(1), "max2": com_limite_por_entidade(2), "max3": com_limite_por_entidade(3),
}
DESCRICAO = {"atual": "orquestrador atual", "plano": "round-robin simples (a pergunta sem metade)",
             "rrf_consultas": "RRF entre consultas, pesos iguais",
             "ce_global": "ordenar por logit do cross-encoder (não comparável)", "so_pergunta": "só a pergunta inteira",
             "so_alvos": "só os alvos", "max1": "ordem atual, no máx. 1 chunk por entidade",
             "max2": "ordem atual, no máx. 2 chunks por entidade", "max3": "ordem atual, no máx. 3 chunks por entidade"}
# (rule, K) pairs of the report; K = 15 is the real context size, the others show what more room would buy.
CASOS = [(nome, 15) for nome in REGRAS] + [(n, k) for n in ("atual", "max2") for k in (20, 25, 30)]
# The same rules with each query's list ordered by the CE+RRF fusion (1/(60+rank_ce) + 1/(60+rank_rrf)).
CASOS += [(f"{n}_fusao", k) for n in ("atual", "max2") for k in (15, 22, 30)]
DESCRICAO.update({f"{n}_fusao": f"{DESCRICAO[n]}, listas por fusão CE+RRF" for n in ("atual", "max2")})


# ---------------------------------------------------------------- per question

def listas_da_pergunta(diag: dict[str, Any], k: int, fusao: bool = False) -> tuple[list[list[str]], dict[str, float]]:
    """Per query: chunk ids by cross-encoder rank (top k of the recorded pool); plus each chunk's best logit.
    fusao=True orders each query's pool by 1/(60+rank_ce) + 1/(60+rank_rrf) instead (a chunk missing from the RRF list
    gets the rank after its last)."""
    listas, scores = [], {}
    for c in diag["consultas"]:
        ordenado = sorted(c["trace"]["rerank"], key=lambda e: e["rank_ce"])
        if fusao:
            rrf = {e["id"]: e["rank"] for e in c["trace"].get("rrf", [])}
            fim = len(rrf) + 1
            ordenado = sorted(ordenado, key=lambda e: -(1 / (60 + e["rank_ce"]) + 1 / (60 + rrf.get(e["id"], fim))))
        listas.append([e["id"] for e in ordenado[:k]])
        for e in ordenado:
            scores[e["id"]] = max(scores.get(e["id"], float("-inf")), e["score_ce"])
    return listas, scores


def fidelidade(recs: dict[int, dict[str, Any]]) -> tuple[int, int]:
    """(questions whose replayed `atual` equals the recorded final list in order, questions)."""
    iguais = 0
    for r in recs.values():
        listas, scores = listas_da_pergunta(r["diagnostico"], TOP_K_REAL)
        if atual(listas, scores, TOP_K_REAL) == [o["id"] for o in r["diagnostico"]["intercalacao"]["ordem"]]:
            iguais += 1
    return iguais, len(recs)


def avaliar(rec: dict[str, Any], golds: list[dict[str, str]], por_chave: dict, nome: str, k: int) -> dict[str, Any]:
    """Which gold entities the rule's k chunks hold, and how clean the context is."""
    diag = rec["diagnostico"]
    refs = at.refs_da_pergunta(diag)
    fusao = nome.endswith("_fusao")
    listas, scores = listas_da_pergunta(diag, max(k, TOP_K_REAL), fusao)
    if k <= TOP_K_REAL:  # the real run only had each query's top 15
        listas = [lista[:TOP_K_REAL] for lista in listas]
    ids = REGRAS[nome.removesuffix("_fusao")](listas, scores, k, {i: chave_entidade(ref) for i, ref in refs.items()})
    ents = [(g, por_chave[(g["tipo"], g["nome"])]) for g in golds]
    achadas = [any(at.chunk_ok(e, refs[i], "estrito") for i in ids) for _, e in ents]
    nos5 = [any(at.chunk_ok(e, refs[i], "estrito") for i in ids[:5]) for _, e in ents]
    uteis = sum(any(at.chunk_ok(e, refs[i], "estrito") for _, e in ents) for i in ids)
    return {"idx": rec["idx"], "grupo": rec["grupo"], "regra": nome, "k": k,
            "origens": [g["onde"] for g, _ in ents], "achadas": achadas, "nos5": nos5,
            "todas": all(achadas), "pureza": uteis / len(ids) if ids else 0.0}


# ---------------------------------------------------------------- report

def agregar(linhas: list[dict[str, Any]], grupo: str, nome: str, k: int) -> list[str]:
    sel = [l for l in linhas if l["grupo"] == grupo and l["regra"] == nome and l["k"] == k]
    ent = [(o, a, c) for l in sel for o, a, c in zip(l["origens"], l["achadas"], l["nos5"])]
    por_origem = {o: [a for oo, a, _ in ent if oo == o] for o in ("pergunta", "resposta")}
    return [at.pct(sum(a for _, a, _ in ent), len(ent)), at.pct(sum(por_origem["pergunta"]), len(por_origem["pergunta"])),
            at.pct(sum(por_origem["resposta"]), len(por_origem["resposta"])), at.pct(sum(c for _, _, c in ent), len(ent)),
            at.pct(sum(l["todas"] for l in sel), len(sel)), f"{sum(l['pureza'] for l in sel) / len(sel):.2f}" if sel else "–"]


def tecto(recs, golds_por_idx, por_chave) -> list[list[Any]]:
    linhas = []
    for g in GRUPOS_CRUZADAS + ("controlo",):
        tot = topo = pool = 0
        for r in recs.values():
            if r["grupo"] != g:
                continue
            refs = at.refs_da_pergunta(r["diagnostico"])
            etapas, _ = at.ids_por_etapa(r["diagnostico"])
            for gd in golds_por_idx[r["idx"]]:
                ent = por_chave[(gd["tipo"], gd["nome"])]
                tot += 1
                topo += any(at.chunk_ok(ent, refs[i], "estrito") for i in etapas["topo_consulta"] if i in refs)
                pool += any(at.chunk_ok(ent, refs[i], "estrito") for i in etapas["pool"] if i in refs)
        linhas.append([g, tot, at.pct(topo, tot), at.pct(pool, tot)])
    return linhas


def relatorio(linhas, recs, golds_por_idx, por_chave, iguais: int, total: int) -> list[str]:
    L = ["# Replay do merge sobre os traços", "",
         f"Perguntas: {total}. Fidelidade: a regra `atual` reproduz a lista final gravada em {iguais}/{total} perguntas "
         f"({at.pct(iguais, total)}).", ""]
    if iguais < total:
        L += ["> **Aviso:** o replay não reproduz o merge real em todas as perguntas. Os resultados abaixo valem pela comparação "
              "entre regras, não como número absoluto; ver as perguntas que diferem antes de tirar conclusões.", ""]
    L += ["Leitura estrita; ouro de gold.py. 'Nomeadas' = entidades nomeadas na pergunta; 'Salto' = só na resposta de referência. "
          "'Pureza' = fração dos K chunks que são sobre alguma entidade ouro (o preço de aumentar K ou de meter mais consultas).", ""]
    cabecalho = ["Regra", "K", "Entidades", "...nomeadas", "...salto", "Entidades nos 5 1ºs", "Perguntas completas", "Pureza"]
    for g in GRUPOS_CRUZADAS + ("controlo",):
        n = sum(1 for r in recs.values() if r["grupo"] == g and golds_por_idx[r["idx"]])
        L += [f"## {g} ({n} perguntas com ouro)", ""]
        L += at.tabela(cabecalho, [[f"{nome} ({DESCRICAO[nome]})", k, *agregar(linhas, g, nome, k)] for nome, k in CASOS])
    L += ["## Tecto do que o merge pode recuperar", "",
          "Entidades presentes no top 15 de ALGUMA consulta ou no pool de rerank de alguma: nenhuma regra de merge "
          "sobre estas listas passa daí.", ""]
    L += at.tabela(["Grupo", "Entidades", "Top 15 de alguma consulta", "Pool de alguma consulta"], tecto(recs, golds_por_idx, por_chave))
    return L


def main() -> int:
    out_dir = Path(os.environ["DIAG_OUT_DIR"])
    recs = at.carregar(out_dir / "traces.jsonl")
    if not recs:
        print("[ERRO] traces.jsonl não tem nenhum diagnóstico.")
        return 1
    entidades = gold.carregar_entidades(os.environ["DIAG_CORPUS_FILE"])
    por_chave = {(e.tipo, e.nome): e for e in entidades}
    golds_por_idx = {i: gold.ouro({"question": r["question"], "ground_truth": r["ground_truth"]}, entidades) for i, r in recs.items()}

    linhas = [avaliar(r, golds_por_idx[i], por_chave, nome, k)
              for i, r in recs.items() if golds_por_idx[i] for nome, k in CASOS]
    iguais, total = fidelidade(recs)
    (out_dir / "replay_merge.md").write_text("\n".join(relatorio(linhas, recs, golds_por_idx, por_chave, iguais, total)), encoding="utf-8")
    with (out_dir / "replay_merge.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "grupo", "regra", "k", "entidades", "achadas", "todas", "pureza"])
        for l in linhas:
            w.writerow([l["idx"], l["grupo"], l["regra"], l["k"], len(l["achadas"]), sum(l["achadas"]), l["todas"], f"{l['pureza']:.3f}"])
    print(f"[REPLAY] {out_dir / 'replay_merge.md'}  (fidelidade {iguais}/{total})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
