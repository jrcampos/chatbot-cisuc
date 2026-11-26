"""
Offline analysis of <DIAG_OUT_DIR>/traces.jsonl (written by collect_traces.py): where, along the
pipeline, does each entity a question needs get lost? No network, no models.

Stages an entity has to survive, in order:
  uniao          recovered by BM25 or the vector search (any of the question's queries)
  pool           inside the top-N of the fusion that is handed to the cross-encoder
  topo_consulta  in the cross-encoder's top 15 of at least one query
  final15        in the 15 chunks the orchestrator kept after merging the queries
  final5         among the first 5 of them (what the Ragas precision metric looks at)
  resposta       named in the generated answer (only when the run generated answers)
The FIRST stage an entity is missing from is where it is "lost". "Present" has two readings:
  estrito   a chunk ABOUT the entity (its Entity_Name / "About:" header) reached the stage
  lenient   ... or a chunk whose first 240 characters name it
The gold entities of a question come from gold.py (corpus names found in the question or in the
reference answer), a heuristic whose coverage the report states.

Configuration (environment):
  DIAG_OUT_DIR       folder holding traces.jsonl; report.md and the CSVs are written next to it
  DIAG_CORPUS_FILE   corpus.json (tests/qa_generation/extract_corpus.py)
  DIAG_RAGAS_CSV     optional: ragas_evaluation_results.csv of a previous run, joined by question text
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gold  # noqa: E402

ETAPAS = ("uniao", "pool", "topo_consulta", "final15", "final5", "resposta")
TODAS_AS_ETAPAS = ("bm25", "vetorial") + ETAPAS
NOME_ETAPA = {
    "bm25": "BM25", "vetorial": "Vetorial", "uniao": "União (BM25+vet.)", "pool": "Pool de rerank",
    "topo_consulta": "Top 15 por consulta", "final15": "15 finais", "final5": "5 primeiros", "resposta": "Na resposta",
}
PERDA = {
    "uniao": "Nunca recuperada (BM25 e vetorial falham)",
    "pool": "Perdida no corte do pool (fusão RRF)",
    "topo_consulta": "Perdida no cross-encoder (fora do top 15 de todas as consultas)",
    "final15": "Perdida na intercalação e no corte final",
    "final5": "Presente, mas fora dos 5 primeiros contextos",
    "resposta": "No contexto, mas ausente da resposta",
    "ok": "Chegou ao fim do pipeline",
}
GRUPOS = ("pessoa_projeto", "grupo_projeto", "controlo")
METRICAS_RAGAS = ("context_precision_topk", "llm_context_precision_with_reference", "context_recall", "faithfulness", "answer_relevancy")


# ---------------------------------------------------------------- leitura

def carregar(caminho: Path) -> dict[int, dict[str, Any]]:
    """Last successful record of each question (a resumed run may hold several attempts)."""
    registos: dict[int, dict[str, Any]] = {}
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        if linha.strip():
            r = json.loads(linha)
            if r.get("diagnostico"):
                registos[r["idx"]] = r
    return registos


def refs_da_pergunta(diag: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """id -> chunk reference (entity labels, text prefix) for every chunk any stage of this question saw."""
    refs: dict[str, dict[str, Any]] = {}
    for c in diag["consultas"]:
        for e in c["trace"]["rrf"]:
            refs.setdefault(e["id"], e)
    for o in diag["intercalacao"]["ordem"] + diag["intercalacao"]["perdidos"]:
        refs.setdefault(o["id"], o)
    return refs


def ids_por_etapa(diag: dict[str, Any]) -> tuple[dict[str, set[str]], list[str]]:
    tracos = [c["trace"] for c in diag["consultas"]]
    ordem = [o["id"] for o in diag["intercalacao"]["ordem"]]
    return {
        "bm25": {d["id"] for t in tracos for d in t["bm25"]["docs"]},
        "vetorial": {d["id"] for t in tracos for d in t["vetorial"]["docs"]},
        "uniao": {e["id"] for t in tracos for e in t["rrf"]},
        "pool": {i for t in tracos for i in t["pool"]},
        "topo_consulta": {i for t in tracos for i in t["final"]},
        "final15": set(ordem),
        "final5": set(ordem[:5]),
    }, ordem


def chunk_ok(ent: gold.Entidade, ref: dict[str, Any], modo: str) -> bool:
    if ent.e_o_chunk(ref):
        return True
    return modo == "lenient" and ent.citada_em(ref.get("texto", ""))


# ---------------------------------------------------------------- por pergunta

def analisar_entidades(rec: dict[str, Any], golds: list[dict[str, str]], por_chave: dict, modo: str) -> list[dict[str, Any]]:
    diag = rec["diagnostico"]
    refs = refs_da_pergunta(diag)
    etapas, _ = ids_por_etapa(diag)
    alvos = " | ".join(diag["alvos"])
    linhas = []
    for g in golds:
        ent = por_chave[(g["tipo"], g["nome"])]
        presente: dict[str, bool | None] = {e: any(chunk_ok(ent, refs[i], modo) for i in ids if i in refs) for e, ids in etapas.items()}
        presente["resposta"] = None if diag["resposta"] is None else ent.citada_em(diag["resposta"])
        perda = next((e for e in ETAPAS if presente[e] is False), "ok")
        linhas.append({"idx": rec["idx"], "grupo": rec["grupo"], "modo": modo, "tipo": g["tipo"], "entidade": g["nome"],
                       "onde": g["onde"], "em_alvos": ent.citada_em(alvos),
                       **{f"em_{e}": presente[e] for e in TODAS_AS_ETAPAS}, "perda": perda})
    return linhas


def metricas_ordem(rec: dict[str, Any], ents: list[gold.Entidade], modo: str) -> dict[str, float]:
    diag = rec["diagnostico"]
    refs = refs_da_pergunta(diag)
    _, ordem = ids_por_etapa(diag)
    rel = [any(chunk_ok(e, refs[i], modo) for e in ents) for i in ordem]

    def ndcg(k: int) -> float:
        ganho = sum(1 / math.log2(p + 2) for p, r in enumerate(rel[:k]) if r)
        ideal = sum(1 / math.log2(p + 2) for p in range(min(k, sum(rel))))
        return ganho / ideal if ideal else 0.0

    primeiro = next((p for p, r in enumerate(rel) if r), None)
    return {"hit5": float(any(rel[:5])), "mrr": 1 / (primeiro + 1) if primeiro is not None else 0.0,
            "ndcg5": ndcg(5), "ndcg15": ndcg(15)}


def linhas_scores(rec: dict[str, Any], ents: list[gold.Entidade], modo: str) -> list[dict[str, Any]]:
    """One row per chunk of each query's rerank pool, with both scores and whether it is about a gold entity."""
    saida = []
    for c in rec["diagnostico"]["consultas"]:
        t = c["trace"]
        rrf = {e["id"]: e for e in t["rrf"]}
        ce = {e["id"]: e for e in t["rerank"]}
        no_topo = set(t["final"])
        for pid in t["pool"]:
            ref = rrf[pid]
            saida.append({"idx": rec["idx"], "grupo": rec["grupo"], "consulta": c["indice"], "id": pid,
                          "entidade": ref["entidade"], "tipo": ref["tipo"], "rank_rrf": ref["rank"], "rrf": ref["rrf"],
                          "rank_bm25": ref["rank_bm25"], "rank_vetorial": ref["rank_vetorial"],
                          "rank_ce": ce[pid]["rank_ce"], "score_ce": ce[pid]["score_ce"],
                          "ouro": any(chunk_ok(e, ref, modo) for e in ents), "no_topo": pid in no_topo, "top_k": t["top_k"]})
    return saida


def auc(positivos: list[float], negativos: list[float]) -> float | None:
    if not positivos or not negativos:
        return None
    ganhos = sum((p > n) + 0.5 * (p == n) for p in positivos for n in negativos)
    return ganhos / (len(positivos) * len(negativos))


# ---------------------------------------------------------------- formatação

def pct(n: float, d: float) -> str:
    return f"{100 * n / d:.0f}%" if d else "–"


def med(valores: list[float], casas: int = 2) -> str:
    return f"{statistics.mean(valores):.{casas}f}" if valores else "–"


def tabela(cabecalho: list[str], linhas: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(cabecalho) + " |", "|" + "---|" * len(cabecalho)] + ["| " + " | ".join(str(c) for c in l) + " |" for l in linhas] + [""]


# ---------------------------------------------------------------- relatório

def seccao_ouro(recs, golds_por_idx) -> list[str]:
    linhas = []
    for g in GRUPOS:
        idxs = [i for i, r in recs.items() if r["grupo"] == g]
        com = [i for i in idxs if golds_por_idx[i]]
        n_ent = [len(golds_por_idx[i]) for i in com]
        so_resposta = sum(1 for i in com for x in golds_por_idx[i] if x["onde"] == "resposta")
        linhas.append([g, len(idxs), len(com), len(idxs) - len(com), med(n_ent), pct(so_resposta, sum(n_ent))])
    return ["## 1. Cobertura do ouro (entidades que cada resposta correta exige)", "",
            "O ouro é uma heurística (nomes do corpus achados na pergunta ou na resposta de referência). "
            "As perguntas sem ouro ficam fora das métricas por entidade.", ""] + \
        tabela(["Grupo", "Perguntas", "Com ouro", "Sem ouro", "Entidades por pergunta", "Entidades só na resposta"], linhas)


def seccao_funil(linhas_ent: list[dict], modo: str, titulo: str) -> list[str]:
    por_ent, por_perg = [], []
    for g in GRUPOS:
        ls = [l for l in linhas_ent if l["grupo"] == g and l["modo"] == modo]
        linha = [g, len(ls)]
        for e in TODAS_AS_ETAPAS:
            vs = [l[f"em_{e}"] for l in ls if l[f"em_{e}"] is not None]
            linha.append(pct(sum(vs), len(vs)) if vs else "–")
        por_ent.append(linha)
        qs = defaultdict(list)
        for l in ls:
            qs[l["idx"]].append(l)
        linha_q = [g, len(qs)]
        for e in TODAS_AS_ETAPAS:
            vs = [all(x[f"em_{e}"] for x in v) for v in qs.values() if all(x[f"em_{e}"] is not None for x in v)]
            linha_q.append(pct(sum(vs), len(vs)) if vs else "–")
        por_perg.append(linha_q)
    cab = ["Grupo", "N"] + [NOME_ETAPA[e] for e in TODAS_AS_ETAPAS]
    return [f"### {titulo}", "", "**% das entidades ouro presentes em cada etapa** (N = entidades)", ""] + tabela(cab, por_ent) + \
        ["**% das perguntas com TODAS as entidades ouro presentes** (N = perguntas)", ""] + tabela(cab, por_perg)


def seccao_perdas(linhas_ent: list[dict], modo: str) -> list[str]:
    contagem = {g: Counter(l["perda"] for l in linhas_ent if l["grupo"] == g and l["modo"] == modo) for g in GRUPOS}
    totais = {g: sum(contagem[g].values()) for g in GRUPOS}
    linhas = [[PERDA[p]] + [f"{contagem[g][p]} ({pct(contagem[g][p], totais[g])})" for g in GRUPOS] for p in PERDA]
    # inside "nunca recuperada": was the entity named by the keywords, or could the extraction never know it?
    extra = []
    for g in GRUPOS:
        nunca = [l for l in linhas_ent if l["grupo"] == g and l["modo"] == modo and l["perda"] == "uniao"]
        nomeada = [l for l in nunca if l["em_alvos"]]
        falha_extracao = [l for l in nunca if not l["em_alvos"] and l["onde"] == "pergunta"]
        salto = [l for l in nunca if not l["em_alvos"] and l["onde"] == "resposta"]
        extra.append([g, len(nunca), pct(len(nomeada), len(nunca)), pct(len(falha_extracao), len(nunca)), pct(len(salto), len(nunca))])
    return [f"### Atribuição da perda ({modo})", ""] + tabela(["Onde se perde (primeira etapa em falta)"] + list(GRUPOS), linhas) + \
        ["**Das entidades nunca recuperadas: o que se passou com as palavras-chave?**", ""] + \
        tabela(["Grupo", "Nunca recuperadas", "Nomeada nos alvos (a pesquisa falhou)",
                "Nomeada na pergunta mas não nos alvos (a extração falhou)",
                "Só na resposta de referência (a pergunta não a nomeia: o salto)"], extra)


def seccao_origem(linhas_ent: list[dict], modo: str) -> list[str]:
    """The loss attribution of the cross-entity questions split by where the entity comes from: named in
    the question, or only in the reference answer (the second hop: the question describes it indirectly)."""
    cruzadas = [l for l in linhas_ent if l["grupo"] != "controlo" and l["modo"] == modo]
    por_onde = {o: Counter(l["perda"] for l in cruzadas if l["onde"] == o) for o in ("pergunta", "resposta")}
    totais = {o: sum(c.values()) for o, c in por_onde.items()}
    linhas = [[PERDA[p]] + [f"{por_onde[o][p]} ({pct(por_onde[o][p], totais[o])})" for o in ("pergunta", "resposta")] for p in PERDA]
    return [f"### Perdas nas perguntas cruzadas segundo a origem da entidade ({modo})", "",
            f"Entidades: {totais['pergunta']} nomeadas na pergunta, {totais['resposta']} só na resposta de referência.", ""] + \
        tabela(["Onde se perde", "Nomeada na pergunta", "Só na resposta (salto)"], linhas)


def seccao_ordem(recs, golds_por_idx, por_chave, modo: str) -> list[str]:
    linhas = []
    for g in GRUPOS:
        ms = [metricas_ordem(r, [por_chave[(x["tipo"], x["nome"])] for x in golds_por_idx[i]], modo)
              for i, r in recs.items() if r["grupo"] == g and golds_por_idx[i]]
        linhas.append([g, len(ms)] + [med([m[k] for m in ms], 3) for k in ("hit5", "mrr", "ndcg5", "ndcg15")])
    return [f"## 3. Ordenação da lista final ({modo})", "",
            "Relevante = chunk sobre alguma entidade ouro. O nDCG usa os relevantes que chegaram aos 15 finais "
            "(mede a ordem do que chegou, não o que ficou de fora).", ""] + \
        tabela(["Grupo", "Perguntas", "hit@5", "MRR", "nDCG@5", "nDCG@15"], linhas)


def seccao_scores(todas_linhas: list[dict]) -> list[str]:
    out = ["## 4. Scores: a fusão e o cross-encoder separam o que é ouro?", "",
           "AUC = probabilidade de um chunk ouro ficar acima de um chunk não ouro, por consulta, dentro do pool "
           "(0,5 = ao acaso). Os scores do cross-encoder são logits do modelo: só se comparam dentro da mesma consulta.", ""]
    linhas_auc, linhas_cut, linhas_shift = [], [], []
    for g in GRUPOS:
        ls = [l for l in todas_linhas if l["grupo"] == g]
        por_consulta: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for l in ls:
            por_consulta[(l["idx"], l["consulta"])].append(l)
        a_rrf, a_ce, margens, deltas = [], [], [], []
        for grupo in por_consulta.values():
            pos, neg = [l for l in grupo if l["ouro"]], [l for l in grupo if not l["ouro"]]
            for lista, chave in ((a_rrf, "rrf"), (a_ce, "score_ce")):
                v = auc([l[chave] for l in pos], [l[chave] for l in neg])
                if v is not None:
                    lista.append(v)
            corte = [l["score_ce"] for l in grupo if l["rank_ce"] == min(len(grupo), grupo[0]["top_k"])]
            for l in pos:
                deltas.append(l["rank_rrf"] - l["rank_ce"])
                if not l["no_topo"] and corte:
                    margens.append(corte[0] - l["score_ce"])
        linhas_auc.append([g, len(a_rrf), med(a_rrf, 3), med(a_ce, 3)])
        linhas_cut.append([g, len(margens), f"{statistics.median(margens):.2f}" if margens else "–"])
        linhas_shift.append([g, len(deltas), pct(sum(d > 0 for d in deltas), len(deltas)), pct(sum(d < 0 for d in deltas), len(deltas)),
                             pct(sum(d == 0 for d in deltas), len(deltas)), f"{statistics.median(deltas):.1f}" if deltas else "–"])
    out += ["**AUC por etapa (média sobre as consultas com chunks ouro e não ouro)**", ""] + tabela(["Grupo", "Consultas", "AUC fusão RRF", "AUC cross-encoder"], linhas_auc)
    out += ["**Chunks ouro que o cross-encoder deixou fora do top 15: distância ao score de corte** (em logits; quanto menor, mais perto de entrar)", ""] + \
        tabela(["Grupo", "Chunks ouro cortados", "Mediana da distância"], linhas_cut)
    out += ["**Efeito do cross-encoder nos chunks ouro (posição RRF − posição após o reranking)**", ""] + \
        tabela(["Grupo", "Chunks ouro no pool", "Sobem", "Descem", "Iguais", "Mediana"], linhas_shift)
    return out


def contribuicao_retrievers(recs, golds_por_idx, por_chave, modo: str) -> list[str]:
    linhas = []
    for g in GRUPOS:
        so_bm25 = so_vet = ambos = 0
        for i, r in recs.items():
            ents = [por_chave[(x["tipo"], x["nome"])] for x in golds_por_idx[i]]
            if r["grupo"] != g or not ents:
                continue
            vistos: dict[str, tuple[bool, bool]] = {}
            for c in r["diagnostico"]["consultas"]:
                for e in c["trace"]["rrf"]:
                    if any(chunk_ok(en, e, modo) for en in ents):
                        b, v = vistos.get(e["id"], (False, False))
                        vistos[e["id"]] = (b or e["rank_bm25"] is not None, v or e["rank_vetorial"] is not None)
            for b, v in vistos.values():
                so_bm25 += b and not v
                so_vet += v and not b
                ambos += b and v
        t = so_bm25 + so_vet + ambos
        linhas.append([g, t, pct(so_bm25, t), pct(so_vet, t), pct(ambos, t)])
    return ["**Quem encontrou os chunks ouro (únicos por pergunta)**", ""] + tabela(["Grupo", "Chunks ouro", "Só BM25", "Só vetorial", "Ambos"], linhas)


def seccao_keywords(recs, linhas_ent, modo: str) -> list[str]:
    linhas = []
    for g in GRUPOS:
        rs = [r for r in recs.values() if r["grupo"] == g]
        # only entities the QUESTION names: one named only in the reference answer cannot be extracted from it
        ls = [l for l in linhas_ent if l["grupo"] == g and l["modo"] == modo and l["onde"] == "pergunta"]
        linhas.append([g, len(rs), med([len(r["diagnostico"]["alvos"]) for r in rs]), len(ls), pct(sum(l["em_alvos"] for l in ls), len(ls)),
                       pct(sum("|" in r["diagnostico"]["saida_slm"] for r in rs), len(rs))])
    return ["## 5. Extração de keywords (SLM)", "",
            "A RULE 2 do prompt também separa conceitos com ' | ' (quando a pergunta não tem nome próprio), por isso a última coluna "
            "não conta entidades: só diz quantas saídas geraram mais do que uma consulta de palavras-chave.", ""] + \
        tabela(["Grupo", "Perguntas", "Alvos por pergunta", "Entidades nomeadas na pergunta", "...e nomeadas nos alvos", "Saídas com ' | '"], linhas)


def seccao_geracao(recs, golds_por_idx, por_chave) -> list[str]:
    linhas = []
    for g in GRUPOS:
        rs = [r for r in recs.values() if r["grupo"] == g]
        com_resposta = [r for r in rs if r["diagnostico"]["resposta"] is not None]
        recusas = sum(1 for r in com_resposta if r["diagnostico"]["recusa"])
        todas = [all(por_chave[(x["tipo"], x["nome"])].citada_em(r["diagnostico"]["resposta"]) for x in golds_por_idx[r["idx"]])
                 for r in com_resposta if golds_por_idx[r["idx"]]]
        t = [r["diagnostico"]["tempos_s"] for r in rs]
        linhas.append([g, len(com_resposta), pct(recusas, len(com_resposta)), pct(sum(todas), len(todas)),
                       med([x["extracao"] for x in t], 1), med([x["recuperacao"] for x in t], 1),
                       med([x["geracao"] for x in t if x["geracao"] is not None], 1)])
    return ["## 6. Geração", "", "Citar uma entidade na resposta é um proxy (o nome pode vir parafraseado).", ""] + \
        tabela(["Grupo", "Com resposta", "Recusas", "Resposta cita todas as entidades ouro", "SLM (s)", "Recuperação (s)", "Geração (s)"], linhas)


def seccao_tokens(recs) -> list[str]:
    """Tokens of the generator's prompt (diagnostics endpoint, uso_llm). A value that repeats at the top for many
    questions means the context window is full and the prompt is being cut (or, with truncate=False, rejected)."""
    linhas, avisos = [], []
    for g in GRUPOS:
        usos = [r["diagnostico"].get("uso_llm") for r in recs.values() if r["grupo"] == g]
        toks = sorted(u["prompt_tokens"] for u in usos if u and u.get("prompt_tokens") is not None)
        if not toks:
            continue
        topo = sum(1 for x in toks if x == toks[-1])
        cortadas = sum(1 for u in usos if u and u.get("motivo_fim") == "length")
        linhas.append([g, len(toks), toks[len(toks) // 2], toks[int(0.9 * (len(toks) - 1))], toks[-1], topo, cortadas])
        if topo >= max(3, 0.05 * len(toks)):
            avisos.append(f"> **Aviso ({g}):** {topo} perguntas têm exatamente {toks[-1]} tokens de prompt: provável janela de contexto cheia.")
    if not linhas:
        return []
    return ["## 6b. Tokens do prompt do gerador", "",
            "'Paradas por length' = respostas que pararam por tamanho, não por terminarem.", ""] + \
        tabela(["Grupo", "Perguntas", "Mediana", "p90", "Máximo", "Perguntas no máximo", "Paradas por 'length'"], linhas) + avisos + [""]


def seccao_ragas(recs, linhas_ent, ragas_csv: Path) -> list[str]:
    ragas: dict[str, dict[str, float]] = {}
    with ragas_csv.open(encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            vals = {}
            for m in METRICAS_RAGAS:
                try:
                    v = float(linha.get(m, ""))
                    if not math.isnan(v):
                        vals[m] = v
                except ValueError:
                    pass
            ragas[linha["user_input"]] = vals
    pior: dict[int, str] = {}
    for l in linhas_ent:
        if l["modo"] != "estrito":
            continue
        atual = pior.get(l["idx"], "ok")
        if l["perda"] != "ok" and (atual == "ok" or ETAPAS.index(l["perda"]) < ETAPAS.index(atual)):
            pior[l["idx"]] = l["perda"]
        else:
            pior[l["idx"]] = atual
    metricas = [m for m in METRICAS_RAGAS if any(m in v for v in ragas.values())]
    linhas = []
    for estado in PERDA:
        qs = [i for i, p in pior.items() if p == estado and recs[i]["question"] in ragas]
        if qs:
            linhas.append([PERDA[estado], len(qs)] + [med([ragas[recs[i]["question"]][m] for i in qs if m in ragas[recs[i]["question"]]], 3) for m in metricas])
    return ["## 7. Etapa onde se perde a primeira entidade x métricas Ragas (corrida anterior, sem juiz novo)", "",
            "Cada pergunta entra uma vez, na etapa mais cedo em que lhe falta alguma entidade ouro (modo estrito).", ""] + \
        tabela(["Primeira perda na pergunta", "Perguntas"] + metricas, linhas)


def seccao_exemplos(recs, por_chave, linhas_ent, modo: str, maximo: int = 20) -> list[str]:
    out = ["## 8. Exemplos (perguntas cruzadas com alguma entidade perdida)", ""]
    escolhidos: list[int] = []
    for g in ("pessoa_projeto", "grupo_projeto"):
        idxs = sorted({l["idx"] for l in linhas_ent if l["grupo"] == g and l["modo"] == modo and l["perda"] != "ok"})
        passo = max(1, len(idxs) // (maximo // 2)) if idxs else 1
        escolhidos += idxs[::passo][:maximo // 2]
    for i in escolhidos:
        r = recs[i]
        d = r["diagnostico"]
        out += [f"**[{i}] {r['grupo']}** — {r['question'][:240]}", "",
                f"- Saída do SLM: `{d['saida_slm']}`  |  consultas: {len(d['consultas'])}  |  recusa: {d['recusa']}"]
        for l in (x for x in linhas_ent if x["idx"] == i and x["modo"] == modo):
            ent = por_chave[(l["tipo"], l["entidade"])]
            melhor = None
            for c in d["consultas"]:
                rrf = {e["id"]: e for e in c["trace"]["rrf"]}
                ce = {e["id"]: e for e in c["trace"]["rerank"]}
                for pid in c["trace"]["pool"]:
                    if chunk_ok(ent, rrf[pid], modo) and (melhor is None or ce[pid]["rank_ce"] < melhor[1]):
                        melhor = (rrf[pid]["rank"], ce[pid]["rank_ce"], ce[pid]["score_ce"], c["indice"])
            detalhe = (f"melhor chunk no pool: consulta {melhor[3]}, posição RRF {melhor[0]} -> cross-encoder {melhor[1]} (score {melhor[2]:.2f})"
                       if melhor else "nenhum chunk seu no pool")
            out.append(f"- {l['tipo']} **{l['entidade']}** ({l['onde']}): {PERDA[l['perda']]}; nos alvos: {'sim' if l['em_alvos'] else 'não'}; {detalhe}")
        out.append("")
    return out


def alinhamento_rotulos(recs, entidades) -> tuple[list[str], float]:
    """Do the Entity_Name values the RAG returns look like the corpus names? (the main assumption of the gold)"""
    rotulos = set().union(*[e.rotulos for e in entidades])
    grupos = set().union(*[e.ficheiros for e in entidades])  # group chunks are identified by their file, not by Entity_Name
    vistos: Counter[str] = Counter()
    for r in recs.values():
        for ref in refs_da_pergunta(r["diagnostico"]).values():
            n = gold.norm(ref.get("entidade", ""))
            if n and gold.id_ficheiro(ref.get("source_file", "")) not in grupos:
                vistos[n] += 1
    casam = sum(1 for n in vistos if n in rotulos)
    frac = casam / len(vistos) if vistos else 0.0
    linhas = [f"Entity_Name distintos nos traços (sem os chunks de grupos, que se identificam pelo ficheiro): {len(vistos)}; "
              f"casam com um nome do corpus: {casam} ({100 * frac:.0f}%)."]
    nao = [n for n, _ in vistos.most_common() if n not in rotulos][:8]
    if nao:
        linhas.append("Exemplos que não casam (confirma o formato antes de confiar no ouro): " + "; ".join(f"`{n}`" for n in nao))
    return linhas, frac


def escrever_csv(caminho: Path, linhas: list[dict]) -> None:
    if not linhas:
        return
    with caminho.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def main() -> int:
    out_dir = Path(os.environ["DIAG_OUT_DIR"])
    recs = carregar(out_dir / "traces.jsonl")
    if not recs:
        print("[ERRO] traces.jsonl não tem nenhum diagnóstico.")
        return 1
    entidades = gold.carregar_entidades(os.environ["DIAG_CORPUS_FILE"])
    por_chave = {(e.tipo, e.nome): e for e in entidades}
    golds_por_idx = {i: gold.ouro({"question": r["question"], "ground_truth": r["ground_truth"]}, entidades) for i, r in recs.items()}

    linhas_ent: list[dict] = []
    todas_linhas: list[dict] = []
    for i, r in recs.items():
        ents = [por_chave[(x["tipo"], x["nome"])] for x in golds_por_idx[i]]
        for modo in ("estrito", "lenient"):
            linhas_ent += analisar_entidades(r, golds_por_idx[i], por_chave, modo)
        if ents:
            todas_linhas += linhas_scores(r, ents, "estrito")

    texto_alinhamento, frac = alinhamento_rotulos(recs, entidades)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    commit = (meta.get("arranques") or [{}])[-1].get("git", "?")
    L = ["# Diagnóstico por etapas: onde falham as perguntas cruzadas", "",
         f"Perguntas analisadas: {len(recs)} {dict(Counter(r['grupo'] for r in recs.values()))}. "
         f"Geração de respostas: {'sim' if meta.get('gerar') else 'não'}. Commit do recolhedor: {commit}.", "",
         "## 0. Pressupostos a verificar", "", *texto_alinhamento, ""]
    if frac < 0.5:
        L += ["> **Aviso:** menos de metade dos `Entity_Name` observados casa com o corpus. As métricas por entidade (secções 2 em diante) "
              "ficam subestimadas até se corrigir o casamento de nomes em `gold.py`.", ""]
    L += seccao_ouro(recs, golds_por_idx)
    L += ["## 2. Funil: onde se perdem as entidades", ""]
    L += seccao_funil(linhas_ent, "estrito", "Leitura estrita (um chunk SOBRE a entidade)")
    L += seccao_perdas(linhas_ent, "estrito")
    L += seccao_origem(linhas_ent, "estrito")
    L += seccao_funil(linhas_ent, "lenient", "Leitura branda (ou um chunk que a cita)")
    L += seccao_perdas(linhas_ent, "lenient")
    L += seccao_ordem(recs, golds_por_idx, por_chave, "estrito")
    L += seccao_scores(todas_linhas)
    L += contribuicao_retrievers(recs, golds_por_idx, por_chave, "estrito")
    L += seccao_keywords(recs, linhas_ent, "estrito")
    L += seccao_geracao(recs, golds_por_idx, por_chave)
    L += seccao_tokens(recs)
    ragas_csv = os.environ.get("DIAG_RAGAS_CSV", "")
    if ragas_csv and Path(ragas_csv).exists():
        L += seccao_ragas(recs, linhas_ent, Path(ragas_csv))
    L += seccao_exemplos(recs, por_chave, linhas_ent, "estrito")

    (out_dir / "report.md").write_text("\n".join(L), encoding="utf-8")
    escrever_csv(out_dir / "stage_metrics.csv", linhas_ent)
    escrever_csv(out_dir / "scores.csv", todas_linhas)
    escrever_csv(out_dir / "failures.csv", [l for l in linhas_ent if l["perda"] != "ok"])
    print(f"[DIAG] relatório em {out_dir / 'report.md'}  ({len(recs)} perguntas; alinhamento Entity_Name↔corpus {100 * frac:.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
