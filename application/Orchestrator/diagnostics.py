"""
Per-stage diagnostics of one question, assembled from what the pipeline already computes.

Pure functions, free of import-time side effects (like rag_client.py): orchestrator.py builds
the LLM clients at import, so this logic lives here to be unit-tested on its own. Nothing in
this module changes how a question is answered; it only describes what happened.
"""

from __future__ import annotations

import hashlib
from typing import Any

# What the generation prompt (orchestrator.system_prompt) tells the model to say when the
# context lacks the answer. Lower-cased and without the apostrophes, which models render in
# different ways.
FRASE_RECUSA = "have that information in my current database"


def id_chunk(source_file: str, texto: str) -> str:
    """Id the RAG trace gives a chunk (retrieval._ref): sha1 of "<source_file>::<text>", the
    same key the fusion dedups on, cut to 12 hex chars. Equal ids mean the same chunk."""
    return hashlib.sha1(f"{source_file}::{texto}".encode("utf-8")).hexdigest()[:12]


def e_recusa(resposta: str | None) -> bool | None:
    """True when the answer is the "I don't have that information" refusal; None without an answer."""
    if resposta is None:
        return None
    return FRASE_RECUSA in resposta.lower()


def uso_do_llm(mensagem: Any) -> dict[str, Any]:
    """Tokens the generator really processed and why it stopped. `prompt_tokens` is the context window actually used:
    if it sits at the model's num_ctx for many questions, the prompt is being cut."""
    uso = getattr(mensagem, "usage_metadata", None) or {}
    meta = getattr(mensagem, "response_metadata", None) or {}
    return {"prompt_tokens": uso.get("input_tokens"), "resposta_tokens": uso.get("output_tokens"),
            "motivo_fim": meta.get("done_reason") or meta.get("finish_reason")}


def referencia(doc: dict[str, Any]) -> dict[str, Any]:
    """Short identity of a RAG result chunk ({"text", "metadata"}), same fields as the RAG trace."""
    md = doc.get("metadata", {}) or {}
    source_file = md.get("source_file", "")
    return {
        "id": id_chunk(source_file, doc.get("text", "")),
        "source_file": source_file,
        "entidade": md.get("Entity_Name", ""),
        "tipo": md.get("type", ""),
        "secao": md.get("Section", ""),
        "item": md.get("Item_Name", ""),
    }


def montar_intercalacao(listas: list[list[dict[str, Any]]], finais: list[dict[str, Any]]) -> dict[str, Any]:
    """Where every final chunk came from, and what the merge left out.

    `listas` is the result list of each query, in query order (0 = the full question, then one
    per keyword). `finais` is what the orchestrator kept (round-robin merge, deduplicated, cut
    to TOP_K). `ordem` is the final order, each chunk with every (query, rank) that returned it;
    `perdidos` are chunks some query returned that did not make the final list.
    """
    origens: dict[str, list[dict[str, int]]] = {}
    refs: dict[str, dict[str, Any]] = {}
    for consulta, lista in enumerate(listas):
        for rank, doc in enumerate(lista, 1):
            ref = referencia(doc)
            refs[ref["id"]] = ref
            origens.setdefault(ref["id"], []).append({"consulta": consulta, "rank": rank})

    ordem = []
    for pos, doc in enumerate(finais, 1):
        ref = referencia(doc)
        ordem.append({**ref, "pos": pos, "origem": origens.get(ref["id"], []), "texto": doc.get("text", "")[:240]})

    ids_finais = {item["id"] for item in ordem}
    perdidos = [{**refs[id_], "origem": origem} for id_, origem in origens.items() if id_ not in ids_finais]
    return {"ordem": ordem, "perdidos": perdidos}


def montar_diagnostico(
    pergunta: str,
    coleta: dict[str, Any],
    finais: list[dict[str, Any]],
    resposta: str | None,
    geracao_s: float | None,
    total_s: float,
    config: dict[str, Any],
    uso: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The full per-stage record of one question.

    `coleta` is what recuperar_contexto filled in: the raw SLM output, the keywords, the queries
    sent to the RAG, each query's RAG trace and result list, and the extraction/retrieval times.
    """
    consultas = [
        {"indice": i, "query": query, "origem": "pergunta" if i == 0 else "alvo", "trace": traco}
        for i, (query, traco) in enumerate(zip(coleta["consultas"], coleta["tracos"]))
    ]
    return {
        "pergunta": pergunta,
        "config": config,
        "qu": coleta.get("qu"),
        "saida_slm": coleta["saida_slm"],
        "alvos": coleta["alvos"],
        "consultas": consultas,
        "intercalacao": montar_intercalacao(coleta["resultados"], finais),
        "resposta": resposta,
        "uso_llm": uso,
        "recusa": e_recusa(resposta),
        "tempos_s": {
            "extracao": round(coleta["extracao_s"], 3),
            "recuperacao": round(coleta["recuperacao_s"], 3),
            "geracao": None if geracao_s is None else round(geracao_s, 3),
            "total": round(total_s, 3),
        },
    }
