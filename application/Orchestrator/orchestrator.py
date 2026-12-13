"""
CISUC Chatbot Orchestrator API

This module implements the primary coordination layer for the RAG system.
It handles:
- Model pre-warming during startup (lifespan management).
- Natural language query normalization and keyword extraction (via Fast SLM).
- Source routing (CISUC knowledge base and/or EU funding calls) from the same SLM call.
- Coordination with the RAG APIs (RAG_CISUC, RAG_CALLS) for document retrieval.
- Streaming response generation using Heavy LLM and LangChain.
"""
from __future__ import annotations
import json
import os
import requests
import time
from dataclasses import dataclass, field
from datetime import date
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import uvicorn
from typing import Generator, Any, AsyncGenerator, Literal
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import ChatOpenAI
import diagnostics
from qu_integration import QUSettings, QueryUnderstanding
from query_understanding.contract import _norm_words, keywords_in
from query_understanding.config import load_config
from query_understanding.planner import plan_failure
from query_understanding.structured import SubQuery
from query_understanding.switches import enabled
from rag_client import REQUEST_TIMEOUT, pesquisar, pesquisar_com_traco, pesquisar_varias, pesquisar_varias_com_traco
from routing import (CALLS, CISUC, ROUTING_RULE, build_context, calls_key, cisuc_key, combinar, intercalar_resultados,
                     parse_targets)

# ===== Environment Configuration =====
# RAG Configuration
RAG_API_URL: str = os.environ["RAG_API_URL"]
TOP_K: int = int(os.environ["RAG_TOP_K"])

# Funding calls (RAG_CALLS). CALLS_SOURCE=off keeps the CISUC-only behaviour.
CALLS_ENABLED: bool = os.environ["CALLS_SOURCE"].lower() == "on"
CALLS_API_URL: str = os.environ["CALLS_API_URL"]
CALLS_TOP_K: int = int(os.environ["CALLS_TOP_K"])

# Enables POST /chat/diagnostico (per-stage record of one question). Off: the endpoint answers 404.
DIAGNOSTICS: bool = os.environ["ORCH_DIAGNOSTICS"].strip().lower() == "true"

# Models Configuration
LLM_PROVIDER: str = os.environ["LLM_PROVIDER"].lower()
LLM_TEMPERATURE: float = float(os.environ["LLM_TEMPERATURE"])
print(f"[INFO] A configurar Modelos no Orchestrator (Provider: {LLM_PROVIDER.upper()})...")

SLM_MODEL: str = os.environ["MODEL_SLM"]
LLM_MODEL: str = os.environ["MODEL_CHAT"]

if LLM_PROVIDER == "openai":
    # --- OPENAI ---
    slm_extrator: ChatOpenAI = ChatOpenAI(model=SLM_MODEL, temperature=0.0)
    llm_principal: ChatOpenAI = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

else:
    # --- OLLAMA ---
    OLLAMA_URL: str = os.environ["OLLAMA_URL"]
    
    slm_extrator: ChatOllama = ChatOllama(base_url=OLLAMA_URL, model=SLM_MODEL, temperature=0.0, truncate=False)
    llm_principal: ChatOllama = ChatOllama(base_url=OLLAMA_URL, model=LLM_MODEL, temperature=LLM_TEMPERATURE, truncate=False)

print(f"       -> Extrator (Rápido): {SLM_MODEL}")
print(f"       -> Gerador (Pesado): {LLM_MODEL}")

# Query understanding (QU_MODE=off|on; see qu_integration.py)
QU_SETTINGS: QUSettings = QUSettings.from_env()
# Context size of the query-understanding call, reused by the keyword extraction of that path.
QU_PLANNER_NUM_CTX: int = int(load_config()["extraction"]["llm"]["num_ctx"])
qu: QueryUnderstanding | None = (
    QueryUnderstanding(QU_SETTINGS, ollama_url=os.environ.get("OLLAMA_URL")) if QU_SETTINGS.mode != "off" else None
)
print(f"       -> Query understanding: {QU_SETTINGS.mode} (modelo: {QU_SETTINGS.model})")
# With the planner on, EVERY call to the small model uses the planner's context size: Ollama reloads a model when
# num_ctx changes (~4 s measured), over the planner's time limit, so after one fallback (Base path, default size)
# every later plan timed out.
if qu is not None and LLM_PROVIDER != "openai":
    slm_extrator = ChatOllama(base_url=OLLAMA_URL, model=SLM_MODEL, temperature=0.0, truncate=False,
                              num_ctx=QU_PLANNER_NUM_CTX)

_llm_por_temperatura: dict[float, Any] = {}


def llm_com_temperatura(temperatura: float) -> Any:
    """The answer model with the generation temperature of the plan's intent."""
    if temperatura not in _llm_por_temperatura:
        if LLM_PROVIDER == "openai":
            _llm_por_temperatura[temperatura] = ChatOpenAI(model=LLM_MODEL, temperature=temperatura)
        else:
            _llm_por_temperatura[temperatura] = ChatOllama(base_url=OLLAMA_URL, model=LLM_MODEL,
                                                           temperature=temperatura, truncate=False)
    return _llm_por_temperatura[temperatura]

# ---------------------------------------------------------
# API Lifecycle (Model Warm-up)
# ---------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Manages the FastAPI application lifecycle, including critical model warm-up.
    Ensures both models are loaded into GPU memory.
    """
    if qu is not None:
        # entity linker and entity index from the RAG service, in the background
        qu.start()
    print("[INFO] A iniciar a rotina de pré-aquecimento (Warm-up)...")
    try:
        print(f"[INFO] A carregar o SLM ({SLM_MODEL}) para extração...")
        slm_extrator.invoke("Warmup")
        
        print(f"[INFO] A carregar o LLM Massivo ({LLM_MODEL}) para geração...")
        llm_principal.invoke("Warmup")
        
        print("[INFO] Ambos os modelos carregados na VRAM com sucesso!")
    except Exception as e:
        print(f"[AVISO] Aviso no warm-up: {e}")

    yield # API is ready and running

    print("[INFO] A desligar o Orquestrador...")

# Initialize FastAPI App
app = FastAPI(
    title="CISUC Orchestrator API",
    description="Central brain for query processing and RAG coordination.",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# LangChain Prompts and Chains
# ---------------------------------------------------------

# 1. Target Extractor: Usamos o SLM Rápido aqui!
prompt_extracao = ChatPromptTemplate.from_messages([
    ("system", "Your task is to extract the main keywords from this user question to use in a search engine.\n"
                + (ROUTING_RULE if CALLS_ENABLED else "") +
                "RULE 1: If the question contains a PROPER NAME (e.g. a person or a project), return ONLY that name.\n"
                "RULE 2: If there is no proper name, return the 3 most important concepts, preferably translated into ENGLISH.\n"
                "RULE 3: If the question refers to MORE THAN ONE named entity (e.g. a person AND a project, or a group AND a project), "
                "return each entity separately, separated by ' | ' (e.g. 'João Silva | Projeto XPTO').\n"
                "RULE 4: If the question itself cites the IDENTIFIER of a funding call (a code of capital letters, digits and dashes), "
                "return it exactly as written. Never return an identifier or a name that is not in the question.\n"
                "Return ONLY the search text, without quotes, without extra punctuation and without explanations."),
    ("human", "{pergunta}")
])
extrator_alvos = prompt_extracao | slm_extrator | StrOutputParser()
_PALAVRAS_PROMPT = set(_norm_words(" ".join(str(m.prompt.template) for m in prompt_extracao.messages)))


def _copiada_do_prompt(palavra_chave: str) -> bool:
    """Every word of the keyword is in the extraction prompt (an example copied, not taken from the question)."""
    palavras = set(_norm_words(palavra_chave))
    return bool(palavras) and palavras <= _PALAVRAS_PROMPT


# The same keyword extraction for the query-understanding path (slm_extrator already has the planner's size).
extrator_alvos_qu = extrator_alvos

# 2. Final Answer Generator: Usamos o LLM Pesado aqui!
system_prompt = (
    "You are the official AI Assistant for CISUC (Centre for Informatics and Systems of the University of Coimbra).\n"
    "Your job is to answer questions using ONLY the provided context below.\n"
    "The answer may need facts from several passages (for example a research group, a researcher and a project): combine them.\n"
    "Questions may describe an entity indirectly (e.g. 'the researcher who works on X'): match the description against the context.\n"
    "If the context fully answers the question, answer it directly. Do NOT apologize or say you lack information when the context has it.\n"
    "If the context answers only part of the question, or only in general terms, say what the context does state and say clearly "
    "what it does not specify. Do NOT invent the missing part.\n"
    "Only if the context has nothing relevant to the question, say 'I'm sorry, but I don't have that information in my current database.' "
    "Do NOT hallucinate or invent answers.\n"
    "Be professional, clear, and helpful. You can answer in Portuguese or English, depending on the language of the prompt.\n"
    "Today's date is {today}.\n"
    "When you mention an EU funding call, give its identifier, status and deadline, and cite the URL from its Sources. "
    "Only present calls that appear in the context; never invent identifiers, budgets or dates. If sources disagree "
    "on a value, say so and give the range.\n\n"
    "Context:\n{context}"
)

prompt_resposta = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

gerador_resposta = prompt_resposta | llm_principal | StrOutputParser()
# Same chain without the parser: the message keeps the token counts (used by /chat/diagnostico).
gerador_com_uso = prompt_resposta | llm_principal


class ChatRequest(BaseModel):
    pergunta: str = Field(..., description="The user's question to be processed.")
    qu: Literal["on", "off"] | None = Field(
        default=None, description='"off" answers this request with the Base path (keyword extraction + hybrid '
                                  'retrieval) even when QU_MODE=on, so both paths can be compared on one server.')

class DiagnosticoRequest(ChatRequest):
    gerar: bool = Field(default=True, description="False stops after retrieval (no answer is generated).")

class QueryRequest(BaseModel):
    query: str = Field(..., description="The search string to find relevant chunks for.")
    top_k: int = Field(default=15, description="Number of relevant documents to return.")

# ---------------------------------------------------------
# Main Logic (Streaming)
# ---------------------------------------------------------

def recuperar_contexto(pergunta: str, diagnostico: dict[str, Any] | None = None
                       ) -> tuple[tuple[str, ...], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Shared retrieval path for /chat and /chat/avaliacao. Routes with the SLM source tag, then queries
    each selected RAG with the full question AND the SLM keywords (one per entity, RULE 3): keywords
    alone lose the descriptive part of the question. A failing RAG call raises HTTP 502.

    `diagnostico`, only passed by /chat/diagnostico, is filled with what each stage saw (raw SLM
    output, queries, each query's RAG trace and results, times). The retrieval itself is the same."""
    tempo_extracao_start = time.time()
    alvo_limpo = extrator_alvos.invoke({"pergunta": pergunta}).strip()
    extracao_s = time.time() - tempo_extracao_start
    print(f"\n[DEBUG] Alvo fixado pelo SLM: '{alvo_limpo}' (Demorou: {extracao_s:.2f}s)")

    fontes, alvos = parse_targets(alvo_limpo, CALLS_ENABLED)
    print(f"[DEBUG] Fontes: {fontes} | pergunta completa + {len(alvos)} alvo(s): {alvos}")

    documentos: list[dict[str, Any]] = []
    concursos: list[dict[str, Any]] = []
    if CISUC in fontes:
        consultas = [pergunta, *alvos]
        if diagnostico is None:
            resultados_pergunta, *por_alvo = pesquisar_varias(consultas)
        else:
            recuperacao_start = time.time()
            pares = pesquisar_varias_com_traco(consultas)
            resultados_pergunta, *por_alvo = [resultados for resultados, _ in pares]
            diagnostico.update({
                "saida_slm": alvo_limpo,
                "alvos": alvos,
                "consultas": consultas,
                "tracos": [traco for _, traco in pares],
                "resultados": [resultados for resultados, _ in pares],
                "extracao_s": extracao_s,
                "recuperacao_s": time.time() - recuperacao_start,
            })
        documentos = combinar(resultados_pergunta, por_alvo, TOP_K, cisuc_key)
    if CALLS in fontes:
        resultados_pergunta, *por_alvo = pesquisar_varias([pergunta, *alvos], url=CALLS_API_URL, top_k=CALLS_TOP_K)
        concursos = combinar(resultados_pergunta, por_alvo, CALLS_TOP_K, calls_key)

    for i, doc in enumerate(documentos, 1):
        print(f"   [DOC {i}] Ficheiro: {doc['metadata'].get('source_file', 'N/A')[:50]}...")
    for i, doc in enumerate(concursos, 1):
        print(f"   [CALL {i}] {doc['metadata'].get('natural_key', 'N/A')}")
    return fontes, alvos, documentos, concursos


@dataclass
class Preparacao:
    """Everything the answer step needs: a fixed reply, or a context and a temperature."""
    direta: str | None = None
    contexto: str = ""
    temperatura: float | None = None
    alvos: list[str] = field(default_factory=list)
    documentos: list[dict[str, Any]] = field(default_factory=list)
    concursos: list[dict[str, Any]] = field(default_factory=list)
    factos: str = ""
    conjunto: list[str] = field(default_factory=list)
    # Which path answered and why the Base path did (timeout, breaker_open, schema, not_ready, forced_off...)
    caminho: str = "base"          # "qu" | "direta" | "base"
    motivo: str = ""


def _por_entidade(resultados: list[dict[str, Any]], limite: int) -> list[dict[str, Any]]:
    """Keep the best chunk of each entity, in rank order, up to `limite` entities."""
    vistos: set[str] = set()
    saida = []
    for doc in resultados:
        chave = str(doc.get("metadata", {}).get("entity_id", ""))
        if chave not in vistos:
            vistos.add(chave)
            saida.append(doc)
        if len(saida) == limite:
            break
    return saida


def _alternar(*grupos: list[Any]) -> list[Any]:
    """Items of several lists taken in turn: a1, b1, a2, b2, ..."""
    return [g[i] for i in range(max((len(g) for g in grupos), default=0)) for g in grupos if i < len(g)]


def _consultas_qu(pergunta: str, planeadas: list[Any], palavras_chave: list[str]) -> list[tuple[str, Any]]:
    """The searches of the query-understanding path, as (kind, sub-query): first the unfiltered full
    question, then the off path's keyword searches alternating with the plan's searches, so neither kind
    crowds the other out of the merge. A plan search identical to one already listed is dropped."""
    pergunta_sq = SubQuery(pergunta, None, TOP_K)
    vistos = {(pergunta, None)}
    plano = []
    for sq in planeadas:
        chave = (sq.text, json.dumps(sq.where, sort_keys=True) if sq.where else None)
        if chave not in vistos:
            vistos.add(chave)
            plano.append(("filtered" if sq.where else "plan", sq))
    chave_palavras = [("keyword", SubQuery(p, None, TOP_K)) for p in dict.fromkeys(palavras_chave)
                      if (p, None) not in vistos]
    return [("pergunta", pergunta_sq), *_alternar(chave_palavras, plano)]


def _melhor_por_entidade(resultados: list[dict[str, Any]]) -> dict[str, float]:
    """The best reranker score of each entity among the results (a result without a score is skipped)."""
    melhor: dict[str, float] = {}
    for d in resultados:
        entidade = str((d.get("metadata") or {}).get("entity_id") or "")
        pontuacao = d.get("score")
        if entidade and isinstance(pontuacao, (int, float)):
            melhor[entidade] = max(melhor.get(entidade, float("-inf")), float(pontuacao))
    return melhor


def _procurar_em_vez_de_direta(plano: dict[str, Any]) -> bool:
    """QU_RETRIEVE_ON_DIRECT: a clarification or off-topic plan the MODEL decided is searched like any
    question. Never the rule gate's decisions (forbidden, injection, obvious off-topic), never `forbidden`,
    and a clarification that needs context the user did not give (a pronoun, an ambiguous name) is asked."""
    if not enabled("QU_RETRIEVE_ON_DIRECT"):
        return False
    if (plano.get("extractor") or {}).get("mode") == "gate":
        return False
    if plano["intent"] == "off_topic":
        return True
    if plano["intent"] == "clarification":
        return (plano.get("clarify") or {}).get("kind") not in ("referent", "entity")
    return False


def preparar_qu(pergunta: str, diagnostico: dict[str, Any] | None = None) -> Preparacao | None:
    """QU_MODE=on: the plan drives retrieval and the answer. None = use the off path.

    `diagnostico`, only passed by /chat/diagnostico, is filled in the same shape as the off path's
    record (one traced RAG call per sub-query), plus a `qu` entry with the plan, the filters and
    the structured facts."""
    if qu is None:
        return None
    inicio = time.perf_counter()
    plano = qu.plan(pergunta)
    plano_s = time.perf_counter() - inicio
    if plano is None:
        return None
    direta = qu.direct_answer(plano)
    if direta is not None and _procurar_em_vez_de_direta(plano):
        # searched like any question: the plan keeps its entities, but is answered as a lookup
        plano = {**plano, "intent": "fact_lookup", "operation": plano.get("operation") or "lookup",
                 "notes": [*plano.get("notes", []), "retrieved_instead_of_direct"]}
        direta = None
    if direta is not None:
        qu.log(plano, pergunta, "on", (time.perf_counter() - inicio) * 1000)
        return Preparacao(direta=direta, caminho="direta", motivo=plano["intent"])
    # The off path's keyword extraction, after the plan (both use the same small model: run together, one
    # of them waits and the planner's time limit is hit). Its short per-keyword searches find chunks that
    # mention an entity without being about it (a project naming a researcher).
    try:
        saida_slm = extrator_alvos_qu.invoke({"pergunta": pergunta}).strip()
    except Exception as erro:  # noqa: BLE001 - the keywords are an addition: without them the plan's searches still run
        print(f"[QU] keyword extraction failed: {erro}")
        saida_slm = ""
    _, palavras_chave = parse_targets(saida_slm, CALLS_ENABLED)
    # The small model sometimes returns the prompt's own examples as keywords: one made only of words of
    # the extraction prompt and sharing none with the question is dropped (a translated concept is kept).
    palavras_chave = [k for k in palavras_chave if keywords_in([k], pergunta) or not _copiada_do_prompt(k)]
    extracao_s = time.perf_counter() - inicio

    topicos = set(plano.get("topics") or [])
    usa_calls = CALLS_ENABLED and ("calls" in topicos or plano["intent"] == "web_fetch")
    usa_cisuc = not usa_calls or bool(topicos - {"calls"}) or bool(plano.get("entities"))
    fontes = tuple(f for f, ativo in ((CISUC, usa_cisuc), (CALLS, usa_calls)) if ativo)

    estruturado = qu.compile(plano, CALLS_ENABLED)
    facto = estruturado.facts
    if (enabled("QU_FACTS_ENTITY_MODE") and not usa_calls and estruturado.clauses
            and all(c.mode in ("entity", "open") for c in estruturado.clauses)):
        # QU_FACTS_ENTITY_MODE: a lookup of named entities is answered from their own chunks; the profile block
        # in front of them only cost context precision (set answers keep their block: it IS the answer)
        facto = ""
    documentos: list[dict[str, Any]] = []
    concursos: list[dict[str, Any]] = []
    if CISUC in fontes:
        consultas = _consultas_qu(pergunta, estruturado.queries, palavras_chave)
        listas = []
        tracos: list[dict[str, Any]] = []
        recuperacao_start = time.perf_counter()
        brutos = []
        for _, sq in consultas:
            k = sq.pool or (sq.top_k * 3 if sq.diversify else sq.top_k)
            if diagnostico is None:
                resultados = pesquisar(sq.text, REQUEST_TIMEOUT, top_k=k, where=sq.where)
            else:
                resultados, traco = pesquisar_com_traco(sq.text, REQUEST_TIMEOUT, top_k=k, where=sq.where)
                tracos.append(traco)
            brutos.append(resultados)
            listas.append(_por_entidade(resultados, sq.top_k) if sq.diversify else resultados)
        for (_, sq), lista, resultados in zip(consultas, listas, brutos):
            if sq.clause is None:
                continue
            clausula = estruturado.clauses[sq.clause]
            if sq.match:  # each member's best reranker score bands the set: match / possible / no match
                clausula.match(_melhor_por_entidade(resultados))
            else:  # a search over a set's members re-orders that set's rows
                clausula.prefer([str(d.get("metadata", {}).get("entity_id", "")) for d in lista])
        # As in the off path: the full question gets half of the slots, the other searches share the rest.
        documentos = combinar(listas[0], listas[1:], TOP_K, cisuc_key)
        if diagnostico is not None:
            diagnostico.update({
                "saida_slm": saida_slm,
                "alvos": palavras_chave + [e.get("name") or e["id"] for e in plano.get("entities", [])],
                "consultas": [sq.text for _, sq in consultas],
                "tracos": tracos,
                "resultados": listas,
                "extracao_s": extracao_s,
                "recuperacao_s": time.perf_counter() - recuperacao_start,
                "qu": {
                    "intent": plano["intent"], "operation": plano.get("operation"), "topics": plano.get("topics", []),
                    "entities": [{"id": e["id"], "type": e["type"], "name": e.get("name")} for e in plano.get("entities", [])],
                    "clauses": [{"mode": c.mode, "target": c.target, "n": len(c.ids), "exact": c.exact,
                                 "ids": c.ids[:200], "notes": c.notes} for c in estruturado.clauses],
                    "plan_s": plano_s,
                    "keywords": palavras_chave,
                    "query_kinds": [tipo for tipo, _ in consultas],
                    "filters": [sq.where for _, sq in consultas],
                    "facts": estruturado.facts,
                    "temperature": qu.temperature(plano),
                },
            })
    if CALLS in fontes:
        consultas = [pergunta]
        if estruturado.calls_query and estruturado.calls_query != pergunta:
            consultas.append(estruturado.calls_query)
        resultados_calls = pesquisar_varias(consultas, url=CALLS_API_URL, top_k=CALLS_TOP_K)
        concursos = intercalar_resultados(resultados_calls, CALLS_TOP_K, calls_key)

    blocos = [facto, qu.notes(plano), build_context(documentos, concursos, fontes)]
    qu.log(plano, pergunta, "on", (time.perf_counter() - inicio) * 1000, estruturado)
    return Preparacao(
        contexto="\n\n".join(b for b in blocos if b),
        temperatura=qu.temperature(plano),
        alvos=[e["id"] for e in plano.get("entities", [])],
        documentos=documentos,
        concursos=concursos,
        factos=facto,
        conjunto=[i for c in estruturado.clauses if c.mode == "set" for i in c.ids],
        caminho="qu",
    )


def _registar_caminho(preparacao: Preparacao) -> Preparacao:
    """One line per request: which path answered and, for the Base path, why (the fallbacks are otherwise silent)."""
    print("[QU_PATH] " + json.dumps({"caminho": preparacao.caminho, "motivo": preparacao.motivo}), flush=True)
    return preparacao


def preparar(pergunta: str, forcar_base: bool = False) -> Preparacao:
    """Shared by /chat and /chat/avaliacao. Retrieval happens here, before any stream opens.
    `forcar_base` (request field qu="off") skips the query-understanding path for this request."""
    motivo = "qu_off"
    if forcar_base:
        motivo = "forced_off"
    elif qu is not None and QU_SETTINGS.mode == "on":
        if qu.ready:
            preparacao = preparar_qu(pergunta)
            if preparacao is not None:
                return _registar_caminho(preparacao)
            motivo = plan_failure.get() or "plan_none"
        else:
            motivo = "not_ready"
    fontes, alvos, documentos, concursos = recuperar_contexto(pergunta)
    return _registar_caminho(Preparacao(contexto=build_context(documentos, concursos, fontes), alvos=alvos,
                                        documentos=documentos, concursos=concursos, caminho="base", motivo=motivo))


def _gerador(temperatura: float | None) -> Any:
    if temperatura is None:
        return gerador_resposta
    return prompt_resposta | llm_com_temperatura(temperatura) | StrOutputParser()


def _gerador_mensagem(temperatura: float | None) -> Any:
    """The answer chain without the parser: the message keeps the token counts (used by /chat/diagnostico)."""
    return gerador_com_uso if temperatura is None else prompt_resposta | llm_com_temperatura(temperatura)


def gerador_streaming(pergunta_utilizador: str, preparacao: Preparacao, start_time: float) -> Generator[str, Any, None]:
    if preparacao.direta is not None:
        yield preparacao.direta
        return
    print("[DEBUG] A gerar resposta final (Stream iniciado)...")
    resposta = {"context": preparacao.contexto, "input": pergunta_utilizador, "today": date.today().isoformat()}
    for chunk in _gerador(preparacao.temperatura).stream(resposta):
        yield str(chunk)
    print(f"\n[DEBUG] Tempo total de orquestração: {time.time() - start_time:.2f} segundos")


@app.post("/chat", summary="Process a user question and stream the response.")
def chat_endpoint(request: ChatRequest) -> StreamingResponse:
    start_time = time.time()
    # Retrieve BEFORE opening the stream: a RAG failure then becomes a proper HTTP 502
    # instead of a 200 whose body is cut off mid-stream.
    preparacao = preparar(request.pergunta, request.qu == "off")
    return StreamingResponse(
        gerador_streaming(request.pergunta, preparacao, start_time),
        media_type="text/plain",
    )

# Same pipeline as /chat, non-streamed, and it also returns the chunks the LLM saw.
# Used by the RAGAS evaluation so contexts and answer come from one production run.
@app.post("/chat/avaliacao", summary="Answer plus the exact contexts used (for evaluation).")
def chat_avaliacao_endpoint(request: ChatRequest) -> dict[str, Any]:
    preparacao = preparar(request.pergunta, request.qu == "off")
    if preparacao.direta is not None:
        resposta = preparacao.direta
    else:
        resposta = _gerador(preparacao.temperatura).invoke(
            {"context": preparacao.contexto, "input": request.pergunta, "today": date.today().isoformat()})
    contexts = ([preparacao.factos] if preparacao.factos else []) + [
        doc["text"] for doc in preparacao.documentos + preparacao.concursos]
    return {
        "alvos": preparacao.alvos,
        "contexts": contexts,
        "response": resposta,
        # which path answered and why the Base path did; whether the structured block is contexts[0]
        "caminho": preparacao.caminho,
        "motivo": preparacao.motivo,
        "bloco_primeiro": bool(preparacao.factos),
    }

# Same pipeline as /chat/avaliacao, plus a record of what every stage saw (raw SLM output, each
# query's BM25 / vector / fusion / cross-encoder trace, the merge, the answer). For finding where
# a question goes wrong; off unless ORCH_DIAGNOSTICS=true.
@app.post("/chat/diagnostico", summary="Per-stage record of one question (diagnostics).")
def chat_diagnostico_endpoint(request: DiagnosticoRequest) -> dict[str, Any]:
    if not DIAGNOSTICS:
        raise HTTPException(status_code=404, detail="Diagnostics disabled (ORCH_DIAGNOSTICS=false).")
    inicio = time.time()
    coleta: dict[str, Any] = {}
    preparacao = None
    if qu is not None and QU_SETTINGS.mode == "on" and qu.ready and request.qu != "off":
        preparacao = preparar_qu(request.pergunta, diagnostico=coleta)
    caminho = preparacao.caminho if preparacao is not None else "base"
    motivo = preparacao.motivo if preparacao is not None else (
        "forced_off" if request.qu == "off" else plan_failure.get() or "qu_off")
    if preparacao is None or preparacao.direta is not None:
        if preparacao is None:
            coleta.clear()
            fontes, _, documentos, concursos = recuperar_contexto(request.pergunta, diagnostico=coleta)
            preparacao = Preparacao(contexto=build_context(documentos, concursos, fontes), documentos=documentos,
                                    concursos=concursos)
        else:
            fontes = ()
            coleta.update({"saida_slm": "direct answer", "alvos": [], "consultas": [], "tracos": [], "resultados": [],
                           "extracao_s": time.time() - inicio, "recuperacao_s": 0.0})
    else:
        fontes = tuple(f for f, docs in ((CISUC, preparacao.documentos), (CALLS, preparacao.concursos)) if docs)
    documentos = preparacao.documentos
    resposta, geracao_s, uso = None, None, None
    if request.gerar:
        geracao_start = time.time()
        if preparacao.direta is not None:
            resposta = preparacao.direta
        else:
            mensagem = _gerador_mensagem(preparacao.temperatura).invoke(
                {"context": preparacao.contexto, "input": request.pergunta, "today": date.today().isoformat()})
            resposta, uso = str(mensagem.content), diagnostics.uso_do_llm(mensagem)
        geracao_s = time.time() - geracao_start
    config = {"top_k": TOP_K, "modelo_slm": SLM_MODEL,
              "modelo_llm": LLM_MODEL, "temperatura": LLM_TEMPERATURE, "fontes": list(fontes),
              "qu_mode": QU_SETTINGS.mode, "caminho": caminho, "motivo": motivo}
    return diagnostics.montar_diagnostico(
        request.pergunta, coleta, documentos, resposta, geracao_s, time.time() - inicio, config, uso
    )

# The RAG API is not exposed outside the Docker network: retrieval queries from
# outside (e.g. the evaluation script) go through here.
@app.post("/query", summary="Proxy a retrieval query to the RAG API.")
def query_endpoint(request: QueryRequest) -> dict[str, Any]:
    try:
        resposta_api = requests.post(RAG_API_URL, json=request.model_dump(), timeout=30)
        resposta_api.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"RAG API indisponível: {e}")
    return resposta_api.json()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)