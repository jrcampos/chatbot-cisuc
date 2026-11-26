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
from typing import Generator, Any, AsyncGenerator
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import ChatOpenAI
from qu_integration import QUSettings, QueryUnderstanding
from rag_client import REQUEST_TIMEOUT, pesquisar, pesquisar_varias
from routing import (CALLS, CISUC, ROUTING_RULE, build_context, calls_key, cisuc_key, combinar,
                     intercalar_resultados, parse_targets)

# ===== Environment Configuration =====
# RAG Configuration
RAG_API_URL: str = os.environ["RAG_API_URL"]
TOP_K: int = int(os.environ["RAG_TOP_K"])

# Funding calls (RAG_CALLS). CALLS_SOURCE=off keeps the CISUC-only behaviour.
CALLS_ENABLED: bool = os.environ["CALLS_SOURCE"].lower() == "on"
CALLS_API_URL: str = os.environ["CALLS_API_URL"]
CALLS_TOP_K: int = int(os.environ["CALLS_TOP_K"])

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

# Query understanding (QU_MODE=off|shadow|on; see qu_integration.py)
QU_SETTINGS: QUSettings = QUSettings.from_env()
qu: QueryUnderstanding | None = (
    QueryUnderstanding(QU_SETTINGS, ollama_url=os.environ.get("OLLAMA_URL")) if QU_SETTINGS.mode != "off" else None
)
print(f"       -> Query understanding: {QU_SETTINGS.mode} (modelo: {QU_SETTINGS.model})")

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
    ("system", "A tua tarefa é extrair as palavras-chave principais desta pergunta do utilizador para usar num motor de busca.\n"
                + (ROUTING_RULE if CALLS_ENABLED else "") +
                "REGRA 1: Se a pergunta contiver um NOME PRÓPRIO (ex: pessoa ou projeto), devolve APENAS esse nome.\n"
                "REGRA 2: Se não houver nome próprio, devolve os 3 conceitos mais importantes, preferencialmente traduzidos para INGLÊS.\n"
                "REGRA 3: Se a pergunta referenciar MAIS DE UMA entidade nomeada (ex: uma pessoa E um projeto, ou um grupo E um projeto), "
                "devolve cada entidade separadamente, separadas por ' | ' (ex: 'João Silva | Projeto XPTO').\n"
                "REGRA 4: Se a pergunta citar o IDENTIFICADOR de um concurso (ex: HORIZON-CL4-2027-04-DIGITAL-EMERGING-05), devolve-o exatamente.\n"
                "Devolve APENAS o texto de pesquisa, sem aspas, sem pontuação extra e sem explicações."),
    ("human", "{pergunta}")
])
extrator_alvos = prompt_extracao | slm_extrator | StrOutputParser()

# 2. Final Answer Generator: Usamos o LLM Pesado aqui!
system_prompt = (
    "You are the official AI Assistant for CISUC (Centre for Informatics and Systems of the University of Coimbra).\n"
    "Your job is to answer questions using ONLY the provided context below.\n"
    "Answer the question directly when the context contains the answer. Do NOT apologize or say you lack information when the context has it.\n"
    "Questions may describe an entity indirectly (e.g. 'the researcher who works on X'): match the description against the context.\n"
    "Only if the context does not contain the answer, say 'I'm sorry, but I don't have that information in my current database.' Do NOT hallucinate or invent answers.\n"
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


class ChatRequest(BaseModel):
    pergunta: str = Field(..., description="The user's question to be processed.")

class QueryRequest(BaseModel):
    query: str = Field(..., description="The search string to find relevant chunks for.")
    top_k: int = Field(default=15, description="Number of relevant documents to return.")

# ---------------------------------------------------------
# Main Logic (Streaming)
# ---------------------------------------------------------

def recuperar_contexto(pergunta: str) -> tuple[tuple[str, ...], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Shared retrieval path for /chat and /chat/avaliacao. Routes with the SLM source tag, then queries
    each selected RAG with the full question AND the SLM keywords (one per entity, REGRA 3): keywords
    alone lose the descriptive part of the question. A failing RAG call raises HTTP 502."""
    tempo_extracao_start = time.time()
    alvo_limpo = extrator_alvos.invoke({"pergunta": pergunta}).strip()
    print(f"\n[DEBUG] Alvo fixado pelo SLM: '{alvo_limpo}' (Demorou: {time.time() - tempo_extracao_start:.2f}s)")

    fontes, alvos = parse_targets(alvo_limpo, CALLS_ENABLED)
    print(f"[DEBUG] Fontes: {fontes} | pergunta completa + {len(alvos)} alvo(s): {alvos}")

    documentos: list[dict[str, Any]] = []
    concursos: list[dict[str, Any]] = []
    if CISUC in fontes:
        resultados_pergunta, *por_alvo = pesquisar_varias([pergunta, *alvos])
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


def preparar_qu(pergunta: str) -> Preparacao | None:
    """QU_MODE=on: the plan drives retrieval and the answer. None = use the off path."""
    if qu is None:
        return None
    inicio = time.perf_counter()
    plano = qu.plan(pergunta)
    if plano is None:
        return None
    direta = qu.direct_answer(plano)
    if direta is not None:
        qu.log(plano, pergunta, "on", (time.perf_counter() - inicio) * 1000)
        return Preparacao(direta=direta)

    topicos = set(plano.get("topics") or [])
    usa_calls = CALLS_ENABLED and ("calls" in topicos or plano["intent"] == "web_fetch")
    usa_cisuc = not usa_calls or bool(topicos - {"calls"}) or bool(plano.get("entities"))
    fontes = tuple(f for f, ativo in ((CISUC, usa_cisuc), (CALLS, usa_calls)) if ativo)

    estruturado = qu.compile(plano, CALLS_ENABLED)
    documentos: list[dict[str, Any]] = []
    concursos: list[dict[str, Any]] = []
    if CISUC in fontes:
        listas = []
        for sq in estruturado.queries:
            k = sq.top_k * 3 if sq.diversify else sq.top_k
            resultados = pesquisar(sq.text, REQUEST_TIMEOUT, top_k=k, where=sq.where)
            listas.append(_por_entidade(resultados, sq.top_k) if sq.diversify else resultados)
        documentos = intercalar_resultados(listas, TOP_K, cisuc_key)
    if CALLS in fontes:
        consultas = [pergunta]
        if estruturado.calls_query and estruturado.calls_query != pergunta:
            consultas.append(estruturado.calls_query)
        resultados_calls = pesquisar_varias(consultas, url=CALLS_API_URL, top_k=CALLS_TOP_K)
        concursos = intercalar_resultados(resultados_calls, CALLS_TOP_K, calls_key)

    blocos = [estruturado.facts, qu.notes(plano), build_context(documentos, concursos, fontes)]
    qu.log(plano, pergunta, "on", (time.perf_counter() - inicio) * 1000, estruturado)
    return Preparacao(
        contexto="\n\n".join(b for b in blocos if b),
        temperatura=qu.temperature(plano),
        alvos=[e["id"] for e in plano.get("entities", [])],
        documentos=documentos,
        concursos=concursos,
        factos=estruturado.facts,
        conjunto=[i for c in estruturado.clauses if c.mode == "set" for i in c.ids],
    )


def preparar(pergunta: str) -> Preparacao:
    """Shared by /chat and /chat/avaliacao. Retrieval happens here, before any stream opens."""
    if qu is not None and QU_SETTINGS.mode == "on" and qu.ready:
        preparacao = preparar_qu(pergunta)
        if preparacao is not None:
            return preparacao
    if qu is not None and QU_SETTINGS.mode == "shadow":
        qu.shadow(pergunta, CALLS_ENABLED)
    fontes, alvos, documentos, concursos = recuperar_contexto(pergunta)
    return Preparacao(contexto=build_context(documentos, concursos, fontes), alvos=alvos,
                      documentos=documentos, concursos=concursos)


def _gerador(temperatura: float | None) -> Any:
    if temperatura is None:
        return gerador_resposta
    return prompt_resposta | llm_com_temperatura(temperatura) | StrOutputParser()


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
    preparacao = preparar(request.pergunta)
    return StreamingResponse(
        gerador_streaming(request.pergunta, preparacao, start_time),
        media_type="text/plain",
    )

# Same pipeline as /chat, non-streamed, and it also returns the chunks the LLM saw.
# Used by the RAGAS evaluation so contexts and answer come from one production run.
@app.post("/chat/avaliacao", summary="Answer plus the exact contexts used (for evaluation).")
def chat_avaliacao_endpoint(request: ChatRequest) -> dict[str, Any]:
    preparacao = preparar(request.pergunta)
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
    }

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