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
import re
import unicodedata
import requests
import time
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
import diagnostics
from rag_client import pesquisar_varias, pesquisar_varias_com_traco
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
# Experiment: at most this many chunks of the same entity come before the chunks of other entities in the final
# context (the rest only fill the TOP_K slots). 0 = off: the original merge, unchanged.
MAX_CHUNKS_PER_ENTITY: int = int(os.environ["ORCH_MAX_CHUNKS_PER_ENTITY"])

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

# ---------------------------------------------------------
# API Lifecycle (Model Warm-up)
# ---------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Manages the FastAPI application lifecycle, including critical model warm-up.
    Ensures both models are loaded into GPU memory.
    """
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
                "RULE 4: If the question cites the IDENTIFIER of a funding call (e.g. HORIZON-CL4-2027-04-DIGITAL-EMERGING-05), return it exactly.\n"
                "Return ONLY the search text, without quotes, without extra punctuation and without explanations."),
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

class DiagnosticoRequest(ChatRequest):
    gerar: bool = Field(default=True, description="False stops after retrieval (no answer is generated).")

class QueryRequest(BaseModel):
    query: str = Field(..., description="The search string to find relevant chunks for.")
    top_k: int = Field(default=15, description="Number of relevant documents to return.")

# ---------------------------------------------------------
# Main Logic (Streaming)
# ---------------------------------------------------------

def chave_entidade(doc: dict[str, Any]) -> str:
    """What a chunk is about: the group's file for a group (its Entity_Name is only a section title), else the
    Entity_Name (or the 'About: X' header of the text). Not source_file: all researchers share one file."""
    md = doc.get("metadata", {}) or {}
    if md.get("type") == "research_group":
        return md.get("source_file", "")
    cabecalho = re.search(r"About:\s*([^\]|]+)", doc.get("text", ""))
    nome = md.get("Entity_Name") or (cabecalho.group(1) if cabecalho else "")
    normalizado = re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode().lower()).strip()
    return normalizado or doc.get("text", "")


def limitar_por_entidade(ordenados: list[dict[str, Any]], maximo: int, limite: int) -> list[dict[str, Any]]:
    """Stable reorder: at most `maximo` chunks of each entity first, in their order; the chunks over that limit
    follow (also in order) and only fill the `limite` slots when there are too few other entities."""
    contagem: dict[str, int] = {}
    dentro: list[dict[str, Any]] = []
    fora: list[dict[str, Any]] = []
    for doc in ordenados:
        chave = chave_entidade(doc)
        if contagem.get(chave, 0) < maximo:
            contagem[chave] = contagem.get(chave, 0) + 1
            dentro.append(doc)
        else:
            fora.append(doc)
    return (dentro + fora)[:limite]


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
        if MAX_CHUNKS_PER_ENTITY > 0:
            # Same merge order, but uncut, then the per-entity limit decides what the TOP_K slots hold.
            ordenados = intercalar_resultados(
                [resultados_pergunta, intercalar_resultados(por_alvo, None, cisuc_key)], None, cisuc_key)
            documentos = limitar_por_entidade(ordenados, MAX_CHUNKS_PER_ENTITY, TOP_K)
        else:
            documentos = combinar(resultados_pergunta, por_alvo, TOP_K, cisuc_key)
    if CALLS in fontes:
        resultados_pergunta, *por_alvo = pesquisar_varias([pergunta, *alvos], url=CALLS_API_URL, top_k=CALLS_TOP_K)
        concursos = combinar(resultados_pergunta, por_alvo, CALLS_TOP_K, calls_key)

    for i, doc in enumerate(documentos, 1):
        print(f"   [DOC {i}] Ficheiro: {doc['metadata'].get('source_file', 'N/A')[:50]}...")
    for i, doc in enumerate(concursos, 1):
        print(f"   [CALL {i}] {doc['metadata'].get('natural_key', 'N/A')}")
    return fontes, alvos, documentos, concursos


def gerador_streaming(pergunta_utilizador: str, contexto_final: str, start_time: float) -> Generator[str, Any, None]:
    print("[DEBUG] A gerar resposta final (Stream iniciado)...")
    resposta = {"context": contexto_final, "input": pergunta_utilizador, "today": date.today().isoformat()}
    for chunk in gerador_resposta.stream(resposta):
        yield str(chunk)
    print(f"\n[DEBUG] Tempo total de orquestração: {time.time() - start_time:.2f} segundos")


@app.post("/chat", summary="Process a user question and stream the response.")
def chat_endpoint(request: ChatRequest) -> StreamingResponse:
    start_time = time.time()
    # Retrieve BEFORE opening the stream: a RAG failure then becomes a proper HTTP 502
    # instead of a 200 whose body is cut off mid-stream.
    fontes, _, documentos, concursos = recuperar_contexto(request.pergunta)
    return StreamingResponse(
        gerador_streaming(request.pergunta, build_context(documentos, concursos, fontes), start_time),
        media_type="text/plain",
    )

# Same pipeline as /chat, non-streamed, and it also returns the chunks the LLM saw.
# Used by the RAGAS evaluation so contexts and answer come from one production run.
@app.post("/chat/avaliacao", summary="Answer plus the exact contexts used (for evaluation).")
def chat_avaliacao_endpoint(request: ChatRequest) -> dict[str, Any]:
    fontes, alvos, documentos, concursos = recuperar_contexto(request.pergunta)
    contexto = build_context(documentos, concursos, fontes)
    resposta = gerador_resposta.invoke({"context": contexto, "input": request.pergunta, "today": date.today().isoformat()})
    return {
        "alvos": alvos,
        "contexts": [doc["text"] for doc in documentos + concursos],
        "response": resposta,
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
    fontes, _, documentos, concursos = recuperar_contexto(request.pergunta, diagnostico=coleta)
    resposta, geracao_s = None, None
    if request.gerar:
        geracao_start = time.time()
        resposta = gerador_resposta.invoke({"context": build_context(documentos, concursos, fontes),
                                            "input": request.pergunta, "today": date.today().isoformat()})
        geracao_s = time.time() - geracao_start
    config = {"top_k": TOP_K, "max_chunks_por_entidade": MAX_CHUNKS_PER_ENTITY, "modelo_slm": SLM_MODEL,
              "modelo_llm": LLM_MODEL, "temperatura": LLM_TEMPERATURE, "fontes": list(fontes)}
    return diagnostics.montar_diagnostico(
        request.pergunta, coleta, documentos, resposta, geracao_s, time.time() - inicio, config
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