"""
CISUC Chatbot Orchestrator API

This module implements the primary coordination layer for the RAG system.
It handles:
- Model pre-warming during startup (lifespan management).
- Natural language query normalization and keyword extraction (via Fast SLM).
- Coordination with the RAG API for document retrieval.
- Streaming response generation using Heavy LLM and LangChain.
"""
from __future__ import annotations
import os
import re
import requests
import time
import unicodedata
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

# ===== Environment Configuration =====
# RAG Configuration
RAG_API_URL: str = os.environ["RAG_API_URL"]
TOP_K: int = int(os.environ["RAG_TOP_K"])
# Enables POST /chat/diagnostico (per-stage record of one question). Off: the endpoint answers 404.
DIAGNOSTICS: bool = os.environ["ORCH_DIAGNOSTICS"].strip().lower() == "true"
# Experiment: at most this many chunks of the same entity come before the chunks of other entities in the final
# context (the rest only fill the TOP_K slots). 0 = off: the original merge, unchanged.
MAX_CHUNKS_PER_ENTITY: int = int(os.environ["ORCH_MAX_CHUNKS_PER_ENTITY"])
# Experiment: how the generator is prompted. atual = the original prompt and a plain join of the chunks;
# parcial = may answer with what the context holds and say what is missing, instead of the fixed refusal;
# separado = parcial + the chunks as numbered passages labelled with their type and entity.
PROMPT_VARIANT: str = os.environ["ORCH_PROMPT_VARIANT"].strip().lower()
if PROMPT_VARIANT not in ("atual", "parcial", "separado"):
    raise ValueError(f"ORCH_PROMPT_VARIANT must be atual, parcial or separado (got {PROMPT_VARIANT!r})")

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
                "RULE 1: If the question contains a PROPER NAME (e.g. a person or a project), return ONLY that name.\n"
                "RULE 2: If there is no proper name, return the 3 most important concepts, preferably translated into ENGLISH.\n"
                "RULE 3: If the question refers to MORE THAN ONE named entity (e.g. a person AND a project, or a group AND a project), "
                "return each entity separately, separated by ' | ' (e.g. 'João Silva | Projeto XPTO').\n"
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
    "Be professional, clear, and helpful. You can answer in Portuguese or English, depending on the language of the prompt.\n\n"
    "Context:\n{context}"
)

_PROMPT_PARCIAL = (
    "You are the official AI Assistant for CISUC (Centre for Informatics and Systems of the University of Coimbra).\n"
    "Your job is to answer questions using ONLY the provided context below.\n"
    "The answer may need facts from several passages (for example a research group, a researcher and a project): combine them.\n"
    "Questions may describe an entity indirectly (e.g. 'the researcher who works on X'): match the description against the context.\n"
    "If the context fully answers the question, answer it directly. Do NOT apologize or say you lack information when the context has it.\n"
    "If the context answers only part of the question, or only in general terms, say what the context does state and say clearly "
    "what it does not specify. Do NOT invent the missing part.\n"
    "Only if the context has nothing relevant to the question, say 'I'm sorry, but I don't have that information in my current database.' "
    "Do NOT hallucinate or invent answers.\n"
    "Be professional, clear, and helpful. You can answer in Portuguese or English, depending on the language of the prompt.\n\n"
)
SYSTEM_PROMPTS = {
    "atual": system_prompt,
    "parcial": _PROMPT_PARCIAL + "Context:\n{context}",
    "separado": _PROMPT_PARCIAL + "The context is a list of numbered passages, each labelled with its type and entity.\n\nContext:\n{context}",
}

prompt_resposta = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPTS[PROMPT_VARIANT]),
    ("human", "{input}"),
])

gerador_resposta = prompt_resposta | llm_principal | StrOutputParser()
# Same chain without the parser: the message keeps the token counts (used by /chat/diagnostico).
gerador_com_uso = prompt_resposta | llm_principal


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

def intercalar_resultados(listas: list[list[dict[str, Any]]], limite: int | None) -> list[dict[str, Any]]:
    """Round-robin merge of several RAG result lists, deduplicated, cut to `limite` (None = no cut).
    Interleaving keeps every query represented after the TOP_K cut."""
    vistos: set[tuple[str, str]] = set()
    saida: list[dict[str, Any]] = []
    for posicao in range(max((len(lista) for lista in listas), default=0)):
        for lista in listas:
            if posicao < len(lista):
                doc = lista[posicao]
                chave = (doc.get("metadata", {}).get("source_file", ""), doc.get("text", ""))
                if chave not in vistos:
                    vistos.add(chave)
                    saida.append(doc)
    return saida[:limite]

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

def recuperar_contexto(pergunta: str, diagnostico: dict[str, Any] | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    """Shared retrieval path for /chat and /chat/avaliacao (evaluation uses the same code).
    Queries the RAG with the SLM keywords (one per entity, REGRA 3) AND with the full
    question: keywords alone lose the descriptive part ("investigador com foco em X").

    `diagnostico`, only passed by /chat/diagnostico, is filled with what each stage saw (raw SLM
    output, queries, each query's RAG trace and results, times). The retrieval itself is the same."""
    tempo_extracao_start = time.time()
    alvo_limpo = extrator_alvos.invoke({"pergunta": pergunta}).strip()
    extracao_s = time.time() - tempo_extracao_start
    print(f"\n[DEBUG] Alvo fixado pelo SLM: '{alvo_limpo}' (Demorou: {extracao_s:.2f}s)")

    alvos = [a.strip() for a in alvo_limpo.split("|") if a.strip()] or [alvo_limpo]
    print(f"[DEBUG] A pedir informações à API RAG para a pergunta completa e os alvos: {alvos}")

    # A failing RAG call raises HTTP 502 (rag_client.pesquisar): empty context is never silent.
    # Results come back in query order (full question first, then the keywords).
    consultas = [pergunta, *alvos]
    if diagnostico is None:
        resultados_pergunta, *resultados_por_alvo = pesquisar_varias(consultas)
    else:
        recuperacao_start = time.time()
        pares = pesquisar_varias_com_traco(consultas)
        resultados_pergunta, *resultados_por_alvo = [resultados for resultados, _ in pares]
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
        ordenados = intercalar_resultados([resultados_pergunta, intercalar_resultados(resultados_por_alvo, None)], None)
        return alvos, limitar_por_entidade(ordenados, MAX_CHUNKS_PER_ENTITY, TOP_K)

    # The full question gets half of the TOP_K slots; the keyword queries share the other half.
    resultados_alvos = intercalar_resultados(resultados_por_alvo, TOP_K)
    return alvos, intercalar_resultados([resultados_pergunta, resultados_alvos], TOP_K)

def formatar_contexto(documentos: list[dict[str, Any]]) -> str:
    for i, doc in enumerate(documentos, 1):
        print(f"   [DOC {i}] Ficheiro: {doc['metadata'].get('source_file', 'N/A')[:50]}...")
    if PROMPT_VARIANT == "separado":
        passagens = []
        for i, doc in enumerate(documentos, 1):
            md = doc.get("metadata", {}) or {}
            passagens.append(f"[Passage {i}: {md.get('type', '')} | {md.get('Entity_Name', '')}]\n{doc['text']}")
        return "\n\n---\n\n".join(passagens)
    return "\n\n".join(doc["text"] for doc in documentos)

def gerador_streaming(
    pergunta_utilizador: str, documentos: list[dict[str, Any]], start_time: float
) -> Generator[str, Any, None]:
    contexto_final = formatar_contexto(documentos)

    # Stream the final response (Com o LLM Pesado)
    print(f"[DEBUG] A gerar resposta final (Stream iniciado)...")

    for chunk in gerador_resposta.stream({"context": contexto_final, "input": pergunta_utilizador}):
        yield str(chunk)

    print(f"\n[DEBUG] Tempo total de orquestração: {time.time() - start_time:.2f} segundos")

@app.post("/chat", summary="Process a user question and stream the response.")
def chat_endpoint(request: ChatRequest) -> StreamingResponse:
    start_time = time.time()
    # Retrieve BEFORE opening the stream: a RAG failure then becomes a proper HTTP 502
    # instead of a 200 whose body is cut off mid-stream.
    _, documentos = recuperar_contexto(request.pergunta)
    return StreamingResponse(
        gerador_streaming(request.pergunta, documentos, start_time),
        media_type="text/plain"
    )

# Same pipeline as /chat, non-streamed, and it also returns the chunks the LLM saw.
# Used by the RAGAS evaluation so contexts and answer come from one production run.
@app.post("/chat/avaliacao", summary="Answer plus the exact contexts used (for evaluation).")
def chat_avaliacao_endpoint(request: ChatRequest) -> dict[str, Any]:
    alvos, documentos = recuperar_contexto(request.pergunta)
    resposta = gerador_resposta.invoke({"context": formatar_contexto(documentos), "input": request.pergunta})
    return {
        "alvos": alvos,
        "contexts": [doc["text"] for doc in documentos],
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
    _, documentos = recuperar_contexto(request.pergunta, diagnostico=coleta)
    resposta, geracao_s, uso = None, None, None
    if request.gerar:
        geracao_start = time.time()
        mensagem = gerador_com_uso.invoke({"context": formatar_contexto(documentos), "input": request.pergunta})
        resposta, uso = str(mensagem.content), diagnostics.uso_do_llm(mensagem)
        geracao_s = time.time() - geracao_start
    config = {"top_k": TOP_K, "max_chunks_por_entidade": MAX_CHUNKS_PER_ENTITY, "variante_prompt": PROMPT_VARIANT,
              "modelo_slm": SLM_MODEL, "modelo_llm": LLM_MODEL, "temperatura": LLM_TEMPERATURE}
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