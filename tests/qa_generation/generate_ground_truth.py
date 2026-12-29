"""
CISUC RAG Evaluation — Fase 1: Geração do Ground Truth.

Gera perguntas e respostas de referência (ground truth) por lotes, a partir
do corpus por entidade em tests/qa_generation/corpus/corpus.json (produzido
por extract_corpus.py), cobrindo seis fontes: Grupos, Pessoas, Projetos,
Institucional, Artigos e perguntas Estratégicas que cruzam pessoas/projetos
e grupos/projetos.

Cada categoria constrói os seus lotes (documentos + número de perguntas a
pedir) com um gerador aleatório próprio, semeado a partir de --seed e do nome
da categoria: gerar só um subconjunto de categorias (--categorias) produz
exatamente os mesmos lotes que essas categorias teriam numa geração completa.

As perguntas e respostas são geradas em inglês (regra 1 do prompt,
verificada em parece_portugues), mesmo quando os documentos estão em
português; os nomes próprios mantêm-se como no corpus.

O chatbot responde a partir da base de conhecimento inteira, não dos
excertos que o gerador vê. Por isso cada pergunta tem de ser respondível
sem referência a "o texto", e nenhuma referência pode afirmar que algo não
existe: os excertos são truncados a LIMITE_CARACTERES por documento, e o
que falta num excerto pode estar noutro documento. Estas regras estão no
prompt (REGRAS_PERGUNTAS) e são verificadas em código (verificar_par): um par
que as viola é rejeitado e o lote é pedido de novo para as perguntas em
falta, até MAX_TENTATIVAS vezes.

Ligações usadas nas perguntas estratégicas:

- Pessoa<->Projeto: pares com ligação real no corpus (projetos do perfil).
- Grupo<->Projeto: as páginas dos grupos não listam projetos; a ligação
  deriva-se dos membros. Cada lote junta a página do grupo (com a lista dos
  seus membros) e projetos com pelo menos um membro desse grupo.

Os documentos de projeto e de grupo começam com a lista completa de membros,
para que esta nunca fique fora do excerto truncado: é o que permite ao
modelo (e ao validador) saber se uma pergunta "que investigador..." tem uma
única resposta.

Cada par guarda a sua proveniência: categoria, identificador do lote e ids
dos documentos de origem (fontes). validate_ground_truth.py reconstrói o
contexto a partir dessas fontes.

A chamada ao modelo está isolada em invocar_llm(system_prompt, human_prompt),
que devolve o JSON da resposta como dict. QA_LLM_PROVIDER escolhe o
fornecedor: "vertex" (Gemini no Vertex AI, com as Application Default
Credentials do gcloud) ou "openai".

Output: tests/qa_generation/output/ragas_ground_truth.json
({"_meta": {...}, "qa_pairs": [...]}), consumido pelas Fases 2 e 3 de
tests/rag_ravluator.py. Pares rejeitados pelas verificações vão para
<output>_rejeitados.json, para auditoria.

Uso:
    python3 tests/qa_generation/generate_ground_truth.py
    python3 tests/qa_generation/generate_ground_truth.py --dry-run
    python3 tests/qa_generation/generate_ground_truth.py \\
        --categorias Estrategico_PessoaProjeto Estrategico_GrupoProjeto \\
        --output tests/qa_generation/output/estrategico.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent.parent

OUTPUT_DIR = SCRIPT_DIR / "output"
GROUND_TRUTH_FILE = OUTPUT_DIR / "ragas_ground_truth.json"
CORPUS_FILE = SCRIPT_DIR / "corpus" / "corpus.json"

SEED_PADRAO = 42
LIMITE_CARACTERES = 3000
MAX_TENTATIVAS = 2
TEMPERATURA = 0.2

# ========================================================
# CONFIGURAÇÃO DE AMOSTRAGEM (ALVO: 508 PERGUNTAS)
#
# Grupos: 6 grupos no corpus, 3 perguntas por grupo.
#
# Estrategico: dividido em dois sub-alvos, com mais peso por ser a categoria
# que exige cruzar informação de duas fontes.
#
# Pessoas, Projetos: uma pergunta por entidade amostrada, sem chegar a
# cobrir todas (153 pessoas / 388 projetos).
# ========================================================
META_PERGUNTAS = {
    "Grupos": 18,
    "Pessoas": 140,
    "Projetos": 120,
    "Institucional": 40,
    # 47 = 40 + 7 perguntas que os lotes fechados com --fechar-lote não conseguem dar sem
    # repetir factos (páginas institucionais e pares pessoa-projeto esgotados).
    "Artigos": 47,
    "Estrategico_PessoaProjeto": 100,
    "Estrategico_GrupoProjeto": 50,
}

# Projetos por lote e lotes por grupo nas perguntas Grupo<->Projeto.
PROJETOS_POR_LOTE_GRUPO = 3
LOTES_POR_GRUPO = 3

REGRAS_PERGUNTAS = """MANDATORY RULES:
1. Write every question and every reference answer in English, even when the
   documents are in Portuguese. Keep proper names (people, projects, funders,
   institutions) exactly as written in the documents.
2. The documents are excerpts from a larger knowledge base. The question will
   be asked to an assistant that searches that whole knowledge base and has
   never seen these excerpts. So the question always names the person,
   project, group or news item it is about, and never refers to "the text",
   "the document", "the excerpt", "the provided text", "according to the
   text" or similar. The same applies to the reference answer.
3. Ask only about facts the documents state. Never write a question whose
   answer is that something does not exist, is not mentioned, is not
   identified or is not specified. If the documents are not enough for a
   question, pick another fact.
4. In a "who", "which researcher" or "which project" question, the clue must
   single out one answer among ALL members and projects listed in the
   documents. If more than one person or project matches the clue, the
   reference answer lists all of them.
5. The examples given are illustrative: never copy placeholders such as X, Y,
   "researcher X" or "project Y" into the question.
6. Do not ask about menus, navigation, empty-page messages or collection
   metadata (URL, scraping date, internal ids).
7. The reference answer is one to three complete sentences that answer
   exactly what the question asks and nothing more: every fact in it is
   stated in the documents, and no unrequested details (dates, funders,
   partners) are added. Each question asks for at most two things.
8. Group leadership: the official leader of each group is the one given in
   the "Official group leader" line. Ignore other claims about who leads a
   group."""

# Referências ao excerto em vez de à entidade.
REFERENCIA_AO_TEXTO_RE = re.compile(
    r"\b(?:n?o|d?o|pelo|neste|nesse|deste|desse)\s+(?:texto|documento|excerto)s?\b"
    r"|\btextos?\s+fornecidos?\b|\bdocumentos?\s+fornecidos?\b"
    r"|\b(?:segundo|de acordo com|conforme)\s+(?:o|os)\s+(?:texto|documento)s?\b"
    r"|\bthe\s+(?:text|document|excerpt)s?\b|\bprovided\s+(?:text|document)s?\b"
    r"|\b(?:in|from|according to|outlined in|mentioned in)\s+(?:his|her|their|the)\s+(?:profile|bio|biography|description)(?![\w-])"
    r"|\b(?:profile|bio)\s+description\b"
    r"|\w's\s+(?:research\s+)?(?:profile|bio)(?![\w-])",
    re.IGNORECASE,
)

# Referências que afirmam ausência de informação.
AUSENCIA_RE = re.compile(
    r"\bnão\s+(?:é|são|foi|foram|está|estão)\s+(?:explicitamente\s+)?"
    r"(?:mencionad|identificad|referid|especificad|nomead|indicad|descrit|apresentad|associad)"
    r"|\bnão\s+(?:menciona|identifica|refere|especifica|nomeia|indica|descreve|apresenta|associa|detalha)\b"
    r"|\bnão\s+há\s+(?:informação|menção|referência|evidência)"
    r"|\bsem\s+(?:informação|menção|referência)\b"
    r"|\bdoes\s+not\s+(?:mention|identify|specify|name|describe|indicate|detail|associate)\b"
    r"|\b(?:is|are)\s+not\s+(?:explicitly\s+)?(?:mentioned|identified|specified|named|described)\b"
    r"|\bno\s+(?:information|mention|evidence)\b"
    r"|\bthere\s+(?:is|are)\s+no\s+(?:specific\s+|explicit\s+)?(?:information|mention|evidence|reference)"
    r"|\bno\s+(?:specific|explicit|concrete)\s+(?:project|researcher|publication|information)s?\s+(?:is|are)\b",
    re.IGNORECASE,
)

# Marcadores dos exemplos do prompt copiados para a pergunta.
MARCADOR_RE = re.compile(
    r"\b(?:projeto|projecto|project|investigador|investigadora|researcher|grupo|group|pessoa|person)\s+[XYZ]\b"
)

# Palavras funcionais que distinguem português de inglês.
PALAVRAS_PT = frozenset(
    "não que de do da dos das em no na nos nas um uma para com os as ao aos pelo pela qual quais "
    "quem é são foi está seu sua projeto investigador grupo objetivo".split()
)
PALAVRAS_EN = frozenset(
    "the of and in on is are was which what who whose for with by to from at its their "
    "project researcher group objective".split()
)
PALAVRA_RE = re.compile(r"[a-zà-ÿ]+")
# Títulos e nomes citados, que ficam na língua original.
CITACAO_RE = re.compile(r'"[^"]*"|“[^”]*”|«[^»]*»' + r"|'[^']*'")

# Perguntas que pedem uma pessoa como resposta.
PERGUNTA_PESSOA_RE = re.compile(
    r"^\s*(?:quem\b|que\s+investigador|qual\s+(?:o\s+|a\s+)?investigador|qual\s+dos\s+investigadores"
    r"|quais\s+(?:os\s+)?investigadores|who\b|which\s+researcher)",
    re.IGNORECASE,
)


# --------------------------------------------------------
# Modelo
# --------------------------------------------------------

# Variáveis obrigatórias por fornecedor (QA_LLM_PROVIDER).
VARIAVEIS_PROVEDOR = {
    "vertex": ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "QA_VERTEX_MODEL_GENERATE", "QA_VERTEX_MODEL_VALIDATE"),
    "openai": ("OPENAI_API_KEY", "OPENAI_MODEL_EVALUATOR"),
}
# Modelo por papel: a geração e a validação podem usar modelos diferentes, para que
# o validador não aprove os erros do próprio modelo que gerou as perguntas.
VARIAVEL_MODELO = {
    "vertex": {"gerar": "QA_VERTEX_MODEL_GENERATE", "validar": "QA_VERTEX_MODEL_VALIDATE"},
    "openai": {"gerar": "OPENAI_MODEL_EVALUATOR", "validar": "OPENAI_MODEL_EVALUATOR"},
}
TIMEOUT_SEGUNDOS = 300
# Erros temporários do fornecedor que justificam repetir a chamada.
ERROS_TEMPORARIOS_RE = re.compile(r"\b(?:429|500|502|503|504)\b|DEADLINE_EXCEEDED|UNAVAILABLE|RESOURCE_EXHAUSTED")
TENTATIVAS_REDE = 3
ESPERA_BASE_SEGUNDOS = 10

_cliente_vertex = None
# Uma entrada por chamada ao modelo (tokens e duração), para estimar custos.
USO: list[dict] = []


def verificar_configuracao() -> None:
    """Falha cedo se faltar configuração do modelo, antes de qualquer chamada."""
    provedor = os.getenv("QA_LLM_PROVIDER")
    if provedor not in VARIAVEIS_PROVEDOR:
        sys.exit(f"[ERRO] QA_LLM_PROVIDER deve ser um de {sorted(VARIAVEIS_PROVEDOR)} (config/evaluation.env).")
    em_falta = [v for v in VARIAVEIS_PROVEDOR[provedor] if not os.getenv(v)]
    if em_falta:
        sys.exit(f"[ERRO] Variáveis em falta para {provedor} (config/ ou secrets/evaluation.env): {', '.join(em_falta)}")
    if provedor == "vertex":
        try:
            import google.genai  # noqa: F401
        except ImportError:
            sys.exit("[ERRO] QA_LLM_PROVIDER=vertex requer o pacote google-genai "
                     "(pip install -r tests/qa_generation/requirements.txt).")


def modelo(papel: str) -> str:
    """Modelo usado num papel ("gerar" ou "validar"), segundo QA_LLM_PROVIDER."""
    return os.environ[VARIAVEL_MODELO[os.environ["QA_LLM_PROVIDER"]][papel]]


def invocar_llm(system_prompt: str, human_prompt: str, papel: str = "gerar") -> dict:
    """Chama o modelo do papel indicado em modo JSON e devolve a resposta como dict."""
    nome_modelo = modelo(papel)
    chamar = _invocar_vertex if os.environ["QA_LLM_PROVIDER"] == "vertex" else _invocar_openai
    inicio = time.monotonic()
    for tentativa in range(1, TENTATIVAS_REDE + 1):
        try:
            resposta, tokens = chamar(system_prompt, human_prompt, nome_modelo)
            break
        except Exception as e:
            if tentativa == TENTATIVAS_REDE or not ERROS_TEMPORARIOS_RE.search(str(e)):
                raise
            espera = ESPERA_BASE_SEGUNDOS * 2 ** (tentativa - 1)
            print(f"   [AVISO] Erro temporário ({str(e)[:80]}); nova tentativa em {espera}s.")
            time.sleep(espera)
    USO.append({
        "papel": papel,
        "modelo": nome_modelo,
        **tokens,
        "segundos": round(time.monotonic() - inicio, 1),
    })
    return resposta


def resumo_uso(uso: list[dict]) -> dict:
    """Totais de tokens e chamadas por modelo e papel."""
    totais: dict[str, dict] = {}
    for u in uso:
        t = totais.setdefault(f"{u['modelo']} ({u['papel']})", {
            "chamadas": 0, "entrada": 0, "saida": 0, "raciocinio": 0, "segundos": 0.0,
        })
        t["chamadas"] += 1
        t["entrada"] += u.get("entrada") or 0
        t["saida"] += u.get("saida") or 0
        t["raciocinio"] += u.get("raciocinio") or 0
        t["segundos"] = round(t["segundos"] + u.get("segundos", 0), 1)
    return totais


# Preço (USD por milhão de tokens) por papel, opcional: QA_PRICE_<GENERATE|VALIDATE>_<IN|OUT>.
# Os tokens de raciocínio são cobrados como saída.
PAPEL_PRECO = {"gerar": "GENERATE", "validar": "VALIDATE"}


def precos(papel: str) -> tuple[float, float] | None:
    sufixo = PAPEL_PRECO.get(papel)
    entrada = os.getenv(f"QA_PRICE_{sufixo}_IN")
    saida = os.getenv(f"QA_PRICE_{sufixo}_OUT")
    if not sufixo or not entrada or not saida:
        return None
    return float(entrada), float(saida)


def custo_estimado(papel: str, t: dict) -> float | None:
    p = precos(papel)
    if p is None:
        return None
    return (t["entrada"] * p[0] + (t["saida"] + t["raciocinio"]) * p[1]) / 1_000_000


def gravar_uso(caminho: Path, silencioso: bool = False) -> None:
    resumo = resumo_uso(USO)
    for chave, t in resumo.items():
        t["custo_estimado_usd"] = custo_estimado(chave.rsplit("(", 1)[1].rstrip(")"), t)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as f:
        json.dump({"resumo": resumo, "chamadas": USO}, f, indent=2, ensure_ascii=False)
    if silencioso:
        return
    for chave, t in resumo.items():
        custo = t["custo_estimado_usd"]
        print(f"   Uso {chave}: {t['chamadas']} chamadas, {t['entrada']} tokens de entrada, "
              f"{t['saida']} de saída, {t['raciocinio']} de raciocínio"
              + (f" ≈ ${custo:.4f}" if custo is not None else ""))
    print(f"   Detalhe de uso -> {caminho.name}")


def _invocar_openai(system_prompt: str, human_prompt: str, nome_modelo: str) -> tuple[dict, dict]:
    resposta = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={
            "model": nome_modelo,
            "temperature": TEMPERATURA,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": human_prompt},
            ],
        },
        timeout=TIMEOUT_SEGUNDOS,
    )
    resposta.raise_for_status()
    dados = resposta.json()
    uso = dados.get("usage") or {}
    detalhe = uso.get("completion_tokens_details") or {}
    tokens = {
        "entrada": uso.get("prompt_tokens"),
        "saida": (uso.get("completion_tokens") or 0) - (detalhe.get("reasoning_tokens") or 0),
        "raciocinio": detalhe.get("reasoning_tokens"),
    }
    return json.loads(dados["choices"][0]["message"]["content"]), tokens


def _invocar_vertex(system_prompt: str, human_prompt: str, nome_modelo: str) -> tuple[dict, dict]:
    """Gemini no Vertex AI, autenticado com as Application Default Credentials."""
    global _cliente_vertex
    from google import genai
    from google.genai import types

    if _cliente_vertex is None:
        _cliente_vertex = genai.Client(
            vertexai=True,
            project=os.environ["GOOGLE_CLOUD_PROJECT"],
            location=os.environ["GOOGLE_CLOUD_LOCATION"],
            http_options=types.HttpOptions(timeout=TIMEOUT_SEGUNDOS * 1000),
        )
    resposta = _cliente_vertex.models.generate_content(
        model=nome_modelo,
        contents=human_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=TEMPERATURA,
            response_mime_type="application/json",
        ),
    )
    uso = resposta.usage_metadata
    tokens = {
        "entrada": getattr(uso, "prompt_token_count", None),
        "saida": getattr(uso, "candidates_token_count", None),
        "raciocinio": getattr(uso, "thoughts_token_count", None),
    }
    if not resposta.text:
        USO.append({"papel": "falhada", "modelo": nome_modelo, **tokens})
        raise RuntimeError(f"Resposta vazia do Vertex (finish_reason: {_motivo_fim(resposta)})")
    return json.loads(resposta.text), tokens


def _motivo_fim(resposta) -> str:
    candidatos = getattr(resposta, "candidates", None) or []
    return str(getattr(candidatos[0], "finish_reason", "desconhecido")) if candidatos else "sem candidatos"


# --------------------------------------------------------
# Corpus
# --------------------------------------------------------

def _doc(doc_id: str, nome: str, texto: str, membros: list[str] | None = None) -> dict:
    return {"id": doc_id, "nome": nome, "texto": texto, "membros": membros or []}


def _com_membros(titulo: str, membros: list[str], texto: str) -> str:
    """Põe a lista completa de membros no início, para não ser cortada pela truncagem."""
    if not membros:
        return texto
    return f"{titulo} (complete list): {'; '.join(membros)}\n\n{texto}"


def lideres_grupos(corpus: dict) -> dict[str, dict]:
    """Líder oficial e nomes de cada grupo, a partir da página do grupo e dos perfis.

    A página do grupo tem uma linha "<nome do grupo><líder>Group Leader"; o líder
    é o nome de investigador mais longo com que esse prefixo termina. Os perfis
    dão nomes alternativos do grupo ("- **Adaptive Computation (AC):**").
    """
    pessoas = sorted((p["name"] for p in corpus["people"]), key=len, reverse=True)
    nomes: dict[str, set[str]] = {}
    for p in corpus["people"]:
        for nome, sigla in re.findall(r"^- \*\*([^*\n]+?) \((\w+)\):\*\*", p["text"], re.MULTILINE):
            nomes.setdefault(sigla.lower(), set()).update({nome.strip(), sigla})

    resultado = {}
    for g in corpus["groups"]:
        m = re.search(r"^([^\n]*?)Group Leader", g["text"], re.MULTILINE)
        if not m:
            continue
        prefixo = m.group(1).strip()
        lider = next((n for n in pessoas if prefixo.endswith(n)), None)
        if not lider:
            continue
        nome_pagina = prefixo[: -len(lider)].strip()
        resultado[g["id"]] = {
            "lider": lider,
            "nomes": sorted({g["id"].upper(), nome_pagina, *nomes.get(g["id"], set())} - {""}),
        }
    return resultado


def carregar_corpus(caminho: Path = CORPUS_FILE) -> dict:
    with caminho.open("r", encoding="utf-8") as f:
        return json.load(f)


def construir_documentos(corpus: dict) -> dict[str, list[dict]]:
    """Organiza o corpus em documentos com id único, por categoria.

    Os ids são estáveis para o mesmo corpus.json e servem de proveniência de
    cada pergunta: validate_ground_truth.py usa-os para reconstruir o texto de
    origem.
    """
    lideres = lideres_grupos(corpus)

    def cabecalho_grupo(gid: str) -> str:
        info = lideres.get(gid)
        return f"Official group leader: {info['lider']}\n" if info else ""

    membros_por_grupo: dict[str, list[str]] = {}
    for pessoa in corpus["people"]:
        for grupo in pessoa.get("groups", []):
            membros_por_grupo.setdefault(grupo, []).append(pessoa["name"])

    return {
        "grupos": [
            _doc(
                f"grupo:{g['id']}",
                f"Grupo {g['id'].upper()}",
                cabecalho_grupo(g["id"])
                + _com_membros(f"Members of group {g['id'].upper()}", membros_por_grupo.get(g["id"], []), g["text"]),
                membros_por_grupo.get(g["id"], []),
            )
            for g in corpus["groups"]
        ],
        "pessoas": [_doc(f"pessoa:{p['name']}", p["name"], p["text"]) for p in corpus["people"]],
        "projetos": [
            _doc(
                f"projeto:{p['name']}",
                p["name"],
                _com_membros("Associated members", p.get("members", []), p["text"]),
                p.get("members", []),
            )
            for p in corpus["projects"]
        ],
        "institucional": [_doc(f"institucional:{i['id']}", i["id"], i["text"]) for i in corpus["institutional"]],
        # Há títulos de notícias repetidos: o id usa a posição no corpus.
        "artigos": [
            _doc(f"artigo:{n}", a["title"], a["text"]) for n, a in enumerate(corpus.get("articles", []))
        ],
    }


def indexar_documentos(documentos: dict[str, list[dict]]) -> dict[str, dict]:
    return {d["id"]: d for docs in documentos.values() for d in docs}


def texto_para_prompt(lote: list[dict]) -> str:
    """Contexto de um lote, tal como é enviado ao gerador e ao validador."""
    return "".join(f"\n\n--- Doc: {d['nome']} ---\n" + d["texto"][:LIMITE_CARACTERES] for d in lote)


# --------------------------------------------------------
# Lotes
# --------------------------------------------------------

def dividir(docs: list, tamanho: int) -> list[list]:
    return [docs[i:i + tamanho] for i in range(0, len(docs), tamanho)]


def distribuir(meta: int, n_lotes: int) -> list[int]:
    """Reparte meta perguntas por n_lotes, com o resto espalhado pelos primeiros lotes."""
    if n_lotes <= 0 or meta <= 0:
        return []
    base, resto = divmod(meta, n_lotes)
    return [base + (1 if i < resto else 0) for i in range(n_lotes) if base + (1 if i < resto else 0) > 0]


def lotes_por_documento(docs: list[dict], meta: int, tamanho: int, rng: random.Random) -> list[tuple[list[dict], int]]:
    """Uma pergunta por documento, sobre meta documentos amostrados."""
    amostra = rng.sample(docs, min(meta, len(docs)))
    return [(lote, len(lote)) for lote in dividir(amostra, tamanho)]


def lotes_baralhados(docs: list[dict], meta: int, tamanho: int, rng: random.Random) -> list[tuple[list[dict], int]]:
    """Todos os documentos, baralhados, com meta perguntas repartidas pelos lotes."""
    docs = list(docs)
    rng.shuffle(docs)
    lotes = dividir(docs, tamanho)
    return list(zip(lotes, distribuir(meta, len(lotes))))


def lotes_pessoa_projeto(
    corpus: dict, documentos: dict[str, list[dict]], meta: int, rng: random.Random,
    pares_por_lote: int = 2, perguntas_por_par: int = 2,
) -> list[tuple[list[dict], int]]:
    """Lotes de pares (pessoa, um dos seus projetos), com ligação real no corpus."""
    pessoas = {d["nome"]: d for d in documentos["pessoas"]}
    projetos = {d["nome"]: d for d in documentos["projetos"]}
    candidatas = [p for p in corpus["people"] if any(n in projetos for n in p["projects"])]

    n_pares = -(-meta // perguntas_por_par)
    pares = []
    for pessoa in rng.sample(candidatas, min(n_pares, len(candidatas))):
        nome_projeto = rng.choice([n for n in pessoa["projects"] if n in projetos])
        pares.append([pessoas[pessoa["name"]], projetos[nome_projeto]])

    lotes = [sum(grupo, []) for grupo in dividir(pares, pares_por_lote)]
    return list(zip(lotes, distribuir(meta, len(lotes))))


def projetos_do_grupo(documentos: dict[str, list[dict]], grupo: dict) -> list[dict]:
    """Projetos com pelo menos um membro do grupo."""
    membros = set(grupo["membros"])
    return [p for p in documentos["projetos"] if membros.intersection(p["membros"])]


def lotes_grupo_projeto(
    documentos: dict[str, list[dict]], meta: int, rng: random.Random,
    projetos_por_lote: int = PROJETOS_POR_LOTE_GRUPO, lotes_por_grupo: int = LOTES_POR_GRUPO,
) -> list[tuple[list[dict], int]]:
    """Lotes com a página de um grupo e projetos em que participam membros desse grupo."""
    lotes = []
    for grupo in documentos["grupos"]:
        candidatos = projetos_do_grupo(documentos, grupo)
        escolhidos = rng.sample(candidatos, min(projetos_por_lote * lotes_por_grupo, len(candidatos)))
        lotes.extend([grupo, *parte] for parte in dividir(escolhidos, projetos_por_lote))
    return list(zip(lotes, distribuir(meta, len(lotes))))


INSTRUCOES = {
    "Grupos": "focus on the main research areas, associated researchers and general goals of these research groups.",
    "Pessoas": "focus only on the research interests, positions held or publications of the researchers. Cover several different people.",
    "Projetos": "focus on the goal, funding, acronym or consortium of the projects. Cover different projects.",
    "Institucional": "write general questions about the CISUC centre (e.g. history, location, governing bodies, statistics).",
    "Artigos": "focus on the main subject of each news item (e.g. event, award, thesis, publication, talk) and the people or projects involved. Cover different news items.",
    "Estrategico_PessoaProjeto": (
        "write STRATEGIC questions that cross a person with the project they work on "
        "(e.g. which FCT-funded project a given researcher takes part in; what role a researcher has in a given project). "
        "Difficulty must be 'dificil'."
    ),
    "Estrategico_GrupoProjeto": (
        "write STRATEGIC questions that cross the research group with the projects its members take part in. "
        "The first document is the group page, with the list of its members; the others are projects with at least "
        "one of those members. Express the link through the members (e.g. which project on a given topic involves "
        "researchers from a given group, and who they are; what the goal is of a project in which a given group member "
        "takes part). Always name the group and the project. Do not claim that the project belongs to the group. "
        "Difficulty must be 'dificil'."
    ),
}

TOPICO = {
    "Grupos": "Grupos",
    "Pessoas": "Pessoas",
    "Projetos": "Projetos",
    "Institucional": "Institucional",
    "Artigos": "Artigos",
    "Estrategico_PessoaProjeto": "Estrategico",
    "Estrategico_GrupoProjeto": "Estrategico",
}

UM_POR_DOCUMENTO = {"Pessoas", "Projetos"}


def construir_plano(
    corpus: dict, categorias: list[str], seed: int = SEED_PADRAO, max_lotes: int | None = None,
) -> list[dict]:
    """Lotes a gerar, por categoria, sem chamar o modelo.

    Cada categoria usa o seu próprio gerador aleatório, semeado com
    (seed, categoria): o plano de uma categoria não depende das outras.
    """
    documentos = construir_documentos(corpus)
    lideres = lideres_grupos(corpus)
    plano = []
    for categoria in categorias:
        meta = META_PERGUNTAS[categoria]
        rng = random.Random(f"{seed}:{categoria}")
        if categoria == "Grupos":
            lotes = lotes_baralhados(documentos["grupos"], meta, 2, rng)
        elif categoria == "Pessoas":
            lotes = lotes_por_documento(documentos["pessoas"], meta, 6, rng)
        elif categoria == "Projetos":
            lotes = lotes_por_documento(documentos["projetos"], meta, 6, rng)
        elif categoria == "Institucional":
            lotes = lotes_baralhados(documentos["institucional"], meta, 4, rng)
        elif categoria == "Artigos":
            lotes = lotes_baralhados(documentos["artigos"], meta, 6, rng)
        elif categoria == "Estrategico_PessoaProjeto":
            lotes = lotes_pessoa_projeto(corpus, documentos, meta, rng)
        elif categoria == "Estrategico_GrupoProjeto":
            lotes = lotes_grupo_projeto(documentos, meta, rng)
        else:
            raise ValueError(f"Categoria desconhecida: {categoria}")

        for i, (lote, qtd) in enumerate(lotes[:max_lotes]):
            plano.append({
                "categoria": categoria, "lote_id": f"{categoria}#{i}", "docs": lote, "qtd": qtd, "lideres": lideres,
            })
    return plano


# --------------------------------------------------------
# Verificação dos pares gerados
# --------------------------------------------------------

def parece_portugues(texto: str, minimo: int = 1) -> bool:
    """True quando o texto, sem citações, tem mais palavras funcionais portuguesas do que
    inglesas, e pelo menos `minimo` portuguesas."""
    palavras = PALAVRA_RE.findall(CITACAO_RE.sub(" ", texto).lower())
    pt = sum(w in PALAVRAS_PT for w in palavras)
    en = sum(w in PALAVRAS_EN for w in palavras)
    return pt > en and pt >= minimo


def verificar_par(par: dict) -> list[str]:
    """Motivos para rejeitar um par (lista vazia se for aceite)."""
    pergunta = str(par.get("question") or "").strip()
    resposta = str(par.get("ground_truth") or "").strip()
    if not pergunta or not resposta:
        return ["pergunta_ou_resposta_vazia"]

    motivos = []
    # Uma resposta curta pode ser só um nome próprio português: cada parte isolada só
    # conta quando tem palavras funcionais suficientes para ser uma frase.
    if (
        parece_portugues(f"{pergunta} {resposta}")
        or parece_portugues(pergunta, minimo=3)
        or parece_portugues(resposta, minimo=3)
    ):
        motivos.append("nao_esta_em_ingles")
    if REFERENCIA_AO_TEXTO_RE.search(pergunta) or REFERENCIA_AO_TEXTO_RE.search(resposta):
        motivos.append("referencia_ao_texto")
    if AUSENCIA_RE.search(resposta):
        motivos.append("resposta_de_ausencia")
    if MARCADOR_RE.search(pergunta):
        motivos.append("marcador_do_exemplo")
    return motivos


LIDERANCA_RE = re.compile(r"\b(?:lead(?:s|er|ing)?|led|head(?:s|ed)?|coordinat\w*|director)\b", re.IGNORECASE)
# Pergunta que afirma quem lidera ("group leader Ana Silva", "led by Ana Silva",
# "Ana Silva, who leads", "Ana Silva, the leader of"), em vez de perguntar.
NOME_PROPRIO = r"[A-ZÀ-Ý][\w'-]+\s+(?:(?:de|da|do|dos|das)\s+)?[A-ZÀ-Ý]"
LIDER_AFIRMADO_RE = re.compile(
    rf"\b(?:leader|led by|headed by|head)\s+(?:is\s+)?{NOME_PROPRIO}"
    rf"|{NOME_PROPRIO}[\w'-]*,?\s+(?:who\s+)?(?:leads|heads)\b"
    r"|,\s+(?:[^,?]*\s)?(?:leader|head) of\b"
)


def verificar_lideranca(par: dict, lideres: dict[str, dict]) -> list[str]:
    """Rejeita frases que atribuem a liderança de um grupo a alguém que não o líder oficial.

    A resposta é sempre verificada. A pergunta só é verificada quando afirma um
    líder pelo nome: "Who is the official leader of X?" não nomeia ninguém.
    """
    pergunta = str(par.get("question") or "")
    frases = re.split(r"(?<=[.!?])\s+", str(par.get("ground_truth") or ""))
    if LIDER_AFIRMADO_RE.search(pergunta):
        frases.append(pergunta)
    for frase in frases:
        if not LIDERANCA_RE.search(frase):
            continue
        for info in lideres.values():
            menciona_grupo = any(
                re.search(rf"(?<!\w){re.escape(n)}(?!\w)", frase) for n in info["nomes"]
            )
            if menciona_grupo and re.search(r"\bgroup\b|\bgrupo\b", frase, re.IGNORECASE) \
                    and info["lider"].lower() not in frase.lower() \
                    and re.search(r"\b(?:leads?|leader|heads?|led by|headed by)\b", frase, re.IGNORECASE):
                return ["lider_de_grupo_contradiz_pagina"]
    return []


PALAVRAS_VAZIAS = frozenset(
    "the a an of and in on at to for by with from is are was were what which who whose how does do did "
    "main research group cisuc".split()
)
LIMIAR_SEMELHANCA = 0.75
# Respostas com esta sobreposição de palavras afirmam os mesmos factos, mesmo
# que as perguntas estejam formuladas de forma diferente.
LIMIAR_SEMELHANCA_RESPOSTA = 0.45


def _palavras(pergunta: str) -> set[str]:
    return {w for w in re.findall(r"\w+", pergunta.lower()) if w not in PALAVRAS_VAZIAS}


def semelhante(texto: str, outros: list[str], limiar: float = LIMIAR_SEMELHANCA) -> bool:
    """True quando o texto partilha com outro pelo menos `limiar` das palavras (Jaccard)."""
    a = _palavras(texto)
    for outro in outros:
        b = _palavras(outro)
        if a and b and len(a & b) / len(a | b) >= limiar:
            return True
    return False


def nomes_do_projeto(nome: str) -> list[str]:
    """Nome completo e forma curta (antes de " - ", ":" ou " (") de um projeto, em minúsculas."""
    curto = re.split(r"\s+[-–]\s+|:|\s+\(", nome, maxsplit=1)[0].strip()
    return [n.lower() for n in {nome, curto} if len(n) >= 2]


def avisos_unicidade(par: dict, lote: list[dict]) -> list[str]:
    """Avisos para revisão (não rejeitam): pergunta por uma pessoa num projeto com outros membros.

    Não é possível decidir em código se a pista da pergunta identifica uma só
    pessoa; o aviso lista os outros membros do projeto para quem revê.
    """
    pergunta = str(par.get("question") or "")
    if not PERGUNTA_PESSOA_RE.search(pergunta):
        return []
    resposta = str(par.get("ground_truth") or "")
    texto = f"{pergunta} {resposta}".lower()

    avisos = []
    for doc in lote:
        if not doc["id"].startswith("projeto:") or len(doc["membros"]) < 2:
            continue
        if not any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", texto) for n in nomes_do_projeto(doc["nome"])):
            continue
        nomeados = [m for m in doc["membros"] if m.lower() in resposta.lower()]
        outros = [m for m in doc["membros"] if m not in nomeados]
        if nomeados and outros:
            avisos.append(f"outros membros de {doc['nome']!r}: {'; '.join(outros)}")
    return avisos


# --------------------------------------------------------
# Geração
# --------------------------------------------------------

def montar_system_prompt(categoria: str, qtd: int, rejeitados: list[dict]) -> str:
    if categoria in UM_POR_DOCUMENTO:
        quantidade = f"Write EXACTLY {qtd} questions, one per document listed (do not use the same document twice)."
    else:
        quantidade = f"Write EXACTLY {qtd} questions."

    correcao = ""
    if rejeitados:
        exemplos = "\n".join(f"- {r.get('question', '')} -> {', '.join(r['motivos'])}" for r in rejeitados[-5:])
        correcao = f"\nThese earlier questions were rejected for breaking the rules; do not repeat them:\n{exemplos}\n"

    return f"""You are a Quality Test Architect.
Using only the facts in the documents below, {INSTRUCOES[categoria]}
{quantidade}

{REGRAS_PERGUNTAS}
{correcao}
"dificuldade" is one of "facil" or "dificil". Keep "topico" exactly as shown.
Return STRICTLY JSON with this structure:
{{
    "qa_pairs": [
        {{
            "dificuldade": "facil",
            "topico": "{TOPICO[categoria]}",
            "question": "...",
            "ground_truth": "..."
        }}
    ]
}}
"""


def documentos_por_cobrir(lote: list[dict], aceites: list[dict]) -> list[dict]:
    """Documentos de um lote "uma pergunta por documento" que nenhuma pergunta aceite ainda nomeia."""
    texto = " ".join(str(p.get("question", "")) for p in aceites).lower()
    restantes = [d for d in lote if d["nome"].lower() not in texto]
    return restantes or lote


def gerar_lote(
    entrada: dict, invocar=invocar_llm, existentes: list[dict] | None = None,
    rejeitados_anteriores: list[dict] | None = None, outras_perguntas: list[str] | None = None,
    outras_respostas: list[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Gera as perguntas em falta de um lote, repetindo o pedido para as que forem rejeitadas.

    `existentes` são as perguntas já aceites deste lote (numa retoma ou depois de
    uma rejeição manual); só se pedem as que faltam para chegar a `qtd`.
    `rejeitados_anteriores` são mostrados ao modelo para não os repetir.
    `outras_perguntas`/`outras_respostas` são as do resto do ground truth: um
    par cuja pergunta ou resposta seja quase igual a uma delas é rejeitado
    como repetido.

    Devolve (novos aceites, rejeitados nesta chamada). Pode devolver menos do
    que o pedido se as tentativas se esgotarem.
    """
    categoria, lote, qtd = entrada["categoria"], entrada["docs"], entrada["qtd"]
    existentes = list(existentes or [])
    aceites: list[dict] = []
    rejeitados: list[dict] = []
    historico = list(rejeitados_anteriores or [])
    anteriores = [str(p.get("question", "")) for p in existentes + historico] + list(outras_perguntas or [])
    respostas_anteriores = [str(p.get("ground_truth", "")) for p in existentes + historico] + list(outras_respostas or [])

    for _ in range(1 + MAX_TENTATIVAS):
        faltam = qtd - len(existentes) - len(aceites)
        if faltam <= 0:
            break
        docs_prompt = (
            documentos_por_cobrir(lote, existentes + aceites) if categoria in UM_POR_DOCUMENTO else lote
        )
        resposta = invocar(montar_system_prompt(categoria, faltam, historico + rejeitados), texto_para_prompt(docs_prompt))
        for par in resposta.get("qa_pairs", []):
            if len(existentes) + len(aceites) >= qtd:
                break
            motivos = verificar_par(par) + verificar_lideranca(par, entrada.get("lideres", {}))
            pergunta = str(par.get("question") or "")
            if not motivos and (
                semelhante(pergunta, anteriores + [a["question"] for a in aceites])
                or semelhante(str(par.get("ground_truth") or ""), respostas_anteriores + [a["ground_truth"] for a in aceites],
                              LIMIAR_SEMELHANCA_RESPOSTA)
            ):
                motivos = ["pergunta_repetida"]
            if motivos:
                rejeitados.append({**par, "motivos": motivos, "lote": entrada["lote_id"]})
                continue
            par["topico"] = TOPICO[categoria]
            if TOPICO[categoria] == "Estrategico":
                par["dificuldade"] = "dificil"
            par["categoria"] = categoria
            par["lote"] = entrada["lote_id"]
            par["fontes"] = [d["id"] for d in lote]
            avisos = avisos_unicidade(par, lote)
            if avisos:
                par["avisos"] = avisos
            aceites.append(par)
    return aceites, rejeitados


def caminho_uso(output: Path) -> Path:
    return output.with_name(f"{output.stem}_uso{output.suffix}")


def ler_lotes_fechados(output: Path) -> set[str]:
    return set(_ler_json(caminho_rejeitados(output), "lotes_fechados"))


def gravar_rejeitados(output: Path, rejeitados: list[dict], fechados: set[str]) -> None:
    _gravar_json(caminho_rejeitados(output), {"rejeitados": rejeitados, "lotes_fechados": sorted(fechados)})


def caminho_rejeitados(output: Path) -> Path:
    return output.with_name(f"{output.stem}_rejeitados{output.suffix}")


def _ler_json(caminho: Path, chave: str) -> list:
    if not caminho.exists():
        return []
    with caminho.open("r", encoding="utf-8") as f:
        return json.load(f).get(chave, [])


def _gravar_json(caminho: Path, dados: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(caminho.suffix + ".tmp")
    with temporario.open("w", encoding="utf-8") as f:
        json.dump(dados, f, indent=4, ensure_ascii=False)
    temporario.replace(caminho)


def gerar(
    corpus: dict, categorias: list[str], output: Path, seed: int,
    max_lotes: int | None = None, por_execucao: int | None = None,
) -> None:
    """Gera os lotes do plano que ainda não estão completos em `output`, gravando após cada lote.

    Um lote está completo quando `output` tem `qtd` perguntas desse lote. Correr
    de novo continua onde parou e preenche lotes incompletos (por exemplo,
    depois de uma rejeição manual com --rejeitar). `por_execucao` limita quantas
    perguntas novas esta execução gera (o lote em curso termina sempre).
    """
    plano = construir_plano(corpus, categorias, seed, max_lotes)
    ordem = {e["lote_id"]: i for i, e in enumerate(plano)}
    dataset = _ler_json(output, "qa_pairs")
    rejeitados_total = _ler_json(caminho_rejeitados(output), "rejeitados")
    USO.extend(_ler_json(caminho_uso(output), "chamadas"))

    meta = {
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provedor": os.environ["QA_LLM_PROVIDER"],
        "modelo": modelo("gerar"),
        "seed": seed,
        "max_lotes": max_lotes,
        "categorias": categorias,
        "limite_caracteres": LIMITE_CARACTERES,
        "corpus_extraido_em": corpus.get("_meta", {}).get("extracted_at"),
        "corpus_git_commit": corpus.get("_meta", {}).get("git_commit"),
    }

    fechados = ler_lotes_fechados(output)
    contagem = {e["lote_id"]: sum(p["lote"] == e["lote_id"] for p in dataset) for e in plano}
    pendentes = [e for e in plano if e["lote_id"] not in fechados and contagem[e["lote_id"]] < e["qtd"]]
    total_meta = sum(contagem[e["lote_id"]] if e["lote_id"] in fechados else e["qtd"] for e in plano)
    print(f"\n--- FASE 1: GERAÇÃO DO GROUND TRUTH ({len(dataset)}/{total_meta} perguntas, "
          f"{len(pendentes)} lotes por completar) ---")

    novas = 0
    for entrada in pendentes:
        if por_execucao is not None and novas >= por_execucao:
            break
        existentes = [p for p in dataset if p["lote"] == entrada["lote_id"]]
        anteriores = [r for r in rejeitados_total if r.get("lote") == entrada["lote_id"]]
        faltam = entrada["qtd"] - len(existentes)
        print(f" -> [{entrada['lote_id']}] a pedir {faltam} QAs...")
        try:
            aceites, rejeitados = gerar_lote(
                entrada, existentes=existentes, rejeitados_anteriores=anteriores,
                outras_perguntas=[p["question"] for p in dataset if p["lote"] != entrada["lote_id"]],
                outras_respostas=[p["ground_truth"] for p in dataset if p["lote"] != entrada["lote_id"]],
            )
        except Exception as e:
            print(f"   [ERRO] Falha no lote {entrada['lote_id']}: {e}")
            continue
        if len(aceites) < faltam:
            print(f"   [AVISO] {len(aceites)}/{faltam} aceites após {MAX_TENTATIVAS} novas tentativas.")
        novas += len(aceites)
        dataset.extend(aceites)
        rejeitados_total.extend(rejeitados)
        dataset.sort(key=lambda p: ordem.get(p["lote"], len(ordem)))
        _gravar_json(output, {"_meta": meta, "qa_pairs": dataset})
        gravar_rejeitados(output, rejeitados_total, fechados)
        gravar_uso(caminho_uso(output), silencioso=True)

    com_avisos = sum(1 for p in dataset if p.get("avisos"))
    print(f"\n✅ {novas} QAs novos nesta execução; {len(dataset)}/{total_meta} no total em {output}")
    print(f"   Rejeitados pelas verificações (total): {len(rejeitados_total)} -> {caminho_rejeitados(output).name}")
    print(f"   Com avisos de unicidade (rever): {com_avisos}")
    gravar_uso(caminho_uso(output))


def rejeitar_manualmente(output: Path, indices: list[int], motivo: str) -> None:
    """Retira perguntas do ground truth e regista-as como rejeitadas, para serem regeneradas.

    A próxima execução de gerar() repõe as perguntas em falta nesses lotes,
    mostrando ao modelo as rejeitadas e o motivo.
    """
    with output.open("r", encoding="utf-8") as f:
        dados = json.load(f)
    pares = dados["qa_pairs"]
    invalidos = [i for i in indices if not 0 <= i < len(pares)]
    if invalidos:
        sys.exit(f"[ERRO] Índices fora do intervalo 0..{len(pares) - 1}: {invalidos}")
    rejeitados = _ler_json(caminho_rejeitados(output), "rejeitados")
    for i in sorted(set(indices), reverse=True):
        par = pares.pop(i)
        rejeitados.append({**par, "motivos": [f"revisao_manual: {motivo}"]})
        print(f" - retirado [{i}] {par['lote']}: {par['question'][:90]}")
    _gravar_json(output, dados)
    gravar_rejeitados(output, rejeitados, ler_lotes_fechados(output))


def fechar_lotes(output: Path, lotes: list[str]) -> None:
    """Marca lotes como completos com as perguntas que já têm.

    Para lotes cuja fonte já não dá factos novos: gerar() deixa de tentar
    repor as perguntas em falta nesses lotes.
    """
    fechados = ler_lotes_fechados(output) | set(lotes)
    gravar_rejeitados(output, _ler_json(caminho_rejeitados(output), "rejeitados"), fechados)
    print(f"Lotes fechados: {', '.join(sorted(fechados))}")


def mostrar_plano(corpus: dict, categorias: list[str], seed: int) -> None:
    """Resumo do plano, sem chamadas ao modelo."""
    plano = construir_plano(corpus, categorias, seed)
    for categoria in categorias:
        entradas = [e for e in plano if e["categoria"] == categoria]
        total = sum(e["qtd"] for e in entradas)
        print(f"{categoria}: {len(entradas)} lotes, {total} perguntas (meta {META_PERGUNTAS[categoria]})")
        for e in entradas:
            if categoria == "Estrategico_GrupoProjeto":
                print(f"   {e['lote_id']} ({e['qtd']}): " + " | ".join(d["nome"] for d in e["docs"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categorias", nargs="+", choices=list(META_PERGUNTAS), default=list(META_PERGUNTAS))
    parser.add_argument("--output", type=Path, default=None,
                        help=f"Ficheiro a escrever (padrão: {GROUND_TRUTH_FILE}; obrigatório com --categorias).")
    parser.add_argument("--corpus", type=Path, default=CORPUS_FILE)
    parser.add_argument("--seed", type=int, default=SEED_PADRAO)
    parser.add_argument("--dry-run", action="store_true", help="Mostra os lotes sem chamar o modelo.")
    parser.add_argument("--max-lotes", type=int, default=None,
                        help="Gera só os primeiros N lotes de cada categoria (pilotos).")
    parser.add_argument("--modelo", default=None,
                        help="Modelo de geração para esta execução, em vez do configurado.")
    parser.add_argument("--por-execucao", type=int, default=None,
                        help="Gera no máximo cerca de N perguntas novas e para; a próxima execução continua.")
    parser.add_argument("--rejeitar", type=int, nargs="+", default=None, metavar="INDICE",
                        help="Retira estas perguntas (índices em qa_pairs) para serem regeneradas; não chama o modelo.")
    parser.add_argument("--motivo", default="", help="Motivo da rejeição manual (com --rejeitar).")
    parser.add_argument("--fechar-lote", nargs="+", default=None, metavar="LOTE",
                        help="Dá estes lotes por completos (fonte sem factos novos); não chama o modelo.")
    args = parser.parse_args(argv)
    if args.fechar_lote is not None:
        if args.output is None:
            parser.error("--fechar-lote requer --output.")
        fechar_lotes(args.output, args.fechar_lote)
        return
    if args.rejeitar is not None:
        if args.output is None:
            parser.error("--rejeitar requer --output.")
        rejeitar_manualmente(args.output, args.rejeitar, args.motivo)
        return
    if args.modelo:
        os.environ[VARIAVEL_MODELO[os.environ.get("QA_LLM_PROVIDER", "vertex")]["gerar"]] = args.modelo

    corpus = carregar_corpus(args.corpus)
    if args.dry_run:
        mostrar_plano(corpus, args.categorias, args.seed)
        return

    parcial = set(args.categorias) != set(META_PERGUNTAS) or args.max_lotes is not None
    if parcial and args.output is None:
        parser.error("com --categorias parcial ou --max-lotes, indica --output para não substituir o ground truth completo.")
    verificar_configuracao()
    gerar(corpus, args.categorias, args.output or GROUND_TRUTH_FILE, args.seed, args.max_lotes, args.por_execucao)


if __name__ == "__main__":
    main()
