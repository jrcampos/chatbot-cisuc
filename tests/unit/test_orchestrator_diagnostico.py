"""
End-to-end test of POST /chat/diagnostico against the real orchestrator module, with the SLM,
the generator and the RAG API replaced by fakes (no network, no models).

What matters: the diagnostics endpoint runs the SAME retrieval as /chat/avaliacao, so the chunks
it reports as final are exactly (and in the same order as) the contexts evaluation sees; and
with the flag off it does not exist.
"""

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ORCHESTRATOR_DIR = REPO_ROOT / "application" / "Orchestrator"
if str(ORCHESTRATOR_DIR) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATOR_DIR))

for chave, valor in {
    "RAG_API_URL": "http://rag.invalid/query",
    "RAG_TOP_K": "4",
    "RAG_REQUEST_TIMEOUT": "5",
    "ORCH_RAG_MAX_PARALLEL": "1",
    "ORCH_DIAGNOSTICS": "true",
    "LLM_PROVIDER": "ollama",
    "LLM_TEMPERATURE": "0.5",
    "MODEL_SLM": "fake-slm",
    "MODEL_CHAT": "fake-llm",
    "OLLAMA_URL": "http://ollama.invalid",
    "CALLS_SOURCE": "off",
    "CALLS_API_URL": "http://calls.invalid/query",
    "CALLS_TOP_K": "4",
    "QU_MODE": "off",
    "QU_MODEL": "fake-slm",
    "QU_TIMEOUT_S": "3.5",
    "QU_LOG_QUERY_TEXT": "false",
    "QU_FACT_MAX_ROWS": "30",
    "QU_FACT_MAX_TOKENS": "1200",
    "QU_EVIDENCE_ENTITIES": "8",
}.items():
    os.environ.setdefault(chave, valor)

pytest.importorskip("fastapi.testclient")
import orchestrator  # noqa: E402  (builds LLM clients but never calls them here)
import rag_client  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def chunk(texto, source_file, entidade):
    return {"text": texto, "metadata": {"source_file": source_file, "Entity_Name": entidade, "type": "pessoa"}}


# What the fake RAG returns per query text: the full question and each keyword get different lists,
# with one chunk (shared) returned by both, so the merge has something to deduplicate.
SHARED = chunk("shared", "s.md", "Ana")
POR_CONSULTA = {
    "who works on XPTO?": [chunk("q1", "q1.md", "Ana"), SHARED, chunk("q2", "q2.md", "Bia"), chunk("q3", "q3.md", "Cris")],
    "Ana": [SHARED, chunk("a1", "a1.md", "Ana"), chunk("a2", "a2.md", "Ana")],
    "XPTO": [chunk("x1", "x1.md", "XPTO"), chunk("x2", "x2.md", "XPTO")],
}


class FakeResposta:
    def __init__(self, dados):
        self.dados = dados
        self.status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return self.dados


@pytest.fixture
def client(monkeypatch):
    class FakeExtrator:
        def invoke(self, _):
            return " Ana | XPTO "

    class FakeGerador:
        def invoke(self, entrada):
            return "answer using: " + entrada["context"][:20]

    def post(url, json, timeout):
        resultados = POR_CONSULTA[json["query"]]
        dados = {"results": resultados}
        if json.get("debug"):
            dados["trace"] = {"query": json["query"], "final": [f"id{i}" for i in range(len(resultados))]}
        return FakeResposta(dados)

    monkeypatch.setattr(orchestrator, "extrator_alvos", FakeExtrator())
    class FakeMensagem:
        def __init__(self, texto):
            self.content = texto
            self.usage_metadata = {"input_tokens": 1234, "output_tokens": 56}
            self.response_metadata = {"done_reason": "stop"}

    class FakeGeradorComUso:
        def invoke(self, entrada):
            return FakeMensagem("answer using: " + entrada["context"][:20])

    monkeypatch.setattr(orchestrator, "gerador_resposta", FakeGerador())
    monkeypatch.setattr(orchestrator, "gerador_com_uso", FakeGeradorComUso())
    monkeypatch.setattr(rag_client.requests, "post", post)
    monkeypatch.setattr(rag_client, "MAX_PARALLEL", 1)
    monkeypatch.setattr(orchestrator, "DIAGNOSTICS", True)
    return TestClient(orchestrator.app)


PERGUNTA = "who works on XPTO?"


class TestChatDiagnostico:
    def test_final_chunks_equal_what_evaluation_sees(self, client):
        avaliacao = client.post("/chat/avaliacao", json={"pergunta": PERGUNTA}).json()
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA}).json()

        assert [c["texto"] for c in diag["intercalacao"]["ordem"]] == [t[:240] for t in avaliacao["contexts"]]
        assert diag["alvos"] == avaliacao["alvos"] == ["Ana", "XPTO"]

    def test_records_the_stages(self, client):
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA}).json()

        assert diag["saida_slm"] == "Ana | XPTO"
        assert [c["query"] for c in diag["consultas"]] == [PERGUNTA, "Ana", "XPTO"]
        assert [c["origem"] for c in diag["consultas"]] == ["pergunta", "alvo", "alvo"]
        assert diag["consultas"][1]["trace"]["query"] == "Ana"  # each query carries its own RAG trace
        assert diag["config"]["top_k"] == orchestrator.TOP_K
        assert diag["recusa"] is False and diag["resposta"].startswith("answer using")
        assert set(diag["tempos_s"]) == {"extracao", "recuperacao", "geracao", "total"}

    def test_reports_what_the_merge_left_out(self, client):
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA}).json()

        ordem, perdidos = diag["intercalacao"]["ordem"], diag["intercalacao"]["perdidos"]
        assert len(ordem) == orchestrator.TOP_K  # cut to TOP_K
        # the shared chunk shows both queries that returned it
        compartilhado = next(c for c in ordem if c["texto"] == "shared")
        assert {o["consulta"] for o in compartilhado["origem"]} >= {0, 1}
        assert perdidos, "with 9 distinct chunks and TOP_K=4 something must be left out"
        assert all(p["id"] not in {c["id"] for c in ordem} for p in perdidos)

    def test_gerar_false_stops_after_retrieval(self, client):
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA, "gerar": False}).json()

        assert diag["resposta"] is None and diag["recusa"] is None
        assert diag["tempos_s"]["geracao"] is None
        assert diag["intercalacao"]["ordem"]

    def test_disabled_flag_answers_404(self, client, monkeypatch):
        monkeypatch.setattr(orchestrator, "DIAGNOSTICS", False)
        assert client.post("/chat/diagnostico", json={"pergunta": PERGUNTA}).status_code == 404

    def test_normal_endpoint_never_asks_the_rag_for_a_trace(self, client, monkeypatch):
        pedidos = []
        original = rag_client.requests.post

        def espiar(url, json, timeout):
            pedidos.append(dict(json))
            return original(url, json=json, timeout=timeout)

        monkeypatch.setattr(rag_client.requests, "post", espiar)
        client.post("/chat/avaliacao", json={"pergunta": PERGUNTA})

        assert pedidos and all("debug" not in p for p in pedidos)


class TestPromptEUsoDeTokens:
    def test_context_is_a_plain_join_of_the_chunks(self):
        contexto = orchestrator.build_context([chunk("t1", "a.md", "Ana"), chunk("t2", "b.md", "XPTO")], [],
                                              (orchestrator.CISUC,))
        assert contexto == "### CISUC knowledge base\n\nt1\n\nt2"

    def test_prompt_allows_a_partial_answer_and_keeps_the_refusal_for_empty_context(self):
        prompt = orchestrator.system_prompt
        assert prompt.count("{context}") == 1
        assert "only part of the question" in prompt  # may state what the context holds and what it does not specify
        assert "I'm sorry, but I don't have that information in my current database." in prompt

    def test_diagnostics_records_token_usage(self, client):
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA}).json()
        assert diag["uso_llm"] == {"prompt_tokens": 1234, "resposta_tokens": 56, "motivo_fim": "stop"}

    def test_gerar_false_has_no_token_usage(self, client):
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA, "gerar": False}).json()
        assert diag["uso_llm"] is None


def test_qu_searches_keep_the_keywords_and_alternate_them_with_the_plan():
    from query_understanding.structured import SubQuery
    planeadas = [SubQuery("q", {"entity_id": "person:1"}, 3), SubQuery("q", {"entity_id": "person:2"}, 3),
                 SubQuery("q", None, 4)]
    consultas = orchestrator._consultas_qu("q", planeadas, ["Ana", "XPTO", "Ana"])
    assert [(tipo, sq.text, sq.where) for tipo, sq in consultas] == [
        ("pergunta", "q", None),
        ("keyword", "Ana", None), ("filtered", "q", {"entity_id": "person:1"}),
        ("keyword", "XPTO", None), ("filtered", "q", {"entity_id": "person:2"}),
    ]


def test_a_keyword_copied_from_the_extraction_prompt_is_recognised():
    assert orchestrator._copiada_do_prompt("João Silva")
    assert orchestrator._copiada_do_prompt("Projeto XPTO")
    assert not orchestrator._copiada_do_prompt("health informatics")
    assert not orchestrator._copiada_do_prompt("Nuno Laranjeiro")
    assert not orchestrator._copiada_do_prompt("")


def test_best_score_per_entity_skips_results_without_a_score():
    resultados = [{"metadata": {"entity_id": "project:1"}, "score": 1.5},
                  {"metadata": {"entity_id": "project:1"}, "score": 3.0},
                  {"metadata": {"entity_id": "project:2"}, "score": -2.0},
                  {"metadata": {"entity_id": "project:3"}},
                  {"metadata": {}, "score": 9.0}]
    assert orchestrator._melhor_por_entidade(resultados) == {"project:1": 3.0, "project:2": -2.0}
