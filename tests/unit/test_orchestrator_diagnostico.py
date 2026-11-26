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
    "ORCH_MAX_CHUNKS_PER_ENTITY": "0",
    "ORCH_PROMPT_VARIANT": "atual",
    "LLM_PROVIDER": "ollama",
    "LLM_TEMPERATURE": "0.5",
    "MODEL_SLM": "fake-slm",
    "MODEL_CHAT": "fake-llm",
    "OLLAMA_URL": "http://ollama.invalid",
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


class TestVariantesDePrompt:
    """ORCH_PROMPT_VARIANT: atual keeps the original prompt and layout; the others change only the prompt / layout."""

    DOCS = [chunk("t1", "a.md", "Ana"), chunk("t2", "b.md", "XPTO")]

    def test_atual_keeps_the_plain_join(self, monkeypatch):
        monkeypatch.setattr(orchestrator, "PROMPT_VARIANT", "atual")
        assert orchestrator.formatar_contexto(self.DOCS) == "t1\n\nt2"

    def test_separado_numbers_and_labels_the_passages(self, monkeypatch):
        monkeypatch.setattr(orchestrator, "PROMPT_VARIANT", "separado")
        assert orchestrator.formatar_contexto(self.DOCS) == "[Passage 1: pessoa | Ana]\nt1\n\n---\n\n[Passage 2: pessoa | XPTO]\nt2"

    def test_parcial_does_not_change_the_layout(self, monkeypatch):
        monkeypatch.setattr(orchestrator, "PROMPT_VARIANT", "parcial")
        assert orchestrator.formatar_contexto(self.DOCS) == "t1\n\nt2"

    def test_prompts_differ_only_where_intended(self):
        atual, parcial, separado = (orchestrator.SYSTEM_PROMPTS[v] for v in ("atual", "parcial", "separado"))
        assert all(p.count("{context}") == 1 for p in (atual, parcial, separado))
        assert "only part of the question" in parcial and "only part of the question" not in atual
        assert "numbered passages" in separado and "numbered passages" not in parcial
        assert "I'm sorry, but I don't have that information in my current database." in atual  # the refusal sentence stays in all
        assert all("I'm sorry, but I don't have that information in my current database." in p for p in (parcial, separado))

    def test_diagnostics_records_variant_and_token_usage(self, client):
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA}).json()
        assert diag["config"]["variante_prompt"] == orchestrator.PROMPT_VARIANT
        assert diag["uso_llm"] == {"prompt_tokens": 1234, "resposta_tokens": 56, "motivo_fim": "stop"}

    def test_gerar_false_has_no_token_usage(self, client):
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA, "gerar": False}).json()
        assert diag["uso_llm"] is None

    def test_unknown_variant_stops_start_up(self, monkeypatch):
        import importlib
        monkeypatch.setenv("ORCH_PROMPT_VARIANT", "xyz")
        with pytest.raises(ValueError, match="ORCH_PROMPT_VARIANT"):
            importlib.reload(orchestrator)
        monkeypatch.setenv("ORCH_PROMPT_VARIANT", "atual")
        importlib.reload(orchestrator)


class TestLimitePorEntidade:
    """ORCH_MAX_CHUNKS_PER_ENTITY: 0 keeps the original merge; N puts at most N chunks per entity first."""

    def textos(self, client):
        return client.post("/chat/avaliacao", json={"pergunta": PERGUNTA}).json()["contexts"]

    def test_off_keeps_the_original_merge(self, client, monkeypatch):
        monkeypatch.setattr(orchestrator, "MAX_CHUNKS_PER_ENTITY", 0)
        assert self.textos(client) == ["q1", "shared", "x1", "q2"]

    def test_on_gives_the_slots_to_other_entities_before_a_second_chunk_of_the_same_one(self, client, monkeypatch):
        monkeypatch.setattr(orchestrator, "MAX_CHUNKS_PER_ENTITY", 1)
        # Ana had q1, shared, a1, a2 in the merge order; now only q1 comes before Bia / Cris / XPTO
        assert self.textos(client) == ["q1", "x1", "q2", "q3"]

    def test_diagnostics_endpoint_follows_the_same_rule(self, client, monkeypatch):
        monkeypatch.setattr(orchestrator, "MAX_CHUNKS_PER_ENTITY", 1)
        avaliacao = self.textos(client)
        diag = client.post("/chat/diagnostico", json={"pergunta": PERGUNTA}).json()
        assert [c["texto"] for c in diag["intercalacao"]["ordem"]] == avaliacao
        assert diag["config"]["max_chunks_por_entidade"] == 1

    def test_limit_only_reorders_when_entities_are_missing_it_still_fills_the_slots(self):
        docs = [chunk(t, "f.md", "Ana") for t in ("a", "b", "c")] + [chunk("z", "g.md", "Zé")]
        assert [d["text"] for d in orchestrator.limitar_por_entidade(docs, 1, 3)] == ["a", "z", "b"]
        assert [d["text"] for d in orchestrator.limitar_por_entidade(docs, 9, 4)] == ["a", "b", "c", "z"]

    def test_entity_key(self):
        pessoa = {"text": "t", "metadata": {"source_file": "enriched_api-users.md", "Entity_Name": "João  Silva", "type": "researcher_profile"}}
        outra = {"text": "t", "metadata": {"source_file": "enriched_api-users.md", "Entity_Name": "joao silva", "type": "researcher_profile"}}
        grupo = {"text": "t", "metadata": {"source_file": "p/enriched_sse.md", "Entity_Name": "Overview", "type": "research_group"}}
        com_cabecalho = {"text": "[About: Ana Silva | x] ...", "metadata": {"source_file": "f.md", "type": "x"}}
        assert orchestrator.chave_entidade(pessoa) == orchestrator.chave_entidade(outra) == "joao silva"
        assert orchestrator.chave_entidade(grupo) == "p/enriched_sse.md"
        assert orchestrator.chave_entidade(com_cabecalho) == "ana silva"
