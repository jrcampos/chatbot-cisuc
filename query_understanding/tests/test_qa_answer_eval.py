"""End-to-end run of the 508-question A/B harness against the Ollama stub, with a
fake retriever (no Docker, no server): proves every phase, the caching/resume,
the blind export and that no credential reaches any output file."""
import json
from types import SimpleNamespace

import pytest

from query_understanding.embed import HashEmbedder
from query_understanding.ollama_stub import make_server, serve_in_thread
from query_understanding.scripts import qa_answer_eval as qa
from query_understanding.scripts.common import PKG

# the harness links entities against the generated gazetteer (query_understanding/data/, not versioned)
pytestmark = pytest.mark.skipif(not (PKG / "data" / "inventory.json").exists(),
                                reason="needs data/inventory.json (python3 -m query_understanding.scripts.build_inventory)")

TEXTS = ["Marco Vieira coordena o projeto SAPRA financiado pela FCT desde 2019.",
         "O grupo IS foca-se em sistemas de informação e transformação digital.",
         "O CISUC foi fundado em 1991 na Universidade de Coimbra."]


class FakeRetriever:
    def __init__(self, port):
        self.corpus = SimpleNamespace(ids=["c0", "c1", "c2"], texts=TEXTS, keys=TEXTS)
        self.emb = HashEmbedder()

    def prod_path(self, s):
        return [0, 2] if "Vieira" in s else [2]

    def plan_path(self, plan, cfg):
        return [0, 1]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    srv = make_server(["llama3.1:8b", "gemma4:31b", "qwen2.5:14b"], user="u", password="Pw-9z")
    serve_in_thread(srv)
    monkeypatch.setenv("OLLAMA_URL", f"http://u:Pw-9z@127.0.0.1:{srv.server_address[1]}")
    qa_path = tmp_path / "qa.json"
    qa_path.write_text(json.dumps({"qa_pairs": [
        {"question": "Quem coordena o projeto SAPRA?", "ground_truth": "O SAPRA é coordenado por Marco Vieira e financiado pela FCT.",
         "topico": "Projetos", "dificuldade": "facil"},
        {"question": "Qual é o foco do grupo IS?", "ground_truth": "O grupo IS foca-se em sistemas de informação.",
         "topico": "Grupos", "dificuldade": "facil"},
        {"question": "Quando foi fundado o CISUC?", "ground_truth": "O CISUC foi fundado em 1991.",
         "topico": "Institucional", "dificuldade": "facil"}]}))
    monkeypatch.setattr(qa, "QA_PATH", qa_path)
    monkeypatch.setattr(qa, "OUT", tmp_path / "out")
    monkeypatch.setattr(qa, "RealRetriever", FakeRetriever)
    yield tmp_path
    srv.shutdown()


def test_all_phases_offline_with_stub(env):
    assert qa.main(["--phase", "all", "--workers", "2"]) == 0
    out = env / "out"
    rep = json.loads((out / "report.json").read_text())
    assert rep["n_both_answered"] == 3
    assert "bootstrap_cov_B_minus_A" in rep["overall"] and rep["judge"]["n_paired"] >= 1
    assert (out / "blind_grading_30.md").exists() and (out / "blind_grading_30.KEY.json").exists()
    blob = "".join(p.read_text() for p in out.iterdir())
    assert "Pw-9z" not in blob and "u:Pw" not in blob
    # resume: a second run re-uses the cache and does not duplicate rows
    n = len((out / "answers.jsonl").read_text().splitlines())
    assert qa.main(["--phase", "all"]) == 0
    assert len((out / "answers.jsonl").read_text().splitlines()) == n


def test_refuses_more_than_two_concurrent(env):
    assert qa.main(["--phase", "plan", "--workers", "3"]) == 3


def test_unreachable_server_keeps_cache(env, monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://u:Pw-9z@127.0.0.1:9")
    assert qa.main(["--phase", "plan"]) == 0
    assert qa.main(["--phase", "rewrite"]) == 2
    assert (env / "out" / "plan.jsonl").exists()
