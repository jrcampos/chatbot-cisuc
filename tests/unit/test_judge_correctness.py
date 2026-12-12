"""tests/judge_correctness.py: cache and paired summary, with a scripted judge (no model, no network)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import judge_correctness as jc  # noqa: E402


def registo(q, resposta):
    return {"user_input": q, "reference": "ref", "response": resposta, "topico": "A"}


def test_credentials_in_the_url_become_a_header():
    url, cabecalhos = jc.destino("http://user:p%40ss@10.0.0.1:80/")
    assert url == "http://10.0.0.1:80/api/chat"
    assert cabecalhos["Authorization"] == "Basic dXNlcjpwQHNz"          # user:p@ss
    assert jc.destino("http://localhost:11434") == ("http://localhost:11434/api/chat",
                                                    {"Content-Type": "application/json"})


def test_a_generation_dataset_is_read_like_the_csv_and_failed_requests_are_left_out(tmp_path):
    ficheiro = tmp_path / "ragas_test_dataset.json"
    ficheiro.write_text(json.dumps([
        {"question": "q1", "answer": "a", "ground_truth": "r", "topico": "A", "erro": None},
        {"question": "q2", "answer": "", "ground_truth": "r", "topico": "A", "erro": "timeout"}]), encoding="utf-8")
    assert jc.ler(ficheiro) == [{"user_input": "q1", "reference": "r", "response": "a", "topico": "A"}]


def test_one_run_alone_is_judged_and_a_cache_of_another_model_or_provider_is_refused(tmp_path, monkeypatch):
    corrida = tmp_path / "novo"
    corrida.mkdir()
    (corrida / "d.json").write_text(json.dumps(
        [{"question": "q1", "answer": "a", "ground_truth": "r", "topico": "A", "erro": None}]), encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("MODEL_EVALUATOR", "juiz-1")
    monkeypatch.setattr(jc, "julgar", lambda *_: {"veredito": "certa", "motivo": ""})
    argv = ["--out", str(tmp_path / "out"), str(corrida / "d.json")]
    assert jc.main(argv) == 0
    texto = (tmp_path / "out" / "correctness.md").read_text(encoding="utf-8")
    assert "| TODAS | 1 / 0 / 0 |" in texto and "McNemar" not in texto
    monkeypatch.setenv("MODEL_EVALUATOR", "juiz-2")
    with pytest.raises(SystemExit, match="another judge model"):
        jc.main(argv)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(SystemExit, match="Ollama"):
        jc.main(argv)


def test_identical_answers_are_judged_once_and_the_pairs_are_counted():
    pedidos = []

    def juiz(pergunta, referencia, resposta):
        pedidos.append(resposta)
        return {"veredito": resposta, "motivo": ""}

    corridas = {"antigo": [registo("q1", "certa"), registo("q2", "errada")],
                "novo": [registo("q1", "certa"), registo("q2", "certa")]}
    linhas = jc.avaliar(corridas, juiz, {})
    assert pedidos == ["certa", "errada", "certa"]          # q1 has the same answer in both runs
    texto = jc.resumir(linhas)
    assert "| TODAS | 1 / 0 / 1 | 2 / 0 / 0 |" in texto
    assert "| novo | TODAS | 0 | 1 | 1.000 |" in texto


def test_new_instructions_do_not_reuse_old_verdicts(monkeypatch):
    cache, pedidos = {}, []

    def juiz(*_):
        pedidos.append(1)
        return {"veredito": "certa", "motivo": ""}

    corridas = {"a": [registo("q1", "x")]}
    jc.avaliar(corridas, juiz, cache)
    monkeypatch.setattr(jc, "INSTRUCOES", "other rules")
    jc.avaliar(corridas, juiz, cache)
    assert len(pedidos) == 2
