"""compare_ragas: paired comparison of Ragas results CSVs (synthetic data, no models)."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
import pandas as pd  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parents[1]
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import compare_ragas  # noqa: E402

PERGUNTAS = [f"question {i}" for i in range(40)]


def escrever(pasta: Path, faithfulness, context_recall=None, topicos=None) -> Path:
    pasta.mkdir(parents=True)
    df = pd.DataFrame({
        "user_input": PERGUNTAS,
        "context_precision_topk": [0.5] * len(PERGUNTAS),
        "context_recall": context_recall if context_recall is not None else [0.7] * len(PERGUNTAS),
        "faithfulness": faithfulness,
        "answer_relevancy": [0.6] * len(PERGUNTAS),
        "dificuldade": ["facil"] * len(PERGUNTAS),
        "topico": topicos or (["Pessoas"] * 20 + ["Grupos"] * 20),
    })
    caminho = pasta / "ragas_evaluation_results.csv"
    df.to_csv(caminho, index=False)
    return caminho


class TestCompareRagas:
    def test_a_consistent_gain_is_flagged_and_an_unchanged_metric_is_not(self, tmp_path):
        base = escrever(tmp_path / "atual", [0.50 + 0.001 * i for i in range(40)])
        melhor = escrever(tmp_path / "parcial", [0.60 + 0.001 * i for i in range(40)])
        texto = "\n".join(compare_ragas.relatorio(["atual", "parcial"], [compare_ragas.carregar(base), compare_ragas.carregar(melhor)]))
        linha = next(l for l in texto.splitlines() if l.startswith("| parcial |") and "+0.100" in l)
        assert "+0.100 [+0.100, +0.100]*" in linha          # faithfulness: +0.1 on every question, interval excludes 0
        assert "+0.000 [+0.000, +0.000] (n=40)" in linha     # an unchanged metric is not starred
        assert "### faithfulness" in texto and "Pessoas" in texto and "Grupos" in texto

    def test_nan_questions_only_leave_their_own_pair_out(self, tmp_path):
        base = escrever(tmp_path / "atual", [0.5] * 40)
        nan = [float("nan")] * 5 + [0.7] * 35
        run = escrever(tmp_path / "parcial", nan)
        texto = "\n".join(compare_ragas.relatorio(["atual", "parcial"], [compare_ragas.carregar(base), compare_ragas.carregar(run)]))
        assert "(NaN 5)" in texto and "(n=35)" in texto

    def test_run_is_named_after_its_folder(self, tmp_path):
        assert compare_ragas.nome_da_corrida(tmp_path / "separado" / "ragas_evaluation_results.csv") == "separado"

    def test_main_writes_the_report(self, tmp_path, monkeypatch):
        a = escrever(tmp_path / "atual", [0.5] * 40)
        b = escrever(tmp_path / "parcial", [0.6] * 40)
        monkeypatch.setenv("COMPARE_OUT", str(tmp_path / "out.md"))
        assert compare_ragas.main([str(a), str(b)]) == 0
        assert "Comparação Ragas" in (tmp_path / "out.md").read_text(encoding="utf-8")

    def test_needs_two_files(self):
        assert compare_ragas.main(["only-one.csv"]) == 2
