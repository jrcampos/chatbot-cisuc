"""tests/diagnostics/eval_planner.py: the pure parts (records, summary, paired comparison, dev sample)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "diagnostics"))
import eval_planner as ep  # noqa: E402
import gold  # noqa: E402
from query_understanding.planner import plan_failure  # noqa: E402
from query_understanding.structured import ClauseResult, StructuredPlan  # noqa: E402


@pytest.fixture
def ouro(tmp_path):
    corpus = {"people": [{"name": "Henrique Madeira"}], "projects": [{"name": "Health Mining"}], "groups": [{"id": "sse"}]}
    caminho = tmp_path / "corpus.json"
    caminho.write_text(json.dumps(corpus), encoding="utf-8")
    entidades = gold.carregar_entidades(caminho)
    return entidades, {(e.tipo, e.nome): e for e in entidades}


class QU:
    """A scripted QU: the plan to return (None = the planner failed) and the clauses its compilation gives."""

    def __init__(self, plano, clausulas=()):
        self.plano, self.clausulas = plano, list(clausulas)

    def plan(self, pergunta):
        if self.plano is None:
            plan_failure.set("timeout")
        return self.plano

    def direct_answer(self, plano):
        return "canned" if plano["intent"] in ep.DIRETAS else None

    def compile(self, plano, calls_enabled):
        return StructuredPlan(self.clausulas)


def plano(intent="fact_lookup", entidades=()):
    return {"intent": intent, "operation": "lookup", "entities": [{"id": i, "type": i.split(":")[0], "name": n}
                                                                  for i, n in entidades],
            "extractor": {"mode": "llm", "latency_ms": 900.0}}


def item(pergunta, resposta=""):
    return {"question": pergunta, "ground_truth": resposta, "topico": "Pessoas", "dificuldade": "facil"}


def test_a_linked_gold_entity_is_counted(ouro):
    entidades, por_chave = ouro
    qu = QU(plano(entidades=[("person:2", "Henrique Madeira")]), [ClauseResult(mode="entity")])
    r = ep.avaliar(item("Quem é o Henrique Madeira?"), qu, por_chave, entidades)
    assert (r["caminho"], r["ouro"], r["ouro_ligado"], r["ligadas_certas"], r["modo_errado"]) == ("qu", 1, 1, 1, False)


def test_a_wrong_link_is_not_counted(ouro):
    entidades, por_chave = ouro
    qu = QU(plano(entidades=[("person:99", "Outra Pessoa")]), [ClauseResult(mode="entity")])
    r = ep.avaliar(item("Quem é o Henrique Madeira?"), qu, por_chave, entidades)
    assert (r["ouro"], r["ouro_ligado"], r["ligadas_certas"]) == (1, 0, 0)


def test_one_named_entity_compiled_to_a_set_of_its_type_is_the_wrong_mode(ouro):
    entidades, por_chave = ouro
    qu = QU(plano(entidades=[("project:20", "Health Mining")]), [ClauseResult(mode="set", target="project")])
    assert ep.avaliar(item("What was the objective of the Health Mining project?"), qu, por_chave, entidades)["modo_errado"]
    outro_tipo = QU(plano(entidades=[("person:2", "Henrique Madeira")]), [ClauseResult(mode="set", target="project")])
    assert not ep.avaliar(item("Which projects has Henrique Madeira?"), outro_tipo, por_chave, entidades)["modo_errado"]


def test_a_group_question_that_also_lists_another_type_is_not_the_wrong_mode(ouro):
    entidades, por_chave = ouro
    clausulas = [ClauseResult(mode="set", target="group"), ClauseResult(mode="set", target="project")]
    qu = QU(plano(entidades=[("group:sse", "Software and Systems Engineering")]), clausulas)
    assert not ep.avaliar(item("Which SSE group projects are European?"), qu, por_chave, entidades)["modo_errado"]


def test_direct_and_fallback_records(ouro):
    entidades, por_chave = ouro
    direta = ep.avaliar(item("hello"), QU(plano("clarification")), por_chave, entidades)
    assert (direta["caminho"], direta["motivo"], direta["clausulas"]) == ("direta", "clarification", [])
    base = ep.avaliar(item("hello"), QU(None), por_chave, entidades)
    assert (base["caminho"], base["motivo"]) == ("base", "timeout")


def test_the_development_sample_is_stratified_fixed_and_small():
    qa = [{"topico": "A"}] * 60 + [{"topico": "B"}] * 40
    dev = ep.amostra_desenvolvimento(qa, 10)
    assert dev == ep.amostra_desenvolvimento(qa, 10) and len(dev) == 10
    assert sum(i < 60 for i in dev) == 6 and sum(i >= 60 for i in dev) == 4


def rec(pergunta, caminho="qu", modo_errado=False, ouro=1, ligado=1, topico="Pessoas"):
    return {"question": pergunta, "topico": topico, "caminho": caminho, "motivo": "timeout" if caminho == "base" else "",
            "entidades": [["person:1", "person", "x"]], "modo_errado": modo_errado, "ouro": ouro, "ouro_ligado": ligado,
            "ligadas_certas": ligado, "extractor": {"latency_ms": 1000.0}}


def test_the_summary_counts_each_group():
    texto = "\n".join(ep.resumir([rec("q1"), rec("q2", caminho="base"), rec("q3", caminho="direta", topico="Artigos")]))
    assert "| TODAS | 3 | 33.3% (1/3) | 33.3% (1/3) |" in texto
    assert "| Artigos | 1 |" in texto and "timeout 1" in texto


def test_the_comparison_counts_questions_that_got_worse_and_better():
    base = [rec(f"q{i}", modo_errado=i < 6) for i in range(10)]
    nova = [rec(f"q{i}", modo_errado=False) for i in range(10)]
    texto = "\n".join(ep.comparar("base", base, "nova", nova))
    assert "| modo errado | 6 | 0 | 0 | 6 | 0.031 |" in texto


def test_split_writes_the_dev_and_the_test_ground_truth_without_overlap(tmp_path):
    qa = [{"question": f"q{i}", "topico": "A" if i < 60 else "B"} for i in range(100)]
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"origem": "x", "qa_pairs": qa}), encoding="utf-8")
    saidas = {}
    for split in ("dev", "test"):
        out = tmp_path / split / "gt.json"
        assert ep.main(["split", "--out", str(out), "--ground-truth", str(gt), "--split", split, "--dev-size", "10"]) == 0
        saidas[split] = json.loads(out.read_text(encoding="utf-8"))
    assert saidas["dev"]["origem"] == "x" and len(saidas["dev"]["qa_pairs"]) == 10 and len(saidas["test"]["qa_pairs"]) == 90
    dev, test = ({q["question"] for q in saidas[s]["qa_pairs"]} for s in ("dev", "test"))
    assert not dev & test and len(dev | test) == 100
