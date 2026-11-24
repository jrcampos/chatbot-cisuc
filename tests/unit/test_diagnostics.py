"""
Unit tests for application/Orchestrator/diagnostics.py (per-stage record of one question).
The module is pure, so nothing here builds an LLM client or touches the network.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ORCHESTRATOR_DIR = REPO_ROOT / "application" / "Orchestrator"
if str(ORCHESTRATOR_DIR) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATOR_DIR))

import diagnostics


def chunk(texto, source_file="a.md", entidade="", tipo="", secao="", item=""):
    return {
        "text": texto,
        "metadata": {
            "source_file": source_file,
            "Entity_Name": entidade,
            "type": tipo,
            "Section": secao,
            "Item_Name": item,
        },
    }


class TestRecusa:
    def test_detects_the_refusal_sentence(self):
        assert diagnostics.e_recusa("I'm sorry, but I don't have that information in my current database.")

    def test_is_case_and_apostrophe_insensitive(self):
        assert diagnostics.e_recusa("Sorry, I DON’T HAVE THAT INFORMATION IN MY CURRENT DATABASE")

    def test_normal_answer_is_not_a_refusal(self):
        assert diagnostics.e_recusa("Ana Silva works on project XPTO.") is False

    def test_no_answer_is_none(self):
        assert diagnostics.e_recusa(None) is None


class TestReferencia:
    def test_exposes_the_entity_fields_and_a_stable_id(self):
        ref = diagnostics.referencia(chunk("texto", "p/ana.md", "Ana Silva", "pessoa", "Projects", "XPTO"))
        assert ref == {
            "id": diagnostics.id_chunk("p/ana.md", "texto"),
            "source_file": "p/ana.md",
            "entidade": "Ana Silva",
            "tipo": "pessoa",
            "secao": "Projects",
            "item": "XPTO",
        }

    def test_same_text_in_another_file_is_another_chunk(self):
        assert diagnostics.id_chunk("a.md", "x") != diagnostics.id_chunk("b.md", "x")

    def test_missing_metadata_does_not_break(self):
        assert diagnostics.referencia({"text": "t"})["entidade"] == ""


class TestIntercalacao:
    def test_origin_of_every_final_chunk_and_the_ones_left_out(self):
        a, b, c, d = chunk("A"), chunk("B"), chunk("C"), chunk("D")
        listas = [[a, b, c], [b, d]]  # query 0 = full question, query 1 = a keyword
        finais = [a, b, d]            # C was cut by the merge

        r = diagnostics.montar_intercalacao(listas, finais)

        assert [x["texto"] for x in r["ordem"]] == ["A", "B", "D"]
        assert [x["pos"] for x in r["ordem"]] == [1, 2, 3]
        por_texto = {x["texto"]: x for x in r["ordem"]}
        assert por_texto["B"]["origem"] == [{"consulta": 0, "rank": 2}, {"consulta": 1, "rank": 1}]
        assert por_texto["D"]["origem"] == [{"consulta": 1, "rank": 2}]
        assert [x["id"] for x in r["perdidos"]] == [diagnostics.id_chunk("a.md", "C")]
        assert r["perdidos"][0]["origem"] == [{"consulta": 0, "rank": 3}]

    def test_nothing_lost_when_every_chunk_made_it(self):
        a = chunk("A")
        assert diagnostics.montar_intercalacao([[a]], [a])["perdidos"] == []


class TestDiagnostico:
    def test_full_record(self):
        a = chunk("A", entidade="Ana")
        coleta = {
            "saida_slm": "Ana | XPTO",
            "alvos": ["Ana", "XPTO"],
            "consultas": ["question?", "Ana", "XPTO"],
            "tracos": [{"final": ["x"]}, {"final": []}, {"final": []}],
            "resultados": [[a], [], []],
            "extracao_s": 1.23456,
            "recuperacao_s": 2.0,
        }

        r = diagnostics.montar_diagnostico("question?", coleta, [a], "I don't have that information in my current database", 3.0, 7.0, {"top_k": 15})

        assert [c["origem"] for c in r["consultas"]] == ["pergunta", "alvo", "alvo"]
        assert r["consultas"][0]["trace"] == {"final": ["x"]}
        assert r["alvos"] == ["Ana", "XPTO"] and r["saida_slm"] == "Ana | XPTO"
        assert r["recusa"] is True
        assert r["tempos_s"] == {"extracao": 1.235, "recuperacao": 2.0, "geracao": 3.0, "total": 7.0}
        assert r["config"] == {"top_k": 15}

    def test_without_generation_there_is_no_answer_or_refusal_flag(self):
        coleta = {"saida_slm": "", "alvos": [], "consultas": ["q"], "tracos": [{}], "resultados": [[]],
                  "extracao_s": 0.0, "recuperacao_s": 0.0}
        r = diagnostics.montar_diagnostico("q", coleta, [], None, None, 1.0, {})
        assert r["resposta"] is None and r["recusa"] is None and r["tempos_s"]["geracao"] is None
