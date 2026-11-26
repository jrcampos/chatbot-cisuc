"""
Unit tests for tests/diagnostics/ (gold entities, trace collection helpers, per-stage analysis).
Everything is synthetic: an invented corpus and a hand-made trace whose answer is known in advance.
"""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTICS_DIR = REPO_ROOT / "tests" / "diagnostics"
if str(DIAGNOSTICS_DIR) not in sys.path:
    sys.path.insert(0, str(DIAGNOSTICS_DIR))

import analyze_traces
import collect_traces
import gold
import replay_merge
import compare_runs

CORPUS = {
    "people": [
        {"name": "Ana Silva", "text": "", "projects": []},
        {"name": "Bruno Costa", "text": "", "projects": []},
        {"name": "Inês Cardoso", "text": "", "projects": []},
    ],
    "projects": [
        {"name": "SRS: Semantic Reuse System", "text": ""},
        {"name": "REUSE", "text": ""},
        {"name": "5G - Components and Services (5G - Componentes e Serviços)", "text": ""},
    ],
    "groups": [{"id": "sse", "text": ""}, {"id": "is", "text": ""}],
}


@pytest.fixture
def corpus_path(tmp_path):
    caminho = tmp_path / "corpus.json"
    caminho.write_text(json.dumps(CORPUS), encoding="utf-8")
    return caminho


@pytest.fixture
def entidades(corpus_path):
    return gold.carregar_entidades(corpus_path)


def nomes(achadas):
    return {(g["nome"], g["onde"]) for g in achadas}


class TestOuro:
    def test_names_in_question_and_in_the_reference_answer(self, entidades):
        item = {"question": "Which project links Ana Silva to a knowledge reuse platform?",
                "ground_truth": 'It is "SRS: Semantic Reuse System"; Bruno Costa also works there.'}
        assert nomes(gold.ouro(item, entidades)) == {
            ("Ana Silva", "pergunta"), ("SRS: Semantic Reuse System", "resposta"), ("Bruno Costa", "resposta")}

    def test_single_word_project_needs_its_own_capitalisation(self, entidades):
        # "reuse" in running text is not the project REUSE; the project written as such is
        generico = {"question": "Is there a knowledge reuse platform?", "ground_truth": "Yes, a reuse system."}
        assert gold.ouro(generico, entidades) == []
        assert ("REUSE", "pergunta") in nomes(gold.ouro({"question": "Who works on REUSE?", "ground_truth": ""}, entidades))

    def test_accents_and_case_do_not_matter_for_full_names(self, entidades):
        item = {"question": "What does ines cardoso research?", "ground_truth": ""}
        assert ("Inês Cardoso", "pergunta") in nomes(gold.ouro(item, entidades))

    def test_project_is_also_known_by_its_prefix(self, entidades):
        item = {"question": "Who works on SRS?", "ground_truth": ""}
        assert ("SRS: Semantic Reuse System", "pergunta") in nomes(gold.ouro(item, entidades))

    def test_one_word_names_shorter_than_three_characters_are_ignored(self, entidades):
        # "5G" alone would match any sentence about 5G networks
        assert gold.ouro({"question": "Who works on 5G?", "ground_truth": ""}, entidades) == []

    def test_group_acronym_rules(self, entidades):
        assert ("Software and Systems Engineering", "pergunta") in nomes(gold.ouro({"question": "Projects of the SSE group?", "ground_truth": ""}, entidades))
        assert ("Information Systems", "pergunta") in nomes(gold.ouro({"question": "Who is in the IS group?", "ground_truth": ""}, entidades))
        # a bare 2-letter acronym is noise
        assert gold.ouro({"question": "Is this IS enough?", "ground_truth": ""}, entidades) == []


class TestGrupoPeloFicheiro:
    """A group's chunks have Entity_Name = the "##" section ("Associated Researchers"), never the group:
    the smoke test on the real stack showed it. Only the file identifies them."""

    def grupo(self, entidades, nome):
        return next(e for e in entidades if e.tipo == "grupo" and e.nome == nome)

    def ref(self, source_file, entidade="Associated Researchers"):
        return {"id": "x", "source_file": source_file, "entidade": entidade, "tipo": "research_group",
                "secao": "", "item": "", "texto": "[Context: Research Group | About: Associated Researchers]"}

    def test_chunk_of_the_groups_file_is_about_the_group(self, entidades):
        sse = self.grupo(entidades, "Software and Systems Engineering")
        assert sse.e_o_chunk(self.ref("enriched_sse.md"))
        assert sse.e_o_chunk(self.ref("data/groups/enriched_sse.md", entidade="Original Content"))

    def test_chunk_of_another_groups_file_is_not(self, entidades):
        sse = self.grupo(entidades, "Software and Systems Engineering")
        assert not sse.e_o_chunk(self.ref("enriched_is.md"))
        assert not sse.e_o_chunk(self.ref("enriched_ssex.md"))

    def test_people_and_projects_are_still_matched_by_name(self, entidades):
        ana = next(e for e in entidades if e.nome == "Ana Silva")
        assert not ana.e_o_chunk(self.ref("enriched_sse.md"))
        assert ana.e_o_chunk({**self.ref("enriched_ana.md", entidade="Ana Silva")})


def chunk(id_, entidade, texto=""):
    return {"id": id_, "source_file": f"{id_}.md", "entidade": entidade, "tipo": "", "secao": "", "item": "",
            "texto": texto or f"[Context: X | About: {entidade}]"}


def registo_sintetico(resposta=None):
    """Query: Ana found by BM25 and kept; the project found by the vector search but cut by the
    cross-encoder; Bruno never retrieved. top_k = 2 so the third pool chunk does not make it."""
    a, c, b = chunk("a", "Ana Silva"), chunk("c", "Other Person"), chunk("b", "SRS: Semantic Reuse System")
    rrf = [
        {**a, "rank": 1, "rrf": 0.6, "rank_bm25": 1, "rank_vetorial": None},
        {**c, "rank": 2, "rrf": 0.5, "rank_bm25": 2, "rank_vetorial": 1},
        {**b, "rank": 3, "rrf": 0.3, "rank_bm25": None, "rank_vetorial": 2},
    ]
    trace = {
        "query": "q", "top_k": 2, "pool_size": 20, "completo": True, "rerank_s": 0.1,
        "bm25": {"erro": None, "docs": [{"id": "a", "rank": 1}, {"id": "c", "rank": 2}]},
        "vetorial": {"erro": None, "docs": [{"id": "c", "rank": 1}, {"id": "b", "rank": 2}]},
        "rrf": rrf, "pool": ["a", "c", "b"],
        "rerank": [{"id": "a", "rank_ce": 1, "score_ce": 5.0}, {"id": "c", "rank_ce": 2, "score_ce": 3.0},
                   {"id": "b", "rank_ce": 3, "score_ce": -1.0}],
        "final": ["a", "c"],
    }
    diag = {
        "pergunta": "q", "saida_slm": "Ana Silva", "alvos": ["Ana Silva"],
        "consultas": [{"indice": 0, "query": "q", "origem": "pergunta", "trace": trace}],
        "intercalacao": {"ordem": [{**a, "pos": 1, "origem": []}, {**c, "pos": 2, "origem": []}], "perdidos": [{**b, "origem": []}]},
        "resposta": resposta, "recusa": None if resposta is None else False,
        "tempos_s": {"extracao": 1.0, "recuperacao": 2.0, "geracao": None if resposta is None else 3.0, "total": 6.0},
        "config": {},
    }
    return {"idx": 7, "grupo": "pessoa_projeto", "topico": "Estrategico", "dificuldade": "dificil",
            "question": "Which project links Ana Silva to a knowledge reuse platform?",
            "ground_truth": 'It is "SRS: Semantic Reuse System"; Bruno Costa also works there.', "diagnostico": diag}


class TestFunil:
    def test_each_entity_is_attributed_to_the_first_stage_that_lost_it(self, entidades):
        rec = registo_sintetico()
        por_chave = {(e.tipo, e.nome): e for e in entidades}
        golds = gold.ouro({"question": rec["question"], "ground_truth": rec["ground_truth"]}, entidades)
        linhas = {l["entidade"]: l for l in analyze_traces.analisar_entidades(rec, golds, por_chave, "estrito")}

        assert linhas["Ana Silva"]["perda"] == "ok" and linhas["Ana Silva"]["em_final5"] is True
        assert linhas["SRS: Semantic Reuse System"]["perda"] == "topo_consulta"   # in the pool, cut by the cross-encoder
        assert linhas["SRS: Semantic Reuse System"]["em_pool"] is True and linhas["SRS: Semantic Reuse System"]["em_topo_consulta"] is False
        assert linhas["Bruno Costa"]["perda"] == "uniao"                           # never retrieved
        assert linhas["Bruno Costa"]["em_alvos"] is False                          # and the SLM never named it
        assert linhas["Ana Silva"]["em_alvos"] is True
        assert linhas["Ana Silva"]["em_resposta"] is None                          # no answer was generated

    def test_answer_stage_is_the_last_one(self, entidades):
        rec = registo_sintetico(resposta="Ana Silva leads it.")
        por_chave = {(e.tipo, e.nome): e for e in entidades}
        golds = [{"tipo": "pessoa", "nome": "Ana Silva", "onde": "pergunta"}]
        assert analyze_traces.analisar_entidades(rec, golds, por_chave, "estrito")[0]["perda"] == "ok"

        rec = registo_sintetico(resposta="I don't know.")
        assert analyze_traces.analisar_entidades(rec, golds, por_chave, "estrito")[0]["perda"] == "resposta"

    def test_lenient_reading_counts_a_chunk_that_only_names_the_entity(self, entidades):
        rec = registo_sintetico()
        # the cut chunk about the project is replaced by one ABOUT someone else that names Bruno Costa
        rec["diagnostico"]["intercalacao"]["ordem"][1] = {**chunk("c", "Other Person", "[Context: X | About: Other Person] with Bruno Costa"), "pos": 2, "origem": []}
        for e in rec["diagnostico"]["consultas"][0]["trace"]["rrf"]:
            if e["id"] == "c":
                e["texto"] = "[Context: X | About: Other Person] with Bruno Costa"
        por_chave = {(e.tipo, e.nome): e for e in entidades}
        golds = [{"tipo": "pessoa", "nome": "Bruno Costa", "onde": "resposta"}]

        assert analyze_traces.analisar_entidades(rec, golds, por_chave, "estrito")[0]["perda"] == "uniao"
        assert analyze_traces.analisar_entidades(rec, golds, por_chave, "lenient")[0]["perda"] == "ok"


class TestMetricas:
    def test_auc(self):
        assert analyze_traces.auc([3.0], [1.0, 2.0]) == 1.0
        assert analyze_traces.auc([1.0], [3.0]) == 0.0
        assert analyze_traces.auc([1.0], [1.0]) == 0.5
        assert analyze_traces.auc([], [1.0]) is None

    def test_ranking_metrics_on_the_final_list(self, entidades):
        rec = registo_sintetico()
        ents = [e for e in entidades if e.nome == "Ana Silva"]
        m = analyze_traces.metricas_ordem(rec, ents, "estrito")
        # the only relevant chunk is first: perfect on every measure
        assert m == {"hit5": 1.0, "mrr": 1.0, "ndcg5": 1.0, "ndcg15": 1.0}

    def test_score_rows_mark_gold_chunks(self, entidades):
        rec = registo_sintetico()
        ents = [e for e in entidades if e.nome in ("Ana Silva", "SRS: Semantic Reuse System")]
        linhas = {l["id"]: l for l in analyze_traces.linhas_scores(rec, ents, "estrito")}
        assert linhas["a"]["ouro"] and linhas["b"]["ouro"] and not linhas["c"]["ouro"]
        assert linhas["b"]["no_topo"] is False and linhas["a"]["no_topo"] is True
        assert linhas["b"]["rank_rrf"] == 3 and linhas["b"]["rank_ce"] == 3 and linhas["b"]["score_ce"] == -1.0


class TestRelatorio:
    def test_group_chunks_do_not_count_as_unmatched_entity_names(self, entidades):
        rec = registo_sintetico()
        rec["diagnostico"]["consultas"][0]["trace"]["rrf"].append(
            {**chunk("g", "Associated Researchers"), "source_file": "enriched_sse.md", "rank": 4, "rrf": 0.1, "rank_bm25": 4, "rank_vetorial": None})
        linhas, frac = analyze_traces.alinhamento_rotulos({7: rec}, entidades)
        assert "associated researchers" not in " ".join(linhas)

    def test_origin_table_separates_question_entities_from_the_second_hop(self, entidades):
        rec = registo_sintetico()
        por_chave = {(e.tipo, e.nome): e for e in entidades}
        golds = gold.ouro({"question": rec["question"], "ground_truth": rec["ground_truth"]}, entidades)
        linhas = analyze_traces.analisar_entidades(rec, golds, por_chave, "estrito")
        texto = "\n".join(analyze_traces.seccao_origem(linhas, "estrito"))
        # Ana is named in the question (kept); the project and Bruno only in the answer (cut / never retrieved)
        assert "1 nomeadas na pergunta, 2 só na resposta" in texto

    def test_main_writes_the_report_and_the_csvs(self, tmp_path, corpus_path, monkeypatch):
        (tmp_path / "traces.jsonl").write_text(json.dumps(registo_sintetico()) + "\n", encoding="utf-8")
        monkeypatch.setenv("DIAG_OUT_DIR", str(tmp_path))
        monkeypatch.setenv("DIAG_CORPUS_FILE", str(corpus_path))
        monkeypatch.delenv("DIAG_RAGAS_CSV", raising=False)

        assert analyze_traces.main() == 0

        relatorio = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "Perdida no cross-encoder" in relatorio and "Nunca recuperada" in relatorio
        assert "pessoa_projeto" in relatorio
        falhas = (tmp_path / "failures.csv").read_text(encoding="utf-8")
        assert "SRS: Semantic Reuse System" in falhas and "Bruno Costa" in falhas
        assert (tmp_path / "scores.csv").exists() and (tmp_path / "stage_metrics.csv").exists()


def registo_duas_consultas():
    """Question list q1 q2 q3 h; keyword A: a1 a2 h; keyword B: b1 b2 b3. Ana is q1 (named in the question), the
    project SRS is h (second hop): the real merge keeps nine chunks, but with only 4 slots it drops h."""
    def entradas(ids, entidades=None):
        entidades = entidades or {}
        rrf = [{**chunk(i, entidades.get(i, "Other Person")), "rank": n, "rrf": 1 / n, "rank_bm25": n, "rank_vetorial": None}
               for n, i in enumerate(ids, 1)]
        ce = [{"id": i, "rank_ce": n, "score_ce": 10.0 - n} for n, i in enumerate(ids, 1)]
        return {"top_k": 15, "pool": ids, "rrf": rrf, "rerank": ce, "final": ids,
                "bm25": {"erro": None, "docs": []}, "vetorial": {"erro": None, "docs": []}}
    nomes_ent = {"q1": "Ana Silva", "h": "SRS: Semantic Reuse System"}
    listas = [["q1", "q2", "q3", "h"], ["a1", "a2", "h"], ["b1", "b2", "b3"]]
    ordem = ["q1", "a1", "q2", "b1", "q3", "a2", "h", "b2", "b3"]  # worked out by hand from the orchestrator's rule
    diag = {"consultas": [{"indice": i, "query": "q", "origem": "x", "trace": entradas(ids, nomes_ent)} for i, ids in enumerate(listas)],
            "intercalacao": {"ordem": [{**chunk(i, nomes_ent.get(i, "Other Person")), "pos": p, "origem": []} for p, i in enumerate(ordem, 1)], "perdidos": []},
            "alvos": ["A", "B"], "resposta": None}
    return {"idx": 1, "grupo": "pessoa_projeto", "question": "Which project links Ana Silva to a knowledge reuse platform?",
            "ground_truth": 'It is "SRS: Semantic Reuse System".', "diagnostico": diag}


class TestReplay:
    def test_current_rule_reproduces_the_recorded_final_list(self):
        assert replay_merge.fidelidade({1: registo_duas_consultas()}) == (1, 1)

    def test_with_few_slots_the_current_rule_drops_the_hop_chunk_and_a_cross_query_fusion_keeps_it(self, entidades):
        rec = registo_duas_consultas()
        golds = gold.ouro({"question": rec["question"], "ground_truth": rec["ground_truth"]}, entidades)
        por_chave = {(e.tipo, e.nome): e for e in entidades}

        def achadas(regra, k):
            r = replay_merge.avaliar(rec, golds, por_chave, regra, k)
            return {g["nome"]: a for g, a in zip(golds, r["achadas"])}

        assert achadas("atual", 4) == {"Ana Silva": True, "SRS: Semantic Reuse System": False}
        # h is returned by two queries (question rank 4, keyword A rank 3): the fusion adds both contributions
        assert achadas("rrf_consultas", 4) == {"Ana Silva": True, "SRS: Semantic Reuse System": True}
        assert achadas("atual", 15) == {"Ana Silva": True, "SRS: Semantic Reuse System": True}

    def test_only_question_and_only_keywords_rules(self):
        listas = [["q1", "q2"], ["a1", "a2"], ["b1"]]
        assert replay_merge.so_pergunta(listas, {}, 1) == ["q1"]
        assert replay_merge.so_alvos(listas, {}, 3) == ["a1", "b1", "a2"]

    def test_entity_limit_moves_repeated_chunks_behind_other_entities_but_still_fills_the_slots(self):
        listas = [["x1", "x2", "y1"], ["x3", "z1"]]
        entidade = {"x1": "X", "x2": "X", "x3": "X", "y1": "Y", "z1": "Z"}
        # the current order is x1 x3 x2 z1 y1; with at most 1 chunk per entity X keeps only x1 in front
        assert replay_merge.com_limite_por_entidade(1)(listas, {}, 3, entidade) == ["x1", "z1", "y1"]
        assert replay_merge.com_limite_por_entidade(1)(listas, {}, 4, entidade) == ["x1", "z1", "y1", "x3"]
        assert replay_merge.com_limite_por_entidade(9)(listas, {}, 5, entidade) == ["x1", "x3", "x2", "z1", "y1"]

    def test_chunk_entity_key_is_the_name_for_people_and_the_file_for_groups(self):
        assert replay_merge.chave_entidade({"tipo": "researcher_profile", "entidade": "Ana Silva", "source_file": "enriched_api-users.md"}) == "ana silva"
        assert replay_merge.chave_entidade({"tipo": "research_group", "entidade": "Overview", "source_file": "p/enriched_sse.md"}) == "p/enriched_sse.md"

    def test_main_writes_the_replay_report(self, tmp_path, corpus_path, monkeypatch):
        (tmp_path / "traces.jsonl").write_text(json.dumps(registo_duas_consultas()) + "\n", encoding="utf-8")
        monkeypatch.setenv("DIAG_OUT_DIR", str(tmp_path))
        monkeypatch.setenv("DIAG_CORPUS_FILE", str(corpus_path))
        assert replay_merge.main() == 0
        texto = (tmp_path / "replay_merge.md").read_text(encoding="utf-8")
        assert "1/1" in texto and "max1" in texto and "Tecto" in texto
        assert (tmp_path / "replay_merge.csv").exists()


class TestTokensEComparacao:
    def recs_com_tokens(self, tokens, motivo="stop"):
        return {i: {"grupo": "pessoa_projeto", "diagnostico": {"uso_llm": {"prompt_tokens": t, "motivo_fim": motivo}}}
                for i, t in enumerate(tokens)}

    def test_token_table_flags_a_value_repeated_at_the_top(self):
        texto = "\n".join(analyze_traces.seccao_tokens(self.recs_com_tokens([3000, 3500, 4096, 4096, 4096, 4096])))
        assert "4096" in texto and "Aviso (pessoa_projeto)" in texto and "janela de contexto cheia" in texto

    def test_token_table_without_a_repeated_top_has_no_warning(self):
        texto = "\n".join(analyze_traces.seccao_tokens(self.recs_com_tokens([3000, 3500, 4000, 4500, 5000, 5500])))
        assert "Tokens do prompt" in texto and "Aviso" not in texto

    def test_old_traces_without_usage_give_no_token_section(self):
        assert analyze_traces.seccao_tokens({1: {"grupo": "pessoa_projeto", "diagnostico": {"resposta": "x"}}}) == []

    def test_mcnemar_exact(self):
        assert compare_runs.mcnemar(0, 0) == 1.0
        assert compare_runs.mcnemar(9, 1) == pytest.approx(0.0215, abs=1e-3)
        assert compare_runs.mcnemar(5, 5) == 1.0

    def test_reference_that_says_the_text_has_no_information(self):
        assert compare_runs.REF_SEM_INFO.search("The text does not identify by name any funded projects.")
        assert not compare_runs.REF_SEM_INFO.search("Marco Vieira is the researcher described as having led projects.")

    def test_main_compares_two_runs(self, tmp_path, corpus_path, monkeypatch):
        base, nova = tmp_path / "base", tmp_path / "nova"
        for pasta, resposta in ((base, "Ana Silva leads SRS: Semantic Reuse System."), (nova, "I'm sorry, but I don't have that information in my current database.")):
            pasta.mkdir()
            rec = registo_sintetico(resposta=resposta)
            rec["diagnostico"]["recusa"] = "don't have that information" in resposta
            (pasta / "traces.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        monkeypatch.setenv("DIAG_CORPUS_FILE", str(corpus_path))
        monkeypatch.setenv("COMPARE_OUT", str(tmp_path / "out.md"))
        assert compare_runs.main([str(base), str(nova)]) == 0
        texto = (tmp_path / "out.md").read_text(encoding="utf-8")
        assert "pessoa_projeto" in texto and "base" in texto and "nova" in texto and "0%" in texto and "100%" in texto


class TestRecolha:
    PARES = (
        [{"topico": "Pessoas", "question": f"p{i}", "ground_truth": ""} for i in range(10)]
        + [{"topico": "Projetos", "question": f"j{i}", "ground_truth": ""} for i in range(6)]
        + [{"topico": "Estrategico", "question": f"e{i}", "ground_truth": ""} for i in range(150)]
    )

    def test_cross_questions_are_split_100_and_50(self):
        grupos = collect_traces.rotular(self.PARES)
        assert grupos[:16] == ["controlo"] * 16
        assert grupos[16:116] == ["pessoa_projeto"] * 100 and grupos[116:] == ["grupo_projeto"] * 50

    def test_scopes(self):
        assert len(collect_traces.selecionar(self.PARES, "cross", 0, 42, 0)) == 150
        assert len(collect_traces.selecionar(self.PARES, "all", 0, 42, 0)) == 166
        mista = collect_traces.selecionar(self.PARES, "cross+control", 8, 42, 0)
        assert len(mista) == 158 and mista == sorted(mista)
        assert collect_traces.selecionar(self.PARES, "cross+control", 8, 42, 0) == mista  # same seed, same sample

    def test_limit_spreads_over_the_selection(self):
        escolhidas = collect_traces.selecionar(self.PARES, "cross", 0, 42, 5)
        assert len(escolhidas) == 5 and escolhidas[0] == 16 and escolhidas[-1] > 100

    def test_unknown_scope_is_rejected(self):
        with pytest.raises(ValueError):
            collect_traces.selecionar(self.PARES, "everything", 0, 42, 0)

    def test_resume_skips_only_questions_that_succeeded(self, tmp_path):
        caminho = tmp_path / "traces.jsonl"
        caminho.write_text(
            json.dumps({"idx": 1, "diagnostico": {"ok": True}, "erro": None}) + "\n"
            + json.dumps({"idx": 2, "diagnostico": None, "erro": "timeout"}) + "\n", encoding="utf-8")
        assert collect_traces.ja_recolhidas(caminho) == {1}
        assert collect_traces.ja_recolhidas(tmp_path / "nao_existe.jsonl") == set()
