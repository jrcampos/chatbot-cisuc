"""
Unit tests for the ground-truth generation pipeline in tests/qa_generation:
corpus link extraction, batch planning, rejection checks and provenance.
No network or model calls.
"""

import sys
from pathlib import Path

import pytest

QA_DIR = Path(__file__).resolve().parents[1] / "qa_generation"
if str(QA_DIR) not in sys.path:
    sys.path.insert(0, str(QA_DIR))

import extract_corpus as ec  # noqa: E402
import generate_ground_truth as ggt  # noqa: E402
import validate_ground_truth as vgt  # noqa: E402


def _person(name, groups, projects):
    lines = [f"## {name}", "**Research Groups:**"]
    lines += [f"- **Some Group ({g.upper()}):** description" for g in groups]
    return {"name": name, "text": "\n".join(lines), "projects": projects, "groups": groups}


def _project(name, members):
    text = f"## {name}\n**Description:** about {name}\n\n### Associated Members\n"
    text += "\n".join(f"- **{m}:** bio" for m in members)
    return {"name": name, "text": text, "members": members}


@pytest.fixture
def corpus():
    return {
        "people": [
            _person("Ana", ["sse"], ["P1", "P2"]),
            _person("Bruno", ["sse"], ["P1"]),
            _person("Carla", ["is"], ["P3"]),
        ],
        "projects": [
            _project("P1 - First Project", ["Ana", "Bruno", "External Person"]),
            _project("P2", ["Ana"]),
            _project("P3", ["Carla"]),
            _project("P4", ["Nobody From Groups"]),
        ],
        "groups": [{"id": "sse", "text": "SSE page"}, {"id": "is", "text": "IS page"}],
        "institutional": [{"id": "history", "text": "CISUC history"}],
        "articles": [{"title": "Same", "text": "a"}, {"title": "Same", "text": "b"}],
        "_meta": {"extracted_at": "2026-01-01T00:00:00+00:00"},
    }


@pytest.mark.unit
class TestExtractLinks:
    def test_person_groups_from_profile_list(self):
        text = "**Research Groups:**\n- **Information Systems (IS):** x\n- **bio-inspired AI (bAI):** y"
        assert ec.person_groups(text) == ["bai", "is"]

    def test_project_members_dedup_in_order(self):
        text = "intro\n- **Not A Member:** x\n### Associated Members\n- **B:** x\n- **A:** y\n- **B:** z"
        assert ec.project_members(text) == ["B", "A"]

    def test_strip_nav_menu(self):
        text = "## Content\nThe CentreOrganisationPeopleResearch Advanced TrainingCISUC PhD SummitCISUC Day  \nReal text"
        assert ec.strip_nav_menu(text) == "## Content\nReal text"

    def test_unrendered_template_detected(self):
        assert ec.is_unrendered_template("There are {{ table.data.length }} results")
        assert ec.is_unrendered_template("{{ table.data.length > 0 ?  \ntable.pageLength : 0 }} of projects")
        assert not ec.is_unrendered_template("Plain text")


@pytest.mark.unit
class TestDocuments:
    def test_ids_unique_even_with_duplicate_titles(self, corpus):
        docs = ggt.construir_documentos(corpus)
        ids = [d["id"] for ds in docs.values() for d in ds]
        assert len(ids) == len(set(ids))

    def test_member_list_survives_truncation(self, corpus):
        corpus["projects"][0]["text"] = "x" * 10_000
        doc = ggt.construir_documentos(corpus)["projetos"][0]
        assert "Ana; Bruno; External Person" in doc["texto"][: ggt.LIMITE_CARACTERES]

    def test_group_members_from_profiles(self, corpus):
        grupos = {d["id"]: d for d in ggt.construir_documentos(corpus)["grupos"]}
        assert grupos["grupo:sse"]["membros"] == ["Ana", "Bruno"]


@pytest.mark.unit
class TestPlan:
    def test_distribuir_spreads_remainder(self):
        assert ggt.distribuir(50, 18) == [3] * 14 + [2] * 4
        assert sum(ggt.distribuir(100, 25)) == 100

    def test_group_batches_only_contain_projects_with_group_members(self, corpus):
        docs = ggt.construir_documentos(corpus)
        plano = ggt.construir_plano(corpus, ["Estrategico_GrupoProjeto"])
        assert plano
        for entrada in plano:
            grupo, *projetos = entrada["docs"]
            assert grupo["id"].startswith("grupo:")
            membros = set(grupo["membros"])
            for p in projetos:
                assert membros & set(p["membros"])
        todos = {d["nome"] for e in plano for d in e["docs"][1:]}
        assert "P4" not in todos
        assert len(ggt.projetos_do_grupo(docs, docs["grupos"][0])) == 2

    def test_person_project_pairs_are_linked(self, corpus):
        corpus["people"][0]["projects"] = ["P2"]
        plano = ggt.construir_plano(corpus, ["Estrategico_PessoaProjeto"])
        for entrada in plano:
            docs = entrada["docs"]
            for pessoa, projeto in zip(docs[::2], docs[1::2]):
                assert pessoa["nome"] in projeto["membros"]

    def test_category_plan_independent_of_other_categories(self, corpus):
        so = ggt.construir_plano(corpus, ["Estrategico_GrupoProjeto"])
        tudo = ggt.construir_plano(corpus, list(ggt.META_PERGUNTAS))
        tudo = [e for e in tudo if e["categoria"] == "Estrategico_GrupoProjeto"]
        assert [[d["id"] for d in e["docs"]] for e in so] == [[d["id"] for d in e["docs"]] for e in tudo]


@pytest.mark.unit
class TestVerificarPar:
    @pytest.mark.parametrize("pergunta,resposta", [
        ("What funded projects are associated with the SSE group in the text provided?", "The ADAAS project."),
        ("What is the full name of CISUC mentioned in the text?", "Centre for Informatics and Systems."),
        ("According to the document, what is the goal of the NEXUS project?", "To create an ecosystem."),
    ])
    def test_rejects_text_references(self, pergunta, resposta):
        assert "referencia_ao_texto" in ggt.verificar_par({"question": pergunta, "ground_truth": resposta})

    @pytest.mark.parametrize("resposta", [
        "No specific project is mentioned for the group.",
        "The group page does not mention any funded project.",
        "There is no information about funded projects of the IS group.",
    ])
    def test_rejects_absence_answers(self, resposta):
        par = {"question": "Which funded projects involve members of the IS group?", "ground_truth": resposta}
        assert "resposta_de_ausencia" in ggt.verificar_par(par)

    def test_rejects_example_placeholder(self):
        par = {"question": "What is the objective of project Y in the IS group?", "ground_truth": "Digital transformation."}
        assert "marcador_do_exemplo" in ggt.verificar_par(par)

    def test_accepts_grounded_pair(self):
        par = {
            "question": "In which FCT-funded project does Rahul Sharma take part?",
            "ground_truth": "Rahul Sharma takes part in the SOCIALITE project, funded by FCT.",
        }
        assert ggt.verificar_par(par) == []

    @pytest.mark.parametrize("pergunta,resposta", [
        ("Em que projeto financiado pela FCT participa Rahul Sharma?", "No projeto SOCIALITE."),
        ("In which project does João Gabriel Silva take part?", "Participa no projeto da FCT sobre computação paralela."),
    ])
    def test_rejects_portuguese(self, pergunta, resposta):
        assert "nao_esta_em_ingles" in ggt.verificar_par({"question": pergunta, "ground_truth": resposta})

    def test_portuguese_proper_names_do_not_count_as_portuguese(self):
        par = {
            "question": "What is the goal of the project 'Plataforma de Gestão de Conteúdos' led by João Gonçalves?",
            "ground_truth": "The project builds a content management platform for MMS with copyright protection.",
        }
        assert ggt.verificar_par(par) == []

    def test_uniqueness_warning_lists_other_members(self, corpus):
        lote = ggt.construir_documentos(corpus)["projetos"][:1]
        par = {"question": "Which researcher takes part in project P1?", "ground_truth": "Ana."}
        avisos = ggt.avisos_unicidade(par, lote)
        assert avisos and "Bruno" in avisos[0] and "External Person" in avisos[0]

    def test_no_uniqueness_warning_when_all_members_listed(self, corpus):
        lote = ggt.construir_documentos(corpus)["projetos"][:1]
        par = {"question": "Who takes part in project P1?", "ground_truth": "Ana, Bruno and External Person."}
        assert ggt.avisos_unicidade(par, lote) == []


@pytest.mark.unit
class TestGerarLote:
    def test_retries_rejected_pairs_and_records_provenance(self, corpus):
        plano = ggt.construir_plano(corpus, ["Estrategico_GrupoProjeto"])
        entrada = {**plano[0], "qtd": 2}
        respostas = iter([
            {"qa_pairs": [
                {"question": "Which projects does the SSE group have in the text?", "ground_truth": "None are mentioned."},
                {"question": "Which project involves Ana and Bruno from the SSE group?", "ground_truth": "Project P1."},
            ]},
            {"qa_pairs": [
                {"question": "What is the goal of P2, which involves Ana from the SSE group?", "ground_truth": "It is about P2."},
            ]},
        ])
        prompts = []

        def falso_llm(system_prompt, human_prompt):
            prompts.append(system_prompt)
            return next(respostas)

        aceites, rejeitados = ggt.gerar_lote(entrada, invocar=falso_llm)
        assert len(aceites) == 2 and len(rejeitados) == 1
        assert "rejected" in prompts[1]
        for par in aceites:
            assert par["lote"] == entrada["lote_id"]
            assert par["fontes"] == [d["id"] for d in entrada["docs"]]
            assert par["topico"] == "Estrategico" and par["dificuldade"] == "dificil"


@pytest.mark.unit
class TestValidatorProvenance:
    def test_groups_by_lote_and_rebuilds_docs(self, corpus):
        indice = ggt.indexar_documentos(ggt.construir_documentos(corpus))
        pares = [
            {"topico": "Pessoas", "lote": "Pessoas#0", "fontes": ["pessoa:Ana"], "question": "q1", "ground_truth": "a"},
            {"topico": "Pessoas", "lote": "Pessoas#0", "fontes": ["pessoa:Ana"], "question": "q2", "ground_truth": "b"},
            {"topico": "Projetos", "lote": "Projetos#0", "fontes": ["projeto:P2"], "question": "q3", "ground_truth": "c"},
        ]
        lotes = vgt.agrupar_por_lote(pares, indice)
        assert [lote["indices"] for lote in lotes] == [[0, 1], [2]]
        assert lotes[1]["docs"][0]["nome"] == "P2"

    def test_rejects_pairs_without_provenance(self, corpus):
        indice = ggt.indexar_documentos(ggt.construir_documentos(corpus))
        with pytest.raises(RuntimeError, match="proveniência"):
            vgt.agrupar_por_lote([{"topico": "Pessoas", "question": "q", "ground_truth": "a"}], indice)

    def test_rejects_unknown_source(self, corpus):
        indice = ggt.indexar_documentos(ggt.construir_documentos(corpus))
        par = {"topico": "Pessoas", "lote": "Pessoas#0", "fontes": ["pessoa:Ghost"]}
        with pytest.raises(RuntimeError, match="ausentes"):
            vgt.agrupar_por_lote([par], indice)

    def test_rejects_different_corpus(self, corpus):
        with pytest.raises(RuntimeError):
            vgt.verificar_corpus({"corpus_extraido_em": "2025-01-01T00:00:00+00:00"}, corpus)


@pytest.mark.unit
class TestProvider:
    def test_rejects_unknown_provider(self, monkeypatch):
        monkeypatch.setenv("QA_LLM_PROVIDER", "anthropic")
        with pytest.raises(SystemExit, match="QA_LLM_PROVIDER"):
            ggt.verificar_configuracao()

    def test_reports_missing_vertex_variables(self, monkeypatch):
        monkeypatch.setenv("QA_LLM_PROVIDER", "vertex")
        for v in ggt.VARIAVEIS_PROVEDOR["vertex"]:
            monkeypatch.delenv(v, raising=False)
        with pytest.raises(SystemExit, match="GOOGLE_CLOUD_PROJECT"):
            ggt.verificar_configuracao()

    def test_openai_does_not_need_vertex_variables(self, monkeypatch):
        monkeypatch.setenv("QA_LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("OPENAI_MODEL_EVALUATOR", "test")
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
        ggt.verificar_configuracao()

    @pytest.mark.parametrize("provedor,funcao", [("vertex", "_invocar_vertex"), ("openai", "_invocar_openai")])
    def test_dispatches_to_selected_provider(self, monkeypatch, provedor, funcao):
        monkeypatch.setenv("QA_LLM_PROVIDER", provedor)
        for v in ("QA_VERTEX_MODEL_GENERATE", "QA_VERTEX_MODEL_VALIDATE", "OPENAI_MODEL_EVALUATOR"):
            monkeypatch.setenv(v, f"model-{v}")
        monkeypatch.setattr(ggt, funcao, lambda s, h, m: ({"via": funcao, "modelo": m}, {"entrada": 10, "saida": 2}))
        monkeypatch.setattr(ggt, "USO", [])
        assert ggt.invocar_llm("s", "h")["via"] == funcao
        assert ggt.USO[0]["entrada"] == 10 and ggt.USO[0]["papel"] == "gerar"

    def test_generation_and_validation_use_their_own_models(self, monkeypatch):
        monkeypatch.setenv("QA_LLM_PROVIDER", "vertex")
        monkeypatch.setenv("QA_VERTEX_MODEL_GENERATE", "fast-model")
        monkeypatch.setenv("QA_VERTEX_MODEL_VALIDATE", "strong-model")
        monkeypatch.setattr(ggt, "_invocar_vertex", lambda s, h, m: ({"modelo": m}, {}))
        monkeypatch.setattr(ggt, "USO", [])
        assert ggt.invocar_llm("s", "h")["modelo"] == "fast-model"
        assert ggt.invocar_llm("s", "h", papel="validar")["modelo"] == "strong-model"
        resumo = ggt.resumo_uso(ggt.USO)
        assert set(resumo) == {"fast-model (gerar)", "strong-model (validar)"}

    def test_retries_transient_errors_only(self, monkeypatch):
        monkeypatch.setenv("QA_LLM_PROVIDER", "vertex")
        monkeypatch.setenv("QA_VERTEX_MODEL_GENERATE", "m")
        monkeypatch.setattr(ggt, "USO", [])
        monkeypatch.setattr(ggt.time, "sleep", lambda s: None)
        chamadas = []

        def instavel(s, h, m):
            chamadas.append(1)
            if len(chamadas) == 1:
                raise RuntimeError("504 DEADLINE_EXCEEDED")
            return {"ok": True}, {}

        monkeypatch.setattr(ggt, "_invocar_vertex", instavel)
        assert ggt.invocar_llm("s", "h") == {"ok": True} and len(chamadas) == 2

        def invalido(s, h, m):
            raise ValueError("400 INVALID_ARGUMENT")

        monkeypatch.setattr(ggt, "_invocar_vertex", invalido)
        with pytest.raises(ValueError):
            ggt.invocar_llm("s", "h")

    def test_cost_estimate_counts_thinking_as_output(self, monkeypatch):
        monkeypatch.setenv("QA_PRICE_GENERATE_IN", "1.0")
        monkeypatch.setenv("QA_PRICE_GENERATE_OUT", "10.0")
        custo = ggt.custo_estimado("gerar", {"entrada": 1_000_000, "saida": 100_000, "raciocinio": 100_000})
        assert custo == pytest.approx(3.0)

    def test_no_cost_estimate_without_prices(self, monkeypatch):
        monkeypatch.delenv("QA_PRICE_VALIDATE_IN", raising=False)
        assert ggt.custo_estimado("validar", {"entrada": 1, "saida": 1, "raciocinio": 1}) is None


def _fake_lote(entrada, existentes=None, rejeitados_anteriores=None, outras_perguntas=None, outras_respostas=None):
    faltam = entrada["qtd"] - len(existentes or [])
    pares = []
    for k in range(faltam):
        pares.append({
            "question": f"Q {entrada['lote_id']} {len(existentes or []) + k} {len(rejeitados_anteriores or [])}",
            "ground_truth": "A.", "dificuldade": "facil", "topico": "Grupos",
            "categoria": entrada["categoria"], "lote": entrada["lote_id"], "fontes": [d["id"] for d in entrada["docs"]],
        })
    return pares, []


@pytest.mark.unit
class TestResumableGeneration:
    def _env(self, monkeypatch):
        monkeypatch.setenv("QA_LLM_PROVIDER", "vertex")
        monkeypatch.setenv("QA_VERTEX_MODEL_GENERATE", "m")
        monkeypatch.setattr(ggt, "USO", [])
        monkeypatch.setattr(ggt, "gerar_lote", _fake_lote)

    def test_runs_in_chunks_until_complete(self, corpus, tmp_path, monkeypatch):
        self._env(monkeypatch)
        out = tmp_path / "gt.json"
        cats = ["Estrategico_GrupoProjeto"]
        meta = sum(e["qtd"] for e in ggt.construir_plano(corpus, cats))
        ggt.gerar(corpus, cats, out, 42, por_execucao=1)
        primeiro = len(ggt._ler_json(out, "qa_pairs"))
        assert 0 < primeiro < meta
        for _ in range(10):
            ggt.gerar(corpus, cats, out, 42, por_execucao=1)
        assert len(ggt._ler_json(out, "qa_pairs")) == meta

    def test_manual_rejection_is_refilled_with_history(self, corpus, tmp_path, monkeypatch):
        self._env(monkeypatch)
        out = tmp_path / "gt.json"
        cats = ["Estrategico_GrupoProjeto"]
        ggt.gerar(corpus, cats, out, 42)
        antes = ggt._ler_json(out, "qa_pairs")
        ggt.rejeitar_manualmente(out, [0], "answer not supported")
        assert len(ggt._ler_json(out, "qa_pairs")) == len(antes) - 1
        rej = ggt._ler_json(ggt.caminho_rejeitados(out), "rejeitados")
        assert rej[-1]["motivos"] == ["revisao_manual: answer not supported"]
        ggt.gerar(corpus, cats, out, 42)
        depois = ggt._ler_json(out, "qa_pairs")
        assert len(depois) == len(antes)
        assert depois[0]["lote"] == antes[0]["lote"]


@pytest.mark.unit
class TestLeadership:
    LIDERES = {"ac": {"lider": "César Teixeira", "nomes": ["AC", "Adaptive Computation"]}}

    @pytest.mark.parametrize("resposta", [
        "Jorge Henriques leads the Adaptive Computation Group (AC) at CISUC.",
        "The AC group is led by Jorge Henriques.",
    ])
    def test_rejects_wrong_leader(self, resposta):
        par = {"question": "Who is involved?", "ground_truth": resposta}
        assert ggt.verificar_lideranca(par, self.LIDERES) == ["lider_de_grupo_contradiz_pagina"]

    @pytest.mark.parametrize("resposta", [
        "César Teixeira leads the AC group.",
        "Jorge Henriques has led several projects on medical informatics.",
        "Jorge Henriques is a member of the AC group.",
    ])
    def test_accepts_other_sentences(self, resposta):
        assert ggt.verificar_lideranca({"question": "q", "ground_truth": resposta}, self.LIDERES) == []

    def test_leaders_from_group_page(self):
        corpus = {
            "people": [
                {"name": "César Teixeira", "text": "- **Adaptive Computation (AC):** x"},
                {"name": "Teixeira", "text": ""},
            ],
            "groups": [{"id": "ac", "text": "## Content\nAdaptive ComputationCésar TeixeiraGroup LeaderKnow More"}],
        }
        info = ggt.lideres_grupos(corpus)["ac"]
        assert info["lider"] == "César Teixeira"
        assert "Adaptive Computation" in info["nomes"] and "AC" in info["nomes"]


@pytest.mark.unit
class TestValidatorResume:
    def test_results_follow_current_file_and_drop_removed(self, tmp_path):
        pares = [{"lote": "L#0", "question": "q1"}, {"lote": "L#0", "question": "q2"}]
        resultados = [
            {"lote": "L#0", "question": "q2", "veredito": "suportado"},
            {"lote": "L#0", "question": "gone", "veredito": "nao_suportado"},
        ]
        out = vgt.gravar_resultados(tmp_path / "v.json", tmp_path / "s.json", resultados, pares)
        assert [(r["question"], r["index"]) for r in out] == [("q2", 1)]


@pytest.mark.unit
class TestNearDuplicates:
    def test_detects_reworded_duplicate(self):
        assert ggt.semelhante(
            "What are the four main laboratories through which the CMS research group operates?",
            ["What are the four main laboratories through which the CMS group operates?"],
        )

    def test_distinct_questions_pass(self):
        assert not ggt.semelhante(
            "Which researcher in the SSE group focuses on dependable parallel computing?",
            ["What are the four main laboratories through which the CMS group operates?"],
        )

    def test_leader_question_not_rejected(self):
        par = {"question": "Who is the official leader of the AC group?", "ground_truth": "César Teixeira."}
        assert ggt.verificar_lideranca(par, TestLeadership.LIDERES) == []


@pytest.mark.unit
@pytest.mark.parametrize("pergunta", [
    "Which positions held by Fuqun Huang are mentioned in her profile?",
    "What are the research interests of Filipe Caldeira as outlined in his profile description?",
    "Which project is listed in Henrique Madeira's research profile?",
])
def test_profile_reference_rejected(pergunta):
    assert ggt.REFERENCIA_AO_TEXTO_RE.search(pergunta)


@pytest.mark.unit
def test_closed_batch_is_not_refilled(tmp_path, monkeypatch):
    out = tmp_path / "gt.json"
    plano = [{"categoria": "Institucional", "lote_id": "Institucional#0", "docs": [], "qtd": 3, "lideres": {}}]
    monkeypatch.setattr(ggt, "construir_plano", lambda *a, **k: plano)
    monkeypatch.setenv("QA_LLM_PROVIDER", "vertex")
    monkeypatch.setattr(ggt, "modelo", lambda papel: "m")
    chamadas = []
    monkeypatch.setattr(ggt, "gerar_lote", lambda *a, **k: chamadas.append(1) or ([], []))
    ggt._gravar_json(out, {"qa_pairs": [{"lote": "Institucional#0", "question": "q", "ground_truth": "a"}]})
    ggt.fechar_lotes(out, ["Institucional#0"])
    ggt.gerar({}, ["Institucional"], out, 42)
    assert chamadas == []
    assert ggt.ler_lotes_fechados(out) == {"Institucional#0"}


@pytest.mark.unit
def test_leader_asserted_in_question_rejected():
    par = {"question": "In which project does António Cruz participate alongside Cognitive and Media Systems "
                       "group leader Penousal Machado?", "ground_truth": "Sonae Viz."}
    lideres = {"cms": {"lider": "Pedro Martins", "nomes": ["Cognitive and Media Systems", "CMS"]}}
    assert ggt.verificar_lideranca(par, lideres) == ["lider_de_grupo_contradiz_pagina"]


@pytest.mark.unit
def test_bio_inspired_is_not_a_profile_reference():
    assert not ggt.REFERENCIA_AO_TEXTO_RE.search("Which researcher in the bio-inspired Artificial Intelligence Group?")


@pytest.mark.unit
def test_appositive_leader_in_question_rejected():
    par = {"question": "Which project includes Penousal Machado, the president of SPECIES and leader of the "
                       "Cognitive and Media Systems group?", "ground_truth": "Sonae Viz."}
    lideres = {"cms": {"lider": "Pedro Martins", "nomes": ["Cognitive and Media Systems", "CMS"]}}
    assert ggt.verificar_lideranca(par, lideres) == ["lider_de_grupo_contradiz_pagina"]
    par = {"question": "The official leader of group AC is a member of project X. Who is this leader?",
           "ground_truth": "César Teixeira."}
    assert ggt.verificar_lideranca(par, TestLeadership.LIDERES) == []
