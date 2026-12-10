"""Unit tests for the Portugal 2030 source: launched avisos and plan sheets (no network)."""

import json
from datetime import UTC, datetime

from external_sources.core.http_cache import FetchResult
from external_sources.projects.portugal2030.calls import Portugal2030Calls


def doc(name, kind):
    return {"documentoId": "X", "documentoDesignacao": name, "tipoDocumentoId": 1, "tipoDocumentoDesignacao": kind,
            "documentoData": "2026-11-20T10:00:00", "utilizadorId": 1, "utilizadorDesignacao": "NOME DE UTILIZADOR",
            "path": f"avisos/2026/{name}", "container": "siag-prod-container"}


def row(programme, fund="FEDER", amount=600000):
    return {"programaOperacionalId": 1, "programaOperacionalDesignacao": programme, "fundoId": 1,
            "fundoDesignacao": fund, "objetivoEspecificoDesignacao": "Promover a investigação e a inovação",
            "tipologiaAcaoDesignacao": "RSO1.1-02 Investimento empresarial", "dotacao": amount, "marca": "X"}


AVISO = {
    "aviso": {"avisoGlobalId": 1, "codigoAviso": "MPr-2026-11", "designacaoPT": "SIID – I&D Empresarial",
              "designacaoEN": "SIID – Business R&D", "classificacaoAvisoDesignacao": "Operação",
              "instrumentoTerritorialDesignacao": None, "dataUltimaAlteracao": "2026-12-07T13:30:02.46"},
    "estrutura": [row("Programa Regional do Centro 2021-2027"), row("Programa Regional do Centro 2021-2027"),
                  row("Comissão de Coordenação e Desenvolvimento Regional do Centro", amount=0)],
    "calendario": {"dataPublicacao": "2026-10-30T18:00:00", "dataInicio": "2026-10-30T18:00:00",
                   "dataFim": "2026-12-15T18:00:00", "dataFimAtual": "2026-12-30T18:00:00", "tempoMedioDecisaoFinal": 60},
    "documentos": [doc("Aviso.pdf", "Aviso"), doc("Anexo A.xlsx", "Anexo"), doc("Aviso_republicado.pdf", "Aviso")],
}


def sheet(code, title, end, brand="SUSTENTÁVEL2030", objective="RSO1.1 - Promover a investigação e a inovação"):
    return {"id": 1, "link": f"https://portugal2030.pt/aviso/{code}/", "modified": "2026-09-14T18:19:38",
            "title": {"rendered": title}, "acf": {"codigo": code, "programa": [brand], "data_inicio": "2026-11-01",
                                                   "data_fim": end, "df": 250000, "fundo": ["FSE+"], "pdf": 42,
                                                   "objectivo": [objective], "d_madeira": 250000, "d_norte": 0}}


PLAN = [sheet("FA0069/2025", "SIID - I&amp;D empresarial", "2027-03-01", brand="CENTRO2030"),  # = MPr-2026-11
        sheet("FA0241/2025", "Qualificação de pessoas", "2027-01-31"),
        sheet("FA0001/2025", "Janela já passada", "2026-11-30"),
        sheet("FA0300/2025", "Inclusão ativa", "2027-01-31", objective="ESO4.8 - Inclusão ativa e empregabilidade")]


class Response:
    def __init__(self, avisos):
        self.avisos = avisos

    def raise_for_status(self):
        if self.avisos is None:
            raise OSError("HTTP 500")

    def json(self):
        return {"avisos": self.avisos, "status": "201"}


class Http:
    def __init__(self, fail=False):
        self.fail = fail

    def post(self, url, data, headers):
        if self.fail:
            return Response(None)
        return Response([AVISO] if data == {"estadoAvisoId": 7, "page": 0} else [])


class Fetcher:
    def get(self, url):
        if "/wp/v2/aviso?" in url:
            return FetchResult("fresh", json.dumps(PLAN).encode())
        if "/wp/v2/media/42" in url:
            return FetchResult("fresh", b'{"source_url": "https://portugal2030.pt/wp-content/uploads/ficha.pdf"}')
        return FetchResult("not_found", error="HTTP 404")


def records(http=None):
    plugin = Portugal2030Calls(fetcher=Fetcher(), http=http or Http(), now=datetime(2026, 12, 9, tzinfo=UTC))
    return plugin, {r.natural_key: r for r in plugin.fetch()}


def test_launched_aviso_is_mapped_without_personal_data():
    _, found = records()
    record = found["PT2030-MPr-2026-11"]
    assert record.status == "open" and record.programme == "Programa Regional do Centro 2021-2027"
    assert record.deadline_date == "2026-12-30T18:00:00+00:00" and record.funding_amount == 1_200_000
    assert record.details["funds"] == ["FEDER"] and len(record.details["tags"]) == 2
    assert record.details["call_identifier"] == "MPr-2026-11" and record.data_gaps == []
    assert "utilizador" not in json.dumps(record.raw).lower() and "NOME" not in json.dumps(record.model_dump())


def test_only_the_current_aviso_document_is_marked_for_reading():
    _, found = records()
    texts = [link["text"] for link in found["PT2030-MPr-2026-11"].details["document_links"]]
    assert texts == ["Versão anterior do aviso: Aviso.pdf", "Anexo: Anexo A.xlsx", "Aviso: Aviso_republicado.pdf"]
    assert found["PT2030-MPr-2026-11"].source_url.endswith("filename=Aviso_republicado.pdf")


def test_plan_sheets_in_scope_not_launched_and_still_due_are_forthcoming():
    _, found = records()
    plans = [r for r in found.values() if r.natural_key.startswith("PT2030-FA")]
    assert [r.natural_key for r in plans] == ["PT2030-FA0241-2025"]
    plan = plans[0]
    assert plan.status == "forthcoming" and plan.start_date == "2026-11-01T00:00:00+00:00"
    assert plan.programme == "Programa Temático para a Ação Climática e Sustentabilidade"
    assert plan.details["budget_by_programme"] == {"madeira": 250000}
    assert plan.details["document_links"][0]["url"].endswith("ficha.pdf") and plan.data_gaps == []


def test_an_api_failure_makes_the_run_partial():
    plugin, _ = records(Http(fail=True))
    assert plugin.failures and plugin.partial_reasons


def test_every_programme_reads_the_aviso_template():
    from external_sources.projects.common.documents.profiles import load_profiles
    from external_sources.projects.common.extraction.fields import extract_fields, load_families
    from external_sources.projects.common.registry import sources

    section = sources()["portugal2030"].section
    profile = load_profiles(section("programme_profiles"), section("programmes")) \
        .for_programme("Programa Regional do Norte 2021-2027")
    families = load_families(section("document_fields"))
    aviso = ("Apoio para\n" + "Operações de investigação e desenvolvimento em copromoção. " * 4
             + "\nEntidades que se podem candidatar\nPME e entidades não empresariais do SI&I.\n"
             + "Área geográfica abrangida\nNorte\nFinalidades e objetivos\nReforçar a I&D.\nDotação\n")
    found = {x.field: x.value for name in profile.families_for("call_specific")
             for x in extract_fields(families[name], aviso, "X", "d", "u")[0]}
    assert found["description"].startswith("Apoio para") and "Reforçar a I&D." in found["description"]
    assert found["details.document_eligibility"].endswith("SI&I.")
