"""Unit tests for the FCT source: listing, call page and field spec (no network)."""

from datetime import UTC, datetime

from external_sources.core.http_cache import FetchResult
from external_sources.projects.fct.calls import FCTCalls

SLUG = "concurso-de-projetos-de-computacao-avancada"
LISTING = f'<div class="content-page__body"><a href="/concursos/{SLUG}">Concurso</a><a href="/sobre/">x</a></div>'
CALL = """<h1>Concurso de Projetos de Computação Avançada</h1>
<div class="single-call__intro"><h2>Candidaturas nas tipologias A0 e A1.</h2></div>
<ul><li class="faq__item"><h2><button><span class="faq__item__button__name">Quem pode concorrer</span></button></h2>
<div class="faq__item__content"><p>Instituições de I&amp;D.</p></div></li></ul>
<div class="single-call__sidebar"><div class="timeline"><ul>
<li><b>17 novembro 2026 (17h)</b><br/>Abertura de candidaturas</li>
<li><b>19 janeiro 2027 (17h)</b><br/>Encerramento das candidaturas</li>
<li><b>A anunciar</b><br/>Resultados provisórios</li></ul></div>
<div class="download_box"><a href="https://myfct.fct.pt/LibDocument/FileDisplay.aspx?EcrypDoctId=ab+c/d=">Aviso</a></div>
</div><a href="https://myfct.fct.pt/RedirectToApplication.aspx?CallId=254">Iniciar candidatura</a>"""


class Fetcher:
    """Open tab: the call, also under call type 2 (Projetos I&D); scheduled tab: empty."""

    def __init__(self, call=CALL):
        self.call = call

    def get(self, url):
        if f"/concursos/{SLUG}/" in url:
            return FetchResult("fresh", self.call.encode()) if self.call else FetchResult("error", error="HTTP 503")
        listed = "tab=open&paged=1" in url and ("type=" not in url or url.endswith("type=2"))
        return FetchResult("fresh", (LISTING if listed else "<div class='content-page__body'></div>").encode())


def source(fetcher=None, now=datetime(2026, 12, 9, tzinfo=UTC)):
    return FCTCalls(fetcher=fetcher or Fetcher(), now=now)


def test_call_page_becomes_a_labelled_open_call():
    [record] = source().fetch()
    assert record.natural_key == f"FCT-{SLUG}" and record.status == "open"
    assert record.programme == "FCT — Projetos I&D" and record.country_scope == "PT"
    assert record.start_date == "2026-11-17T17:00:00+00:00" and record.deadline_date == "2027-01-19T17:00:00+00:00"
    assert record.description.startswith("Resumo\nCandidaturas nas tipologias A0 e A1.")
    assert record.details["eligibility"] == "Instituições de I&D."
    assert record.details["language"] == "pt" and record.data_gaps == []
    assert record.details["apply_url"].endswith("CallId=254")


def test_myfct_document_ids_keep_their_plus_signs():
    [record] = source().fetch()
    assert record.details["document_links"][0]["url"].endswith("EcrypDoctId=ab%2Bc/d=")


def test_a_failed_call_page_is_a_failure_not_an_absence():
    plugin = source(Fetcher(call=None))
    assert plugin.fetch() == []
    assert plugin.failures[0].stage == "fetch" and plugin.partial_reasons


def test_calls_past_their_deadline_are_dropped():
    assert source(now=datetime(2027, 2, 1, tzinfo=UTC)).fetch() == []


# `pdftotext -layout` text of a calendar page: cells are vertically centred on the row's notice date.
CALENDAR = """
                                                                                                     Resultados
 Concursos                                  Aviso de Abertura   Submissão de Candidaturas
                                                                                                     Provisórios


 Programa Restart 4ª Edição                 outubro 2026        01/10/2026 a 13/11/2026              abril 2027



 Concurso de Projetos de Computação
                                            setembro 2026       15/09/2026 a 15/09/2027              a definir
 Avançada - 7ª edição



 Projetos Exploratórios CMU-Portugal        dezembro 2026       dezembro 2026 a janeiro 2027         maio 2027



 SAÚDE + CIÊNCIA: Concurso para
                                            A definir           A definir
 Projetos Exploratórios 2026 (*1)


(*1) Lançamento em articulação com a ACSS.
\f                                                                                                           Envio de
 Programa                                   Aviso de Abertura     Receção de Candidaturas
                                                                                                           relatórios

 ERC-PT Pre-Assessment                      Início em Junho       Aberto em permanência -Até 2 meses       1 mês antes
                                            2023                  antes da deadline do ERC                 da deadline
"""


PDF = "https://www.fct.pt/wp-content/uploads/2026/03/CalendarioConcursosFCT_2026.pdf"


class CalendarFetcher(Fetcher):
    """The listing also links the calendar PDF."""

    def get(self, url):
        if url == PDF:
            return FetchResult("fresh", b"%PDF")
        result = super().get(url)
        return FetchResult("fresh", result.body + f'<a href="{PDF}">Calendário</a>'.encode())


def test_calendar_rows_are_read_from_the_layout_text():
    from external_sources.projects.fct.calls import _calendar_rows

    rows = [(r["title"], r["notice"], r["submission"]) for r in _calendar_rows(CALENDAR)]
    assert rows == [
        ("Programa Restart 4ª Edição", "outubro 2026", "01/10/2026 a 13/11/2026"),
        ("Concurso de Projetos de Computação Avançada - 7ª edição", "setembro 2026", "15/09/2026 a 15/09/2027"),
        ("Projetos Exploratórios CMU-Portugal", "dezembro 2026", "dezembro 2026 a janeiro 2027"),
        ("SAÚDE + CIÊNCIA: Concurso para Projetos Exploratórios 2026", "A definir", "A definir"),
        ("ERC-PT Pre-Assessment", "Início em Junho 2023", "Aberto em permanência -Até 2 meses antes da deadline do ERC")]


def test_calendar_calls_not_listed_and_not_over_are_announced(monkeypatch):
    """Restart ended; Computação Avançada is the listed call; the rest are forthcoming or permanent."""
    from external_sources.projects.fct import calls

    monkeypatch.setattr(calls, "pdf_to_text", lambda body: CALENDAR)
    records = {r.title: r for r in source(CalendarFetcher()).fetch()}
    assert set(records) == {"Concurso de Projetos de Computação Avançada", "Projetos Exploratórios CMU-Portugal",
                            "SAÚDE + CIÊNCIA: Concurso para Projetos Exploratórios 2026", "ERC-PT Pre-Assessment"}
    cmu = records["Projetos Exploratórios CMU-Portugal"]
    assert cmu.natural_key == "FCT-calendario-projetos-exploratorios-cmu-portugal" and cmu.status == "forthcoming"
    assert cmu.source_url == PDF and cmu.details["expected_submission"] == "dezembro 2026 a janeiro 2027"
    assert cmu.data_gaps == [] and records["ERC-PT Pre-Assessment"].status == "open"


def test_an_unreadable_calendar_is_a_failure_and_keeps_the_listed_calls(monkeypatch):
    from external_sources.projects.fct import calls

    def broken(body):
        raise ValueError("not a PDF")

    monkeypatch.setattr(calls, "pdf_to_text", broken)
    plugin = source(CalendarFetcher())
    assert [r.title for r in plugin.fetch()] == ["Concurso de Projetos de Computação Avançada"]
    assert plugin.failures[0].stage == "calendar" and plugin.partial_reasons
