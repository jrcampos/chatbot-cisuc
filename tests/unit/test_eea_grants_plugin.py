"""Unit tests for the EEA Grants Portugal source: listing and Drupal call page (no network)."""

from datetime import UTC, datetime

from external_sources.core.http_cache import FetchResult
from external_sources.projects.eea_grants.calls import EEAGrantsCalls

PATH = "/pt/portugal/programmes/blue-growth/calls/blue-research"
LISTING = f'<ul><li><a href="{PATH}">Investigação Azul</a></li><li><a href="/pt/portugal">x</a></li></ul>'
CALL = """<h1>Investigação e Inovação para uma Economia Azul</h1>
<article class="node node--type-call node--view-mode-full"><div class="node__content">
<div class="field field--name-field-body"><div class="field__item"><p>O Aviso 4 visa reforçar a investigação.</p></div></div>
<div class="field field--name-field-code field--label-inline"><div class="field__label">Número</div><div class="field__item">4</div></div>
<div class="field field--name-field-date field--label-inline"><div class="field__label">Prazo</div>
  <div class="field__item"><time datetime="2027-02-16T10:44:30Z">16/02/2027</time></div></div>
<div class="field field--name-field-budget"><div class="field__label">Montante</div><div class="field__item" content="20683101.00">€20,683,101</div></div>
<div class="field field--name-field-website"><div class="field__item"><a href="https://balcaofundosue.pt">aqui</a></div></div>
<div class="field field--name-field-programmes"><div class="field__label">Programa</div><ul><li>Crescimento Azul</li></ul></div>
<div class="field field--name-field-partners"><ul><li>Research Council of Norway</li><li>Rannís</li></ul></div>
<div class="field field--name-field-media-downloads"><div class="field__item"><article class="media"><h3>Texto do aviso</h3>
  <div class="field field--name-field-date field__item"><time datetime="2026-12-03T11:17:00Z">03/12/2026</time></div>
  <div class="field field--name-field-taxonomy-language field__item">PT</div>
  <a href="/pt/downloads/media/file/1/2/aviso.pdf">Descarregar PDF</a></article></div></div>
</div></article>"""


class Fetcher:
    def get(self, url):
        if url.endswith(PATH):
            return FetchResult("fresh", CALL.encode())
        return FetchResult("fresh", (LISTING if "page=0" in url else "<ul></ul>").encode())


def test_call_node_fields_become_the_record():
    [record] = EEAGrantsCalls(fetcher=Fetcher(), now=datetime(2026, 12, 9, tzinfo=UTC)).fetch()
    assert record.natural_key == "EEA-PT-blue-growth-blue-research" and record.status == "open"
    assert record.programme == "EEA Grants Portugal — Crescimento Azul" and record.country_scope == "PT"
    assert record.deadline_date == "2027-02-16" and record.funding_amount == 20_683_101
    assert record.description == "O Aviso 4 visa reforçar a investigação."
    assert record.details["donor_partners"] == ["Research Council of Norway", "Rannís"]
    assert record.details["apply_url"] == "https://balcaofundosue.pt" and record.details["call_number"] == "4"
    assert record.details["document_links"] == [
        {"text": "Texto do aviso", "url": "https://eeagrants.org/pt/downloads/media/file/1/2/aviso.pdf", "language": "PT"}]
    assert record.data_gaps == []
