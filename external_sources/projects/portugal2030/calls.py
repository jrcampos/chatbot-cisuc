"""
Portugal 2030 calls ("avisos"): the launched avisos that are open or scheduled (the site's avisos
API) and, as forthcoming, the avisos of the annual plan not launched yet whose launch window has not
passed (plan sheets). Only avisos of the objectives in source.yaml `scope` are kept. The text comes from each aviso's PDF (document layer, source.yaml `document_fields`).
Payloads are flattened here: the API's per-document uploader name is never kept.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlencode


from external_sources.core.http_cache import USER_AGENT
from external_sources.projects.common.normalization.transforms import transform
from external_sources.projects.common.source import SpecSource, fold, same_title, words

BASE_URL = "https://portugal2030.pt"

QUERY = BASE_URL + "/wp-json/avisos/query"
DOWNLOAD = BASE_URL + "/wp-json/avisos/download?"
LISTING = BASE_URL + "/avisos/"
PLAN = BASE_URL + "/wp-json/wp/v2/aviso?per_page=100&page={page}"
MEDIA = BASE_URL + "/wp-json/wp/v2/media/{id}?_fields=source_url"
STATES = {7: "open", 6: "forthcoming"}  # estadoAvisoId: Aberto, Agendado
MAX_PAGES = 200
_PLAN_TAGS = ("objectivo", "prioridade", "tipologia_acao", "tipologia_intervencao", "tipologia_operacao")


@transform("pt2030_key")
def pt2030_key(value: Any, ctx: dict[str, Any]) -> str:
    return "PT2030-" + re.sub(r"[^A-Za-z0-9-]+", "-", str(value)).strip("-")


@transform("pt2030_values")
def pt2030_values(value: Any, ctx: dict[str, Any], keys: list[str]) -> list[str] | None:
    """Distinct values of `keys` across a list of dicts, in order."""
    found = [str(row[k]).strip() for row in value if isinstance(row, dict) for k in keys if row.get(k)]
    return list(dict.fromkeys(found)) or None


@transform("pt2030_budget")
def pt2030_budget(value: Any, ctx: dict[str, Any]) -> float | None:
    """Sum of the structure rows' `dotacao`."""
    amounts = [float(row["dotacao"]) for row in value if isinstance(row, dict) and row.get("dotacao")]
    return sum(amounts) or None


def _norm(text: str) -> str:
    return " ".join(words(text))


class Portugal2030Calls(SpecSource):
    """Open, scheduled and planned Portugal 2030 avisos."""

    name = "portugal2030"
    country_scope = "PT"
    language = "pt"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.plan_spec = self.spec("plan")
        catalogue = self.config["programmes"]["programmes"]
        self.brands = {brand: entry["label"] for brand, entry in catalogue.items()}
        self.objectives = [_norm(o) for o in self.config["scope"]["specific_objectives"]]

    def in_scope(self, objectives: list[str]) -> bool:
        return self.keep("research objective (scope)",
                         any(wanted in _norm(o) for o in objectives for wanted in self.objectives))

    def spec_for(self, raw: dict[str, Any]) -> Any:
        return self.plan_spec if raw.get("kind") == "plan" else self.field_spec

    def payloads(self) -> Iterator[tuple[dict[str, Any], str | None]]:
        launched: list[tuple[str, set[str]]] = []  # (title, programmes) of every launched aviso
        for state_id, state in STATES.items():
            for i, item in enumerate(self._avisos(state_id)):
                yield from self.isolated(f"avisos state {state_id} item {i}", self._launched, item, state, launched)
        for sheet in self._plan():
            yield from self.isolated(f"plan sheet {sheet.get('id')}", self._planned, sheet, launched)

    def _launched(self, item: dict[str, Any], state: str,
                  launched: list[tuple[str, set[str]]]) -> Iterator[tuple[dict[str, Any], str | None]]:
        aviso = self._aviso(item, state)
        launched.append((aviso["title"] or "", set(aviso["programmes"])))
        if self.in_scope([row.get("objetivoEspecificoDesignacao") or "" for row in aviso["structure"]]):
            yield aviso, "; ".join(aviso["programmes"]) or "Portugal 2030"

    def _planned(self, sheet: dict[str, Any],
                 launched: list[tuple[str, set[str]]]) -> Iterator[tuple[dict[str, Any], str | None]]:
        acf = sheet.get("acf") or {}
        title = html.unescape((sheet.get("title") or {}).get("rendered") or "")
        programmes = [self.brands.get(fold(b).upper(), b) for b in acf.get("programa") or []]
        if any(same_title(title, t) and p & set(programmes) for t, p in launched):
            self.skip("duplicate")
        elif str(acf.get("data_fim") or "") < self.today.isoformat():
            self.skip("status:closed")
        elif self.in_scope(acf.get("objectivo") or []):
            yield self._plan_item(sheet, acf, title), "; ".join(programmes) or "Portugal 2030"

    def _avisos(self, state_id: int) -> Iterator[dict[str, Any]]:
        for page in range(MAX_PAGES):
            try:
                response = self.http.post(QUERY, data={"estadoAvisoId": state_id, "page": page},
                                          headers={"User-Agent": USER_AGENT})
                response.raise_for_status()
                avisos = response.json().get("avisos") or []
            except Exception as exc:  # noqa: BLE001 — a page failure makes the run partial
                self.fail("fetch", f"avisos state {state_id} page {page}", exc)
                return
            if not avisos:
                return
            yield from avisos

    def _plan(self) -> Iterator[dict[str, Any]]:
        for page in range(1, MAX_PAGES):
            sheets = self.get_json(PLAN.format(page=page))
            if not sheets:
                return
            yield from sheets
            if len(sheets) < 100:
                return

    @staticmethod
    def _aviso(item: dict[str, Any], state: str) -> dict[str, Any]:
        aviso, calendar = item.get("aviso") or {}, item.get("calendario") or {}
        structure = [{k: v for k, v in row.items() if (k.endswith("Designacao") and v) or k == "dotacao"}
                     for row in item.get("estrutura") or []]
        # A regional coordination commission (CCDR) co-funding an aviso is listed like a programme.
        names = [row.get("programaOperacionalDesignacao") or "" for row in structure]
        programmes = list(dict.fromkeys(n for n in names if n and not n.startswith("Comissão")))
        documents = item.get("documentos") or []
        current = max((i for i, d in enumerate(documents) if d.get("tipoDocumentoDesignacao") == "Aviso"), default=-1)
        links = []
        for i, doc in enumerate(documents):
            kind = doc.get("tipoDocumentoDesignacao") or "Documento"
            if kind == "Aviso" and i != current:
                kind = "Versão anterior do aviso"  # republications: only the current one is read
            links.append({"text": f"{kind}: {doc.get('documentoDesignacao')}", "date": doc.get("documentoData"),
                          "url": DOWNLOAD + urlencode({"container": doc.get("container"), "path": doc.get("path"),
                                                       "filename": doc.get("documentoDesignacao")})})
        return {
            "kind": "aviso", "state": state, "code": aviso.get("codigoAviso"), "title": aviso.get("designacaoPT"),
            "title_en": aviso.get("designacaoEN"), "classification": aviso.get("classificacaoAvisoDesignacao"),
            "territorial_instrument": aviso.get("instrumentoTerritorialDesignacao"),
            "instrument_context": aviso.get("contextoAvisoInstrumentoDesignacao"),
            "updated_at": aviso.get("dataUltimaAlteracao"), "published": calendar.get("dataPublicacao"),
            "opens": calendar.get("dataInicio"), "closes": calendar.get("dataFimAtual") or calendar.get("dataFim"),
            "decision_days": calendar.get("tempoMedioDecisaoFinal"), "structure": structure,
            "programmes": programmes, "documents": links, "url": links[current]["url"] if current >= 0 else LISTING,
        }

    def _plan_item(self, sheet: dict[str, Any], acf: dict[str, Any], title: str) -> dict[str, Any]:
        sheet_url = acf.get("pdf")  # a media id, or the sheet's own URL
        if sheet_url and not str(sheet_url).startswith("http"):
            sheet_url = (self.get_json(MEDIA.format(id=sheet_url)) or {}).get("source_url")
        return {
            "kind": "plan", "state": "forthcoming", "code": acf.get("codigo"), "title": title,
            "url": sheet.get("link"), "updated_at": sheet.get("modified"),
            "launch_window": {"from": acf.get("data_inicio"), "to": acf.get("data_fim"),
                              "quarter": acf.get("quadrimestre")},
            "budget": acf.get("df"), "cofinancing_rate": acf.get("comparticipacao"),
            "budget_by_programme": {k[2:]: v for k, v in acf.items() if k.startswith("d_") and v},
            "nature": acf.get("natureza"), "modality": acf.get("modalidade"), "regions": acf.get("nuts"),
            "beneficiaries": acf.get("beneficiario"), "funds": acf.get("fundo"),
            "tags": [tag for key in _PLAN_TAGS for tag in acf.get(key) or []],
            "documents": [{"text": "Ficha do aviso (plano anual)", "url": sheet_url}] if sheet_url else [],
        }
