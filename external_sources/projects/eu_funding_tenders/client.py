"""
Access to the portal's search API, shared by the three pipelines (topics, cascade, external action).

The pipelines differ only in the search type they query and in what they add to the records; the
request format, paging, facet labels, failure isolation and the mapping of a raw result through a
field spec are the same and live here. This is the same search-api platform the portal's own
website uses; apiKey "SEDIA" is the portal's public key, not a secret.

Two things that silently break the API if changed carelessly:
1. Both the `query` and `languages` multipart parts need an explicit Content-Type:
   application/json header. Without it on `query` the API returns HTTP 500; without `languages`
   it returns HTTP 200 with zero results.
2. Every metadata value in a result is a single-element array (`metadata["title"] == ["..."]`):
   field specs unwrap it with the `first` step.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from external_sources.core.base import Failure, SourcePlugin
from external_sources.core.http_cache import USER_AGENT
from external_sources.core.resilience import RetryingHTTP, RetryPolicy, retry_call
from external_sources.projects.common.normalization import apply_spec, dedupe_by_natural_key, load_spec
from external_sources.projects.common.normalization.transforms import first, strip
from external_sources.projects.common.record import NormalizedRecord
from external_sources.projects.common.registry import package_config
from external_sources.projects.common.yamlfile import read_yaml

PORTAL_URL = "https://ec.europa.eu/info/funding-tenders/opportunities/portal"
TOPIC_PAGE = PORTAL_URL + "/screen/opportunities/topic-details/{identifier}"
_PORTAL = re.compile(r"^https://ec\.europa\.eu/info/funding-tenders/opportunities/")


def topic_page_url(record: Any) -> str | None:
    """The portal page of a record (`.../topic-details/<IDENTIFIER>`), or None off-portal."""
    url = str(getattr(record, "source_url", "") or "")
    if "/portal/screen/opportunities/" in url:  # topic-details/<ID>, competitive-calls-cs/<id>, ...
        return url
    if _PORTAL.match(url) and getattr(record, "natural_key", None):
        return TOPIC_PAGE.format(identifier=record.natural_key)
    return None


def source_page(record: Any) -> dict[str, Any] | None:
    url = topic_page_url(record)
    return {"kind": "topic_page", "title": "EU Funding & Tenders Portal topic page", "url": url} if url else None


def programme_id(record: Any) -> str | None:
    raw = getattr(record, "raw", None)
    value = first(raw.get("frameworkProgramme"), {}) if isinstance(raw, dict) else None
    return str(value) if value else None


class PortalSearch(SourcePlugin):
    """
    Base of the portal pipelines. Subclasses set `name`, `SEARCH_TYPE` and `SPEC` (their spec in
    source.yaml's `specs`), and
    implement `fetch()`. Only records whose derived status is in `self.statuses` leave a pipeline
    (`_filter_in_scope`): the search index still flags long-expired calls as open.
    """

    BASE_URL: str = "https://api.tech.ec.europa.eu/search-api/prod/rest/search"
    FACET_URL: str = "https://api.tech.ec.europa.eu/search-api/prod/rest/facet"
    API_KEY: str = "SEDIA"
    PAGE_SIZE: int = 50
    MAX_PAGES: int = 20  # safety cap — 50*20 = 1000 results per query
    SEARCH_TYPE: str
    SPEC: str
    # Whole "request + parse" attempts per page (each request also has its own HTTP retries).
    PAGE_RETRY = RetryPolicy(max_attempts=2, base_delay=5.0, max_delay=30.0)

    def __init__(
        self,
        spec: str | Path | dict[str, Any] | None = None,
        programmes: str | Path | dict[str, Any] | None = None,
        statuses: list[str] | None = None,
        now: datetime | None = None,
        http: RetryingHTTP | None = None,
        discover_all: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        **_: Any,
    ) -> None:
        """
        Args:
            spec: field spec of the pipeline (default: source.yaml's `specs.<SPEC>`).
            programmes: programme ids/labels, status codes and the detail endpoint
                (default: source.yaml's `programmes`).
            statuses: call statuses to fetch, as keys of the config's status_codes map.
                Defaults to open and forthcoming — closed is out of scope.
            now: fixed clock used for status derivation (tests only).
            http: retrying HTTP client (tests inject one with a fake transport). Defaults to
                `requests.post` behind retries, timeouts and a per-host circuit breaker.
            discover_all: also cover programmes the config does not list, labelled from the
                portal's facet endpoint, so a call in an unconfigured programme is never missed.
            sleep: sleep function used between retries (tests: no-op).
        """
        source = package_config("eu_funding_tenders")
        self.config: dict[str, Any] = read_yaml(programmes) if programmes is not None else source["programmes"]
        self.programmes: dict[str, dict[str, str]] = self.config["programmes"]
        self._status_codes: dict[str, str] = self.config["status_codes"]
        self.statuses: list[str] = statuses or ["open", "forthcoming"]
        self.field_spec = load_spec(spec if spec is not None else source["specs"][self.SPEC],
                                    None if spec is not None else f"eu_funding_tenders/source.yaml specs.{self.SPEC}")
        self._now = now
        self.discover_all = discover_all
        self._sleep = sleep
        self._http = http or RetryingHTTP(
            lambda method, url, **kw: requests.post(url, **kw),  # nosec B113: RetryingHTTP sets the timeout
            RetryPolicy(max_attempts=4, base_delay=2.0, max_delay=60.0), sleep=sleep,
        )
        self.failures: list[Failure] = []
        self.partial_reasons: list[str] = []
        self.programme_labels: dict[str, str] = {}

    # ---- requests ---------------------------------------------------------------------------
    def _query(self, status_codes: list[str]) -> dict[str, Any]:
        """Every call of this pipeline's search type with one of `status_codes`."""
        return {"bool": {"must": [{"terms": {"type": [self.SEARCH_TYPE]}}, {"terms": {"status": status_codes}}]}}

    def _post_search(self, query: dict[str, Any], page_number: int, url: str | None = None,
                     paged: bool = True) -> dict[str, Any]:
        """
        POST one search (or facet) request and return its JSON object. Network errors and
        retryable statuses are retried by the HTTP client; a malformed or non-object JSON body
        is retried once more as a whole (it is usually a truncated response).
        """
        params: dict[str, Any] = {"apiKey": self.API_KEY, "text": "***"}
        if paged:
            params.update({"pageSize": self.PAGE_SIZE, "pageNumber": page_number})
        files = {
            "query": (None, json.dumps(query), "application/json"),
            "languages": (None, json.dumps(["en"]), "application/json"),
        }

        def attempt() -> dict[str, Any]:
            response = self._http.post(url or self.BASE_URL, params=params, files=files,
                                       headers={"User-Agent": USER_AGENT})
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError(f"search response is a {type(data).__name__}, not a JSON object")
            return data

        return retry_call(attempt, self.PAGE_RETRY, sleep=self._sleep,
                          describe=f"{self.name} search page {page_number}")

    def _fail(self, stage: str, key: str, exc: BaseException | str, payload: Any = None) -> None:
        failure = (Failure.from_exception(stage, key, exc, payload) if isinstance(exc, BaseException)
                   else Failure(stage, key, exc, payload))
        self.failures.append(failure)
        print(f"[WARN] {self.name}: {stage} failed for {key}: {failure.error[:200]}")

    def _paged_results(self, fetch_page: Callable[[int], dict[str, Any]], scope: str,
                       label: str | None = None, query: Any = None) -> list[dict[str, Any]]:
        """
        Every raw result of a paged search. A page that still fails after its retries is
        recorded (failure + partial reason) and ends this scope only; other scopes go on.
        """
        results: list[dict[str, Any]] = []
        page_number = 1
        total_results = 0
        while page_number <= self.MAX_PAGES:
            if self.stop_requested():
                self.partial_reasons.append(f"{scope}: interrupted before page {page_number}")
                break
            try:
                response = fetch_page(page_number)
                if not isinstance(response, dict):
                    raise ValueError(f"search response is a {type(response).__name__}, not a JSON object")
            except Exception as exc:  # noqa: BLE001 — isolate the failing scope
                self._fail("fetch", f"{scope}:page{page_number}", exc, {"query": query, "page": page_number})
                self.partial_reasons.append(f"{scope}: page {page_number} failed ({type(exc).__name__})")
                break
            page = response.get("results")
            if not isinstance(page, list):
                self._fail("fetch", f"{scope}:page{page_number}",
                           f"schema drift: 'results' is {type(page).__name__}", response)
                self.partial_reasons.append(f"{scope}: page {page_number} had no result list")
                break
            results.extend(page)
            raw_total = response.get("totalResults", 0)
            total_results = raw_total if isinstance(raw_total, int) else 0
            if not page or page_number * self.PAGE_SIZE >= total_results:
                break
            page_number += 1
        else:
            print(
                f"[WARN] {label or scope}: hit MAX_PAGES cap ({self.MAX_PAGES}), "
                f"results may be truncated (total_results={total_results}, collected so far)"
            )
            self.partial_reasons.append(f"{scope}: MAX_PAGES cap ({self.MAX_PAGES}) reached")
        return results

    # ---- programme labels -------------------------------------------------------------------
    def fetch_facet_labels(self, names: tuple[str, ...] = ("frameworkProgramme",)) -> dict[str, dict[str, str]]:
        """facet name -> {raw code -> portal label}, from the facet endpoint ({} on failure).
        Labels are optional decoration: a failure is recorded but never makes the run partial."""
        query = {"bool": {"must": [{"terms": {"type": [self.SEARCH_TYPE]}}]}}
        try:
            data = self._post_search(query, 1, url=self.FACET_URL, paged=False)
        except Exception as exc:  # noqa: BLE001 — labels are optional
            self._fail("fetch", "facet:" + ",".join(names), exc)
            return {}
        labels: dict[str, dict[str, str]] = {}
        for facet in data.get("facets") or []:
            if isinstance(facet, dict) and facet.get("name") in names:
                bucket = labels.setdefault(str(facet["name"]), {})
                for value in facet.get("values") or []:
                    if isinstance(value, dict) and value.get("rawValue"):
                        bucket[str(value["rawValue"])] = re.sub(r"\s+", " ", str(value.get("value") or "")).strip()
        return labels

    def fetch_programme_labels(self) -> dict[str, str]:
        """frameworkProgramme id -> portal label ({} on failure)."""
        return self.fetch_facet_labels().get("frameworkProgramme", {})

    def _label_for(self, programme_id: str) -> str:
        configured = {str(p["id"]): p["label"] for p in self.programmes.values()}
        return configured.get(programme_id) or self.programme_labels.get(programme_id) \
            or f"EU programme {programme_id}".strip()

    def _programme_label(self, result: Any) -> str:
        """Label of a raw result's frameworkProgramme id: config label first, then the facet label."""
        metadata = result.get("metadata") if isinstance(result, dict) else None
        return self._label_for(str(first((metadata or {}).get("frameworkProgramme"), {}) or ""))

    # ---- records ----------------------------------------------------------------------------
    def _safe_record(self, result: Any, programme_label: str) -> NormalizedRecord | None:
        """Normalize one raw result; a failure is recorded with the raw payload, never raised."""
        metadata = result.get("metadata") if isinstance(result, dict) else None
        guess = str(first((metadata or {}).get("identifier"), {}) or (metadata or {}).get("ccm2Id") or "?")
        if not isinstance(metadata, dict):
            self._fail("normalize", guess, "schema drift: result has no 'metadata' object", result)
            return None
        try:
            record = self._record_from_result(result, programme_label)
        except Exception as exc:  # noqa: BLE001 — one bad record never stops the source
            self._fail("normalize", guess, exc, result)
            return None
        if not record.natural_key:
            self._fail("normalize", guess, "empty natural_key after normalization", result)
            return None
        return self._check_required(record)

    @staticmethod
    def _check_required(record: NormalizedRecord) -> NormalizedRecord:
        """Keep a record whose title/source_url is missing, with a placeholder and a gap."""
        gaps = list(record.data_gaps)
        update: dict[str, Any] = {}
        if not record.title:
            update["title"] = record.natural_key
            gaps.append({"field": "title", "kind": "schema_drift",
                         "reason": "title missing in payload; natural key used as placeholder"})
        if not record.source_url:
            gaps.append({"field": "source_url", "kind": "schema_drift", "reason": "url missing in payload"})
        if update or len(gaps) != len(record.data_gaps):
            return record.model_copy(update={**update, "data_gaps": gaps})
        return record

    def _drift_gaps(self, metadata: dict[str, Any]) -> list[dict[str, Any]]:
        """Raw keys the spec neither maps nor ignores: recorded per record, never fatal."""
        unknown = sorted(set(metadata) - self.field_spec.declared_keys() - {"detail"})
        if not unknown:
            return []
        return [{"field": "raw", "kind": "schema_drift", "reason": "unmapped raw keys", "keys": unknown}]

    def _record_from_result(self, result: dict[str, Any], programme_label: str) -> NormalizedRecord:
        """Map one raw API result to a NormalizedRecord via the field spec."""
        metadata = result.get("metadata", {})
        # Same normalization as the spec's natural_key rule ([first, strip]) so
        # the ctx key used by budget matching equals the record's natural_key.
        identifier = first(metadata.get("identifier"), {})
        ctx = {
            "record_type": "call",
            "natural_key": (strip(identifier, {}) if identifier is not None else "") or "",
            "now": self._now or datetime.now(UTC),
        }
        applied = apply_spec(self.field_spec, metadata, ctx)
        by_target = self.field_spec.rules_by_target()
        targets = [*applied["fields"], *(f"details.{k}" for k in applied["details"])]
        detail_meta = metadata.get("detail")
        injected = set(detail_meta.get("_filled_from_detail", []) if isinstance(detail_meta, dict) else [])
        field_sources = {
            target: "detail"
            if by_target.get(target) and by_target[target][0].raw_key in ({"detail"} | injected)
            else "api"
            for target in targets
        }
        defaults: dict[str, Any] = {"natural_key": "", "title": "", "source_url": ""}
        fixed: dict[str, Any] = {
            "record_type": "call",
            "domain": "projects",
            "programme": programme_label,
            "country_scope": "EU",
            "details": applied["details"],
            "raw": metadata,
            "field_sources": field_sources,
            "data_gaps": self._drift_gaps(metadata),
        }
        # Every top-level target the spec produced reaches the record.
        return NormalizedRecord(**{**defaults, **applied["fields"], **fixed})

    def _filter_in_scope(
        self, records: list[NormalizedRecord]
    ) -> tuple[list[NormalizedRecord], dict[str | None, int]]:
        """
        Split records into those whose derived status is in `self.statuses` and a count of the
        dropped ones keyed by derived status (None for records without a status). Order of kept
        records is preserved.
        """
        wanted = set(self.statuses)
        kept: list[NormalizedRecord] = []
        dropped: dict[str | None, int] = {}
        for record in records:
            if record.status in wanted:
                kept.append(record)
            else:
                dropped[record.status] = dropped.get(record.status, 0) + 1
        return kept, dropped

    def _fetch_single_query(self) -> list[NormalizedRecord]:
        """
        Every in-scope call of this search type from one query over all programmes (the
        pipelines that are not split per programme). Resets `failures`/`partial_reasons`.
        """
        self.failures = []
        self.partial_reasons = []
        status_codes = [self._status_codes[s] for s in self.statuses]
        query = self._query(status_codes)
        records: list[NormalizedRecord] = []
        for result in self._paged_results(lambda n: self._post_search(query, n), self.name, query=query):
            record = self._safe_record(result, self._programme_label(result))
            if record is not None:
                records.append(record)
        return self._in_scope(records)

    def _in_scope(self, records: list[NormalizedRecord]) -> list[NormalizedRecord]:
        """`records` without duplicates and without those out of scope, every drop counted (`skip`)."""
        records, duplicates = dedupe_by_natural_key(records)
        self.skip("duplicate", duplicates)
        kept, dropped = self._filter_in_scope(records)
        for status, count in dropped.items():
            self.skip(f"status:{status}", count)
        return kept
