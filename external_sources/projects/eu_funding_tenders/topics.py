"""
Topics pipeline (search type 1): the open and forthcoming call topics of every EU programme.

One paged query per programme in source.yaml's `programmes`, plus (with `discover_all`) one query for
every programme the config does not list. Raw results are mapped by source.yaml's `topics` spec:
every raw key is either mapped or explicitly ignored, and the untouched payload stays in `raw`.

Detail step: given a `fetcher`, every in-scope topic is also looked up on the per-call detail
endpoint (conditional-GET cached, see detail.py). Its payload is injected as a `detail` raw key and
mapped by the same spec; failures become `data_gaps` entries. Each record's `field_sources` labels
every populated field as "api" or "detail".

Scope is enforced at fetch time: the search index still flags many long-expired call-family
records as open/forthcoming; the spec's `derive_status` turns them into "closed" and `fetch()`
drops them.
"""

from __future__ import annotations

from typing import Any

from external_sources.core.http_cache import CachedFetcher
from external_sources.projects.common.record import NormalizedRecord
from external_sources.projects.eu_funding_tenders.client import PortalSearch
from external_sources.projects.eu_funding_tenders.detail import EXTRA_DETAIL_KEYS, DetailEnricher, fill_from_detail



class TopicsPlugin(PortalSearch):
    """Open/forthcoming call topics for every programme, enriched from the detail endpoint."""

    name = "ft_portal"
    SEARCH_TYPE = "1"
    SPEC = "topics"

    def __init__(self, fetcher: CachedFetcher | None = None,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.detail_enricher: DetailEnricher | None = \
            DetailEnricher(fetcher, **self.config["detail"]) if fetcher is not None else None

    def _build_query(self, programme_id: str, status_codes: list[str]) -> dict[str, Any]:
        """Topics of one framework programme with one of `status_codes`."""
        query = self._query(status_codes)
        query["bool"]["must"].append({"terms": {"frameworkProgramme": [programme_id]}})
        return query

    def _fetch_page(self, programme_id: str, status_codes: list[str], page_number: int) -> dict[str, Any]:
        """One paginated request for one programme."""
        return self._post_search(self._build_query(programme_id, status_codes), page_number)

    def _add_detail(self, records: list[NormalizedRecord]) -> list[NormalizedRecord]:
        """Enrich every in-scope record from the detail endpoint; failures become data_gaps."""
        assert self.detail_enricher is not None
        enriched: list[NormalizedRecord] = []
        for position, record in enumerate(records):
            if self.stop_requested():
                self.partial_reasons.append(
                    f"detail: interrupted after {position} of {len(records)} records")
                enriched.extend(records[position:])
                break
            try:
                enriched.append(self._detail_one(record))
            except Exception as exc:  # noqa: BLE001 — keep the search-only record
                self._fail("detail", record.natural_key, exc)
                record.data_gaps.append({"field": "detail", "kind": "detail_error",
                                         "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
                enriched.append(record)
        return enriched

    def _detail_one(self, record: NormalizedRecord) -> NormalizedRecord:
        """One record enriched from the detail endpoint; unavailable detail becomes a gap."""
        assert self.detail_enricher is not None
        result = self.detail_enricher.fetch(record.natural_key)
        if result.payload is None:
            record.data_gaps.append(
                {"field": "detail", "kind": "detail_unavailable",
                 "reason": result.status, "error": result.error}
            )
            return record
        filled, injected = fill_from_detail(record.raw, result.payload)
        extras: dict[str, Any] = {k: result.payload[k] for k in EXTRA_DETAIL_KEYS if k in result.payload}
        extras["_filled_from_detail"] = injected
        rebuilt = self._record_from_result({"metadata": {**filled, "detail": extras}}, record.programme or "")
        if result.status == "error":
            rebuilt.data_gaps.append(
                {"field": "detail", "kind": "detail_stale",
                 "reason": "refresh failed, cached copy used", "error": result.error}
            )
        return self._check_required(rebuilt)

    def fetch(self) -> list[NormalizedRecord]:
        """
        Every open/forthcoming topic: each configured programme paged until all results are
        collected or MAX_PAGES is hit, then (with `discover_all`) the unconfigured programmes.
        Duplicates and out-of-scope records are dropped, then the detail step runs.

        Failures never abort the run: a page that fails after its retries ends that programme
        only (`partial_reasons`), a result that cannot be normalized is recorded with its raw
        payload (`failures`), and unmapped raw keys become `schema_drift` gaps.
        """
        self.failures = []
        self.partial_reasons = []
        status_codes = [self._status_codes[s] for s in self.statuses]
        records: list[NormalizedRecord] = []

        for programme_key, programme in self.programmes.items():
            def programme_page(number: int, pid: str = programme["id"]) -> dict[str, Any]:
                return self._fetch_page(pid, status_codes, number)

            query = self._build_query(programme["id"], status_codes)
            for result in self._paged_results(programme_page, programme_key, programme["label"], query):
                record = self._safe_record(result, programme["label"])
                if record is not None:
                    records.append(record)

        if self.discover_all:
            self.programme_labels = self.fetch_programme_labels()
            known = [str(p["id"]) for p in self.programmes.values()]
            query = self._query(status_codes)
            query["bool"]["must_not"] = [{"terms": {"frameworkProgramme": known}}]
            for result in self._paged_results(lambda n: self._post_search(query, n),
                                              "unconfigured_programmes", query=query):
                record = self._safe_record(result, self._programme_label(result))
                if record is not None:
                    records.append(record)

        records = self._in_scope(records)
        if self.detail_enricher is not None:
            records = self._add_detail(records)
        return records
