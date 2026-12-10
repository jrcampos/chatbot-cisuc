"""
Per-call detail endpoint of the portal (`detail:` in source.yaml's `programmes`).

The detail JSON carries the same content as the search index under different names and plain
(non-array) values. `DetailEnricher` fetches and unwraps one payload; `fill_from_detail` injects
only what the search metadata lacks, as single-element lists, so the topics field spec
(source.yaml's `topics` spec) maps both payloads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from external_sources.core.http_cache import CachedFetcher

# search key -> detail key
DETAIL_TO_SEARCH: dict[str, str] = {
    "descriptionByte": "description",
    "topicConditions": "conditions",
    "supportInfo": "supportInfo",
    "sepTemplate": "sepTemplate",
    "budgetOverview": "budgetOverviewJSONItem",
    "latestInfos": "latestInfos",
    "links": "links",
    "actions": "actions",
    "keywords": "keywords",
    "tags": "tags",
    "callTitle": "callTitle",
    "callIdentifier": "callIdentifier",
    "allowPartnerSearch": "allowPartnerSearch",
    "title": "title",
    "identifier": "identifier",
}

# Detail-only keys stored (untransformed) under metadata["detail"].
EXTRA_DETAIL_KEYS = ("publicationDateLong", "sme", "topicMGAs")

_JSON_KEYS = {"budgetOverview", "latestInfos", "links", "actions"}
_LIST_KEYS = {"keywords", "tags"}


def _is_empty(value: Any) -> bool:
    """True for None, "", [], {}, "[]" and lists whose items are all empty."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() in ("", "[]")
    if isinstance(value, (list, tuple)):
        return all(_is_empty(item) for item in value)
    if isinstance(value, dict):
        return not value
    return False


def _to_search_shape(search_key: str, value: Any) -> list[Any] | None:
    """Wrap a detail value as a search-shaped list; None when nothing usable."""
    if _is_empty(value):
        return None
    if search_key in _LIST_KEYS and isinstance(value, list):
        items = [str(v) for v in value if not _is_empty(v)]
        return items or None
    if search_key in _JSON_KEYS and isinstance(value, (dict, list)):
        return [json.dumps(value, ensure_ascii=False)]
    if isinstance(value, bool):
        return [str(value).lower()]
    if isinstance(value, str):
        return [value]
    if isinstance(value, (dict, list)):
        return [json.dumps(value, ensure_ascii=False)]
    return [str(value)]


def fill_from_detail(
    metadata: dict[str, Any], payload: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Return (new metadata, injected search keys); inputs are never mutated."""
    filled = dict(metadata)
    injected: list[str] = []
    for search_key, detail_key in DETAIL_TO_SEARCH.items():
        if not _is_empty(metadata.get(search_key)):
            continue
        wrapped = _to_search_shape(search_key, payload.get(detail_key))
        if wrapped is None:
            continue
        filled[search_key] = wrapped
        injected.append(search_key)
    return filled, injected


@dataclass
class DetailResult:
    """Outcome of one detail lookup."""

    status: str  # fresh | not_modified | not_found | error | invalid
    payload: dict[str, Any] | None
    error: str | None = None


class DetailEnricher:
    """Fetch and unwrap one item's detail payload."""

    def __init__(
        self,
        fetcher: CachedFetcher,
        url_template: str,
        root_key: str | None = None,
        keep_keys: list[str] | None = None,
    ) -> None:
        """
        Args:
            fetcher: cached HTTP fetcher.
            url_template: URL with `{identifier}` and/or `{identifier_lower}`.
            root_key: key wrapping the payload in the response (e.g. "TopicDetails").
            keep_keys: if given, only these payload keys are kept (avoids storing
                large text that the search payload already carries).
        """
        self.fetcher = fetcher
        self.url_template = url_template
        self.root_key = root_key
        self.keep_keys = keep_keys

    def url_for(self, identifier: str) -> str:
        """Build the detail URL for `identifier`."""
        return self.url_template.format(
            identifier=identifier, identifier_lower=identifier.lower()
        )

    def fetch(self, identifier: str) -> DetailResult:
        """Fetch the detail payload for `identifier`; never raises."""
        result = self.fetcher.get(self.url_for(identifier))
        if result.body is None:
            return DetailResult(result.status, None, result.error)
        try:
            data = json.loads(result.body)
        except ValueError as exc:
            return DetailResult("invalid", None, f"invalid JSON: {exc}")
        payload = data.get(self.root_key) if self.root_key and isinstance(data, dict) else data
        if not isinstance(payload, dict):
            return DetailResult("invalid", None, "unexpected payload shape")
        if self.keep_keys is not None:
            payload = {k: payload[k] for k in self.keep_keys if k in payload}
        return DetailResult(result.status, payload, result.error)
