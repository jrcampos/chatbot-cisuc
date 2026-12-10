"""
The record every project source produces: one funding call or project in a common shape,
whatever the source's native schema. `record_hash` identifies its content for change tracking.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field


class NormalizedRecord(BaseModel):
    """
    A single funding record (a project or a call) normalized to a common
    shape, regardless of which source it came from.

    `raw` always carries the untouched original payload from the source —
    nothing is lost even when a source has fields this model doesn't cover.

    Date fields hold ISO-8601 UTC strings (`YYYY-MM-DDTHH:MM:SS+00:00`) when
    the plugin's field spec normalizes them (F&T Portal does); `details` holds
    prepared extras (cleaned text, parsed structures, link lists) that have no
    dedicated top-level field; `raw` remains the untouched source payload.

    `source_updated_at` is the source's own "last indexed/updated" timestamp
    (ISO UTC), used for change detection. `field_sources` maps a field
    (`description`, `details.publication_date`, ...) to where its value came
    from (`api`, `detail`, or `document:<doc_id>`). `data_gaps` lists what
    could not be filled or disagrees, as `{"field", "kind", "reason", ...}`
    dicts.
    """

    natural_key: str
    record_type: Literal["project", "call"]
    domain: str
    programme: str | None = None
    country_scope: str | None = None
    title: str
    description: str | None = None
    status: str | None = None
    funding_amount: float | None = None
    start_date: str | None = None
    deadline_date: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    source_url: str
    source_updated_at: str | None = None
    field_sources: dict[str, str] = Field(default_factory=dict)
    data_gaps: list[dict[str, Any]] = Field(default_factory=list)
    raw: dict[str, Any]


_HASH_EXCLUDE = {"raw", "field_sources", "data_gaps"}
# Annotations derived from the values (with run timestamps), not content.
_DETAILS_EXCLUDE = ("sources", "verification")


def record_hash(record: NormalizedRecord) -> str:
    """sha256 over the record's normalised content (excludes raw/provenance/gaps/annotations)."""
    payload = record.model_dump(exclude=_HASH_EXCLUDE)
    payload["details"] = {k: v for k, v in payload.get("details", {}).items() if k not in _DETAILS_EXCLUDE}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
