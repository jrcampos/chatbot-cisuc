"""
EU Funding & Tenders Portal: one search API, three pipelines by call type.

- ft_portal (topics.py): call topics of every EU programme, with the per-call detail endpoint.
- ft_cascade (cascade.py): cascade-funding calls launched by EU-funded projects.
- ft_europeaid (external_action.py): EU external-action calls for proposals.

client.py holds the search-API access the three share; detail.py the detail endpoint;
transforms.py the field transforms; config/ the field specs and this portal's programme,
document, quality and verification rules.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from external_sources.core.base import SourcePlugin
from external_sources.projects.common.normalization.transforms import first
from external_sources.projects.common.registry import SourceInfo

CONFIG_DIR = Path(__file__).parent / "config"
PORTAL_URL = "https://ec.europa.eu/info/funding-tenders/opportunities/portal"
TOPIC_PAGE = PORTAL_URL + "/screen/opportunities/topic-details/{identifier}"
_PORTAL = re.compile(r"^https://ec\.europa\.eu/info/funding-tenders/opportunities/")
LICENCE = ("EU Funding & Tenders Portal content: (c) European Union, reuse authorised under "
           "Commission Decision 2011/833/EU (CC BY 4.0) with acknowledgement of the source")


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


def _topics(fetcher: Any = None, **kwargs: Any) -> SourcePlugin:
    from external_sources.projects.eu_funding_tenders.topics import TopicsPlugin
    return TopicsPlugin(fetcher=fetcher, **kwargs)


def _cascade(fetcher: Any = None, **kwargs: Any) -> SourcePlugin:
    from external_sources.projects.eu_funding_tenders.cascade import CascadePlugin
    return CascadePlugin(**kwargs)


def _external_action(fetcher: Any = None, **kwargs: Any) -> SourcePlugin:
    from external_sources.projects.eu_funding_tenders.external_action import ExternalActionPlugin
    return ExternalActionPlugin(**kwargs)


_COMMON = {"base_url": PORTAL_URL, "licence": LICENCE, "config_dir": CONFIG_DIR,
           "source_page": source_page, "programme_id": programme_id}

SOURCES = [
    SourceInfo(
        name="ft_portal", record_kind="topic", build=_topics,
        description="EU Funding & Tenders Portal: open and forthcoming call topics (search type 1), "
                    "all programmes, enriched from the per-topic detail endpoint and the linked documents",
        attribution="Source: EU Funding & Tenders Portal (European Commission)", **_COMMON),
    SourceInfo(
        name="ft_cascade", record_kind="cascade_call", build=_cascade,
        description="EU Funding & Tenders Portal: cascade-funding calls (financial support to third "
                    "parties) launched by EU-funded projects (search type 8)",
        attribution="Call text written by the organising EU-funded project (not an EU action); listed on "
                    "the EU Funding & Tenders Portal", **_COMMON),
    SourceInfo(
        name="ft_europeaid", record_kind="external_action_call", build=_external_action,
        description="EU Funding & Tenders Portal: EU external-action calls for proposals "
                    "(grants and twinning, search type 2, formerly EuropeAid)",
        attribution="Source: EU Funding & Tenders Portal / EU external action (European Commission)", **_COMMON),
]
