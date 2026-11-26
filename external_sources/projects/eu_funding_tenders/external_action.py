"""
External-action pipeline (search type 2): EU external-action calls for proposals.

Grants and twinning calls (frameworkProgramme 111111, "EU External Action - Prospect", formerly
EuropeAid). One query, every status in scope; expired calls the index still flags open are dropped
by the derived status. Mapped by config/fields_external_action.yaml.

The payload has no description: the call texts are the published documents (guidelines for
applicants, twinning fiche), kept as `details.publication_documents` so the document pipeline can
read them. Coded facets (contract type, geographical zones, programme division) are decoded from
the portal's facet endpoint into `*_label(s)` details; the codes are kept as well.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from external_sources.projects.common.normalization.transforms import transform
from external_sources.projects.common.record import NormalizedRecord
from external_sources.projects.eu_funding_tenders import CONFIG_DIR
from external_sources.projects.eu_funding_tenders.client import PortalSearch

SPEC_PATH = CONFIG_DIR / "fields_external_action.yaml"
_FACETS = ("frameworkProgramme", "contractType", "geographicalZones", "programmeDivisionProspect")


@transform("ft_publication_documents")
def ft_publication_documents(value: Any, ctx: dict[str, Any]) -> list[dict[str, Any]] | None:
    """
    The JSON string of published documents as `[{text, url, type, language, published_at}]`
    (`text`/`url` so the document pipeline discovers them like any other link list).
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, list):
        return None
    out: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict) or not str(item.get("docUrl") or "").strip():
            continue
        published = str(item.get("finalPublicDocDate") or "").strip()
        match = re.match(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})", published)
        out.append({
            "text": str(item.get("nameDoc") or "").strip(),
            "url": str(item["docUrl"]).strip(),
            "type": str(item.get("typeDoc") or "").strip().lower() or None,
            "language": str(item.get("languageDoc") or "").strip() or None,
            # The portal gives a Brussels local time without zone; kept as written.
            "published_at": f"{match.group(1)}T{match.group(2)}" if match else (published or None),
        })
    return out or None


@transform("ft_strip_label")
def ft_strip_label(value: Any, ctx: dict[str, Any]) -> str | None:
    """Text without a leading ':' separator ('  :  Ministry of ...' -> 'Ministry of ...')."""
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value)).strip().lstrip(":").strip()
    return text or None


class ExternalActionPlugin(PortalSearch):
    """Open / forthcoming EU external-action calls for proposals."""

    name = "ft_europeaid"
    SEARCH_TYPE = "2"

    def __init__(self, spec_path: str | Path = SPEC_PATH, **kwargs: Any) -> None:
        super().__init__(spec_path=spec_path, **kwargs)
        self.facet_labels: dict[str, dict[str, str]] = {}

    def fetch(self) -> list[NormalizedRecord]:
        # Facet labels are fetched once before the search; programme labels come from them too.
        self.facet_labels = self.fetch_facet_labels(_FACETS) if self.discover_all else {}
        self.programme_labels = self.facet_labels.get("frameworkProgramme", {})
        return [self._decode(r) for r in self._fetch_single_query()]

    def _decode(self, record: NormalizedRecord) -> NormalizedRecord:
        """Facet codes to labels; a missing description becomes a `source_absent` gap."""
        details = dict(record.details)
        contract = self.facet_labels.get("contractType", {}).get(str(details.get("contract_type_code") or ""))
        if contract:
            details["contract_type"] = contract
        zones = self.facet_labels.get("geographicalZones", {})
        names = [zones[c] for c in details.get("geographical_zone_codes") or [] if c in zones]
        if names:
            details["geographical_zones"] = names
        division = self.facet_labels.get("programmeDivisionProspect", {}).get(
            str(details.get("programme_division_code") or ""))
        if division:
            details["programme_division"] = division
        if not record.description:
            record = record.model_copy(update={"data_gaps": [*record.data_gaps, {
                "field": "description", "kind": "source_absent",
                "reason": "type-2 search payload has no description; see details.publication_documents",
            }]})
        return record.model_copy(update={"details": details})
