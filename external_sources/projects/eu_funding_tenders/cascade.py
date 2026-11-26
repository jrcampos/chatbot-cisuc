"""
Cascade pipeline (search type 8): open calls for financial support to third parties, launched by
EU-funded projects. The call texts are written by the organising project, not by the Commission.

One query covers every programme (programme label from config/programmes.yaml, else the portal's
facet label). No detail endpoint: the search payload is the whole record, mapped by
config/fields_cascade.yaml. When the portal description is empty, the call's "further information"
text is used and marked as such.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from external_sources.projects.common.normalization.transforms import transform
from external_sources.projects.common.record import NormalizedRecord
from external_sources.projects.eu_funding_tenders import CONFIG_DIR
from external_sources.projects.eu_funding_tenders.client import PortalSearch

SPEC_PATH = CONFIG_DIR / "fields_cascade.yaml"


@transform("ft_cascade_key")
def ft_cascade_key(value: Any, ctx: dict[str, Any]) -> str | None:
    """The portal's cascade-call id (ccm2Id) as a natural key: '46786367' -> 'FT-CASCADE-46786367'."""
    text = str(value).strip() if value is not None else ""
    return f"FT-CASCADE-{text}" if text else None


class CascadePlugin(PortalSearch):
    """Open / forthcoming cascade-funding calls."""

    name = "ft_cascade"
    SEARCH_TYPE = "8"

    def __init__(self, spec_path: str | Path = SPEC_PATH, **kwargs: Any) -> None:
        super().__init__(spec_path=spec_path, **kwargs)

    def fetch(self) -> list[NormalizedRecord]:
        if self.discover_all:
            self.programme_labels = self.fetch_programme_labels()
        return [self._description_fallback(r) for r in self._fetch_single_query()]

    @staticmethod
    def _description_fallback(record: NormalizedRecord) -> NormalizedRecord:
        """Portal 'description' empty: use the call's 'further information' text, and say so."""
        further = record.details.get("further_information")
        if record.description or not further:
            return record
        return record.model_copy(update={
            "description": further,
            "details": {**record.details, "description_from": "furtherInformation"},
            "field_sources": {**record.field_sources, "description": "api"},
        })
