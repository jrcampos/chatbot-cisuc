"""
The project sources. Every package under external_sources/projects/ other than `common` declares
its sources in a module-level `SOURCES` list of `SourceInfo`; adding a source is adding a package.
The licence/attribution metadata is written into `extsrc.source` and shown to the chatbot through
`current.source_freshness`.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from external_sources.core.base import SourcePlugin

PROJECTS_DIR = Path(__file__).resolve().parent.parent


def _no_page(record: Any) -> dict[str, Any] | None:
    return None


def _no_programme_id(record: Any) -> str | None:
    return None


@dataclass(frozen=True)
class SourceInfo:
    """
    One source of project calls.

    build: makes the plugin; called with the keyword arguments `discover_all`, `http` (retrying
        client for API calls) and `fetcher` (cached GET client).
    config_dir: the source's YAML: quality_policy.yaml, programmes.yaml, programme_profiles.yaml,
        document_fields.yaml, document_policy.yaml, verification_policy.yaml.
    record_kind: kind of record stored in `extsrc.record.record_kind`.
    source_page: the record's own page as a citable source ({kind, title, url}), or None.
    programme_id: the source's stable programme id of a record, or None (the label is used).
    """

    name: str
    description: str
    base_url: str
    licence: str
    attribution: str
    build: Callable[..., SourcePlugin]
    config_dir: Path
    record_kind: str
    source_page: Callable[[Any], dict[str, Any] | None] = _no_page
    programme_id: Callable[[Any], str | None] = _no_programme_id


@cache
def sources() -> dict[str, SourceInfo]:
    """name -> SourceInfo of every source package; a duplicate name is an error."""
    found: dict[str, SourceInfo] = {}
    for module in sorted(pkgutil.iter_modules([str(PROJECTS_DIR)]), key=lambda m: m.name):
        if not module.ispkg or module.name == "common":
            continue
        package = importlib.import_module(f"external_sources.projects.{module.name}")
        for info in getattr(package, "SOURCES", []):
            if info.name in found:
                raise ValueError(f"source {info.name!r} declared twice")
            found[info.name] = info
    return found


def source_page(name: str, record: Any) -> dict[str, Any] | None:
    """The record's own page as a citable source, or None (unknown source or no page)."""
    info = sources().get(name)
    return info.source_page(record) if info else None
