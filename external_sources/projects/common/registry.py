"""
The project sources. Every folder under external_sources/projects/ other than `common` is one source
package described by its source.yaml:

- `sources`: each source it provides (name, plugin class, record kind, description, licence,
  attribution, base_url, and optionally `source_page` and `programme_id`);
- `specs`: its field specs, by name;
- the policies where it differs from common/config/source_defaults.yaml (`programmes`,
  `programme_profiles`, `document_fields`, `document_policy`, `verification_policy`,
  `verification_verdicts`, `quality_policy`): a section's keys replace the default's, the others stay;
- anything else the source's own code reads (e.g. `sites`, `scope`).

Adding a source is adding a folder. The licence/attribution metadata is written into `extsrc.source`
and shown to the chatbot through `current.source_freshness`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from external_sources.core.base import SourcePlugin
from external_sources.projects.common.yamlfile import read_yaml

PROJECTS_DIR = Path(__file__).resolve().parent.parent
DEFAULTS_PATH = Path(__file__).resolve().parent / "config" / "source_defaults.yaml"


def _no_page(record: Any) -> dict[str, Any] | None:
    return None


def _no_programme_id(record: Any) -> str | None:
    return None


def _function(dotted: str) -> Callable[..., Any]:
    module, name = dotted.split(":")
    return getattr(importlib.import_module(module), name)


def _lazy(dotted: str) -> Callable[[Any], Any]:
    """The function "module:name", imported on first call (discovery imports no plugin code)."""
    return lambda record: _function(dotted)(record)


def _page(declared: Any) -> Callable[[Any], dict[str, Any] | None]:
    """`source_page` of a source.yaml: a "module:function", or {kind, title} for the record's source_url
    (`title` may name the record's programme: "{programme} call page")."""
    if declared is None:
        return _no_page
    if isinstance(declared, str):
        return _lazy(declared)

    def page(record: Any) -> dict[str, Any] | None:
        url = getattr(record, "source_url", None)
        title = declared["title"].format_map({"programme": getattr(record, "programme", None) or ""})
        return {"kind": declared.get("kind", "call_page"), "title": title, "url": url} if url else None
    return page


@cache
def _defaults() -> dict[str, Any]:
    return read_yaml(DEFAULTS_PATH)


@cache
def package_config(package: str) -> dict[str, Any]:
    """The source.yaml of the source package `package` (its folder name)."""
    return read_yaml(PROJECTS_DIR / package / "source.yaml")


@dataclass(frozen=True)
class SourceInfo:
    """
    One source of project calls, from its package's source.yaml.

    plugin: "module:Class" of the plugin, built with the keyword arguments `discover_all`, `http`
        (retrying client for API calls) and `fetcher` (cached GET client).
    record_kind: kind of record stored in `extsrc.record.record_kind`.
    source_page: the record's own page as a citable source ({kind, title, url}), or None.
    programme_id: the source's stable programme id of a record, or None (the label is used).
    """

    name: str
    description: str
    base_url: str
    licence: str
    attribution: str
    record_kind: str
    plugin: str
    config: dict[str, Any] = field(repr=False)
    source_page: Callable[[Any], dict[str, Any] | None] = _no_page
    programme_id: Callable[[Any], str | None] = _no_programme_id

    def build(self, **kwargs: Any) -> SourcePlugin:
        return _function(self.plugin)(**kwargs)

    def section(self, name: str) -> dict[str, Any]:
        """The policy `name`: the default's keys, replaced by those the source's source.yaml sets."""
        return {**_defaults()[name], **(self.config.get(name) or {})}



@cache
def sources() -> dict[str, SourceInfo]:
    """name -> SourceInfo of every source package; a duplicate name is an error."""
    found: dict[str, SourceInfo] = {}
    for path in sorted(PROJECTS_DIR.glob("*/source.yaml")):
        config = package_config(path.parent.name)
        for declared in config["sources"]:
            declared = dict(declared)
            if declared["name"] in found:
                raise ValueError(f"source {declared['name']!r} declared twice")
            found[declared["name"]] = SourceInfo(
                **{**declared, "source_page": _page(declared.get("source_page")),
                   "programme_id": _lazy(declared["programme_id"]) if "programme_id" in declared
                   else _no_programme_id},
                config=config)
    return found


def source_page(name: str, record: Any) -> dict[str, Any] | None:
    """The record's own page as a citable source, or None (unknown source or no page)."""
    info = sources().get(name)
    return info.source_page(record) if info else None
