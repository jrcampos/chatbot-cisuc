"""YAML of the plugin's configuration: duplicate keys are an error (a silently overwritten rule is a bug)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class DuplicateKeyError(ValueError):
    pass


class _Loader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys and keeps anchors/aliases."""


def _mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    out: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=False)
        if key in out:
            raise DuplicateKeyError(f"duplicate key {key!r} in mapping")
        out[key] = loader.construct_object(value_node, deep=False)
    return out


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def label(source: str | Path | dict[str, Any]) -> str:
    """How errors name a config: its path, or 'source.yaml section' for a loaded section."""
    return "source.yaml section" if isinstance(source, dict) else str(source)


def read_yaml(source: str | Path | dict[str, Any]) -> Any:
    """A YAML file's content, or `source` itself when it is already loaded (a section of a source.yaml)."""
    if isinstance(source, dict):
        return source
    with open(source, encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader)  # nosec B506: a SafeLoader subclass
