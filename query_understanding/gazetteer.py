"""Dynamic gazetteer: the entity inventory + alias index is DERIVED from the same
chunks that are loaded into Chroma (text + metadata), so new people/projects/
groups appear automatically after the next preprocessing run - no manual edit.

- people   = distinct Entity_Name of type=researcher_profile; canonical id from the
             "**Id:**" line (fallback: slug), known aliases from "**Aliases / Known As:**",
             group from the "Research Groups" block.
- projects = distinct Entity_Name of type=research_project; id from "**Project ID:**",
             period and "Funded By" (-> programmes) from the record text.
- groups   = distinct "Group: X" Document_Title of type=research_group; full names
             harvested from the profiles' "Name (ACR)" lines.
The inventory carries a MANIFEST (counts + hashes of the corpus and of the entity
set). ``check_inventory`` compares it with a live fingerprint at startup.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .inventory import (
    generate_person_aliases,
    generate_project_aliases,
    match_programmes,
)
from .text import normalize

BUILDER_VERSION = "gazetteer-2"
_ID = re.compile(r"\*\*Id:\*\*\s*(\d+)")
_PID = re.compile(r"\*\*Project ID:\*\*\s*(\d+)")
_ALIASES = re.compile(r"\*\*Aliases / Known As:\*\*\s*(.+)")
_GROUP_LINE = re.compile(r"-\s*\*\*(.+?)\s*\(([A-Za-z]{2,6})\):\*\*")
_PERIOD = re.compile(r"\*\*Period:\*\*\s*(.+)")
_FUNDED = re.compile(r"\*\*Funded By:\*\*\s*(.*)")


class StaleInventoryError(RuntimeError):
    pass


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", normalize(s)).strip("-")[:60] or "x"


_DEFAULT_KEYS = {"researcher_profile": ("Entity_Name", ""), "research_project": ("Entity_Name", ""),
                 "research_group": ("Document_Title", "Group: ")}


def entity_keys(metas: list[dict[str, Any]], registry: dict[str, Any] | None = None) -> list[str]:
    """Sorted '<type>|<name>' keys of every entity record present in the store."""
    keys = set()
    if registry:
        for etype, spec in registry.items():
            prefix = spec.get("name_prefix", "")
            for m in metas:
                v = m.get(spec["name_field"])
                if v and _matches(m, spec["match"]) and _ws(str(v)).startswith(prefix):
                    keys.add(f"{etype}|{_ws(str(v))}")
        return sorted(keys)
    for m in metas:
        t = m.get("type")
        if t in _DEFAULT_KEYS:
            f, prefix = _DEFAULT_KEYS[t]
            v = m.get(f)
            if v and _ws(str(v)).startswith(prefix):
                keys.add(f"{t}|{_ws(str(v))}")
    return sorted(keys)


def fingerprint(chunks: list[dict[str, Any]], registry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Corpus + entity-set fingerprint. Needs only ids, texts and metadata."""
    metas = [c["metadata"] for c in chunks]
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c["id"]):
        h.update(c["id"].encode())
        h.update(hashlib.sha1(c["text"].encode("utf-8")).digest())
    keys = entity_keys(metas, registry)
    counts: dict[str, int] = defaultdict(int)
    for m in metas:
        counts[m.get("type", "?")] += 1
    return {"n_chunks": len(chunks), "chunks_per_type": dict(sorted(counts.items())),
            "corpus_sha256": h.hexdigest(), "n_entities": len(keys),
            "entity_set_sha256": hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()}


def _matches(meta: dict[str, Any], match: dict[str, Any]) -> bool:
    return all(str(meta.get(k)) == str(v) for k, v in match.items())


def _attr(spec: Any, blob: str) -> str | None:
    rx, lower = (spec["regex"], spec.get("lower", False)) if isinstance(spec, dict) else (spec, False)
    m = re.search(rx, blob)
    if not m:
        return None
    v = m.group(1).strip()
    return v.lower() if lower else v


def build_from_chunks(chunks: list[dict[str, Any]], config: Path | dict[str, Any]) -> dict[str, Any]:
    """Build the inventory for EVERY entity type in the registry (config/entities.yaml)."""
    from .config import load_config
    t0 = time.perf_counter()
    cfg = config if isinstance(config, dict) else load_config(config)
    registry = cfg["entity_types"]
    programmes = cfg.get("_lists", {}).get("programme", [])
    all_text = None
    inv: dict[str, Any] = {}
    seen_ids: set[str] = set()

    def unique(cid: str) -> str:
        base, k = cid, 2
        while cid in seen_ids:
            cid, k = f"{base}-{k}", k + 1
        seen_ids.add(cid)
        return cid

    for etype, spec in registry.items():
        prefix = spec.get("name_prefix", "")
        texts: dict[str, list[str]] = defaultdict(list)
        raw_name: dict[str, str] = {}
        for c in chunks:
            m = c["metadata"]
            raw = m.get(spec["name_field"])
            if not raw or not _matches(m, spec["match"]):
                continue
            raw = _ws(str(raw))
            if prefix and not raw.startswith(prefix):
                continue
            name = raw[len(prefix):].strip()
            texts[name].append(c["text"])
            raw_name[name] = raw
        lookup: dict[str, str] = {}
        if spec.get("name_lookup_regex"):
            if all_text is None:
                all_text = "\n".join(c["text"] for c in chunks)
            for full, key in re.findall(spec["name_lookup_regex"], all_text):
                lookup.setdefault(key.lower(), _ws(full))
        items = []
        for name in sorted(texts):
            blob = "\n".join(texts[name])
            mid = re.search(spec["id_regex"], blob) if spec.get("id_regex") else None
            kind = spec["aliases"]
            e: dict[str, Any] = {"type": etype, "name": name, "entity_name": raw_name[name] if prefix else name}
            if kind == "acronym_name":
                key = name.lower()
                e["id"] = unique(f"{etype}:{mid.group(1) if mid else _slug(key)}")
                e["acronym"] = name.upper()
                e["name"] = lookup.get(key, name)
                aliases = [(normalize(e["name"]), "group_name"), (key, "acronym")]
                aliases += [(normalize(a), "group_name") for a in (spec.get("extra_aliases") or {}).get(key, [])]
                e["aliases"] = list(dict.fromkeys(aliases))
            else:
                e["id"] = unique(f"{etype}:{mid.group(1) if mid else _slug(name)}")
                if kind == "person":
                    known = []
                    if spec.get("known_aliases_regex") and (ma := re.search(spec["known_aliases_regex"], blob)):
                        known = [a.strip() for a in ma.group(1).split(",") if a.strip() and a.strip().lower() != "none"]
                    e["aliases"] = generate_person_aliases(name, known)
                elif kind == "titled":
                    e["aliases"] = generate_project_aliases(name)
                else:
                    e["aliases"] = [(normalize(name), "full")]
            for a, aspec in (spec.get("attributes") or {}).items():
                e[a] = _attr(aspec, blob)
            if "period" in e:
                years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})-\d{2}-\d{2}", e.get("period") or "")]
                e["start_year"] = years[0] if years else None
                e["end_year"] = years[1] if len(years) > 1 else None
            if spec.get("programme_from"):
                e["programmes"] = match_programmes(e.get(spec["programme_from"]) or "", programmes)
            items.append(e)
        inv[spec["collection"]] = items
    inv["programmes"] = [{"id": p["id"], "type": "programme", "name": p["name"]} for p in programmes]
    inv["manifest"] = {"builder": BUILDER_VERSION, "source": fingerprint(chunks, registry),
                       "counts": {spec["collection"]: len(inv[spec["collection"]]) for spec in registry.values()}
                       | {"programmes": len(programmes)},
                       "registry_sha256": hashlib.sha256(json.dumps(registry, sort_keys=True).encode()).hexdigest(),
                       "build_seconds": round(time.perf_counter() - t0, 3)}
    return inv


def check_inventory(inv: dict[str, Any], live_metas: list[dict[str, Any]], on_stale: str = "fail",
                    registry: dict[str, Any] | None = None) -> list[str]:
    """Startup check: does the inventory describe the entities currently in the store?

    live_metas = metadata of every chunk in the collection (Chroma get(include=['metadatas'])).
    on_stale: 'fail' -> raise StaleInventoryError; 'warn' -> return messages.
    """
    man = inv.get("manifest")
    if not man:
        msgs = ["inventory has no manifest (built by the old builder)"]
    else:
        if registry is None:
            from .rules import _cfg
            registry = _cfg(None)["entity_types"]
        keys = entity_keys(live_metas, registry)
        live = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
        msgs = []
        if live != man["source"]["entity_set_sha256"]:
            msgs.append(f"entity set changed: inventory has {man['source']['n_entities']} entities, store has {len(keys)}")
        if len(live_metas) != man["source"]["n_chunks"]:
            msgs.append(f"chunk count changed: {man['source']['n_chunks']} -> {len(live_metas)}")
    if msgs and on_stale == "fail":
        raise StaleInventoryError("; ".join(msgs) + " - rebuild with: python3 -m query_understanding.scripts.build_inventory")
    return msgs


def save(inv: dict[str, Any], path: Path) -> None:
    """Atomic write (tmp + rename) so a reader never sees a half-written inventory."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(inv, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
