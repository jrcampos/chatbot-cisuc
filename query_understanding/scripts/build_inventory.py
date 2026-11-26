"""ONE command to (re)build the gazetteer from the corpus that is actually indexed.

  python3 -m query_understanding.scripts.build_inventory                       # from data/chunks.json (Chroma dump)
  python3 -m query_understanding.scripts.build_inventory --chroma-port 8010    # straight from a running Chroma
  python3 -m query_understanding.scripts.build_inventory --check-only --chroma-port 8010   # startup-style staleness check

Writes data/inventory.json atomically (with its manifest) and data/inventory_manifest.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from query_understanding.config import CONFIG_DIR
from query_understanding.gazetteer import build_from_chunks, check_inventory, save

PKG = Path(__file__).resolve().parents[1]


def fetch_chroma(host: str, port: int) -> list[dict]:
    import chromadb
    col = chromadb.HttpClient(host=host, port=port).get_collection("cisuc_rag")
    out = []
    n = col.count()
    for off in range(0, n, 500):
        r = col.get(limit=500, offset=off, include=["documents", "metadatas"])
        out += [{"id": i, "text": d, "metadata": m} for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(PKG / "data" / "chunks.json"))
    ap.add_argument("--chroma-host", default="localhost")
    ap.add_argument("--chroma-port", type=int, default=0)
    ap.add_argument("--out", default=str(PKG / "data" / "inventory.json"))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    chunks = (fetch_chroma(args.chroma_host, args.chroma_port) if args.chroma_port
              else json.loads(Path(args.chunks).read_text(encoding="utf-8")))
    if args.check_only:
        inv = json.loads(Path(args.out).read_text(encoding="utf-8"))
        msgs = check_inventory(inv, [c["metadata"] for c in chunks], on_stale="warn")
        print("STALE: " + "; ".join(msgs) if msgs else "inventory is current")
        raise SystemExit(1 if msgs else 0)
    inv = build_from_chunks(chunks, CONFIG_DIR)
    save(inv, Path(args.out))
    (PKG / "data" / "inventory_manifest.json").write_text(json.dumps(inv["manifest"], indent=1))
    alias_owner: dict[str, set[str]] = {}
    for kind in ("people", "groups", "projects"):
        for e in inv[kind]:
            for a, _k in e["aliases"]:
                alias_owner.setdefault(a, set()).add(e["id"])
    shared = {a: ids for a, ids in alias_owner.items() if len(ids) > 1}
    stats = {
        "manifest": inv["manifest"],
        "aliases_total": len(alias_owner),
        "aliases_per_kind": dict(Counter(k for kind in ("people", "groups", "projects")
                                         for e in inv[kind] for _a, k in e["aliases"])),
        "ambiguous_aliases": len(shared),
        "ambiguous_alias_examples": {a: sorted(ids) for a, ids in list(shared.items())[:15]},
        "projects_with_programme": sum(1 for p in inv["projects"] if p["programmes"]),
        "projects_per_programme": dict(Counter(pr for p in inv["projects"] for pr in p["programmes"]).most_common()),
        "people_per_group": dict(Counter(p["group"] for p in inv["people"])),
        "first_names_shared": dict(Counter(e["name"].split()[0] for e in inv["people"]).most_common(8)),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    (PKG / "results" / "inventory_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
