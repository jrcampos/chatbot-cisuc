"""Dump the cisuc_rag collection (text, metadata, stored embeddings) to data/.

Run the baked image locally first (read-only use, loopback only):
  docker run --rm -d --name qu-chroma -p 127.0.0.1:8010:8000 cisuc-chromadb:local
  python3 -m query_understanding.scripts.dump_chroma --port 8010
  docker stop qu-chroma
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]


def main() -> None:
    import chromadb

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--out", default=str(PKG / "data" / "chunks"))
    args = ap.parse_args()
    col = chromadb.HttpClient(host=args.host, port=args.port).get_collection("cisuc_rag")
    n = col.count()
    ids, docs, metas, embs = [], [], [], []
    for off in range(0, n, 500):
        r = col.get(limit=500, offset=off, include=["documents", "metadatas", "embeddings"])
        ids += r["ids"]
        docs += r["documents"]
        metas += r["metadatas"]
        embs += list(r["embeddings"])
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump([{"id": i, "text": d, "metadata": m} for i, d, m in zip(ids, docs, metas)], fh, ensure_ascii=False)
    np.save(args.out + ".npy", np.array(embs, dtype=np.float32))
    print(n, len(ids))


if __name__ == "__main__":
    main()
