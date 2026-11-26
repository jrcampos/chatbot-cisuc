"""Ollama embedding client (same model as production RAG) with an on-disk cache.

The cache is a .npz keyed by sha1(text); no pickle. The Ollama URL comes from
the environment (OLLAMA_URL), defaulting to the local daemon for the prototype.
"""
from __future__ import annotations

import hashlib
import itertools
import os
import time
from pathlib import Path

import numpy as np
import requests

MODEL = os.environ.get("QU_EMBED_MODEL", "paraphrase-multilingual:278m-mpnet-base-v2-fp16")


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Embedder:
    def __init__(self, cache_path: Path, url: str | None = None, model: str = MODEL) -> None:
        self.url = (url or os.environ.get("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.model = model
        self.cache_path = cache_path
        self.cache: dict[str, np.ndarray] = {}
        if cache_path.exists():
            with np.load(cache_path) as z:
                self.cache = {k: z[k] for k in z.files}
        self.latencies_ms: list[float] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if _key(t) not in self.cache]
        for i in range(0, len(missing), 32):
            batch = missing[i:i + 32]
            t0 = time.perf_counter()
            r = requests.post(f"{self.url}/api/embed", json={"model": self.model, "input": batch}, timeout=120)
            r.raise_for_status()
            self.latencies_ms.append((time.perf_counter() - t0) * 1000 / len(batch))
            for t, v in zip(batch, r.json()["embeddings"]):
                self.cache[_key(t)] = np.asarray(v, dtype=np.float32)
        if missing:
            self.save()
        return np.stack([self.cache[_key(t)] for t in texts]) if texts else np.zeros((0, 768), np.float32)

    def time_single(self, text: str) -> float:
        """Uncached single-query latency (ms) - what the orchestrator would pay."""
        t0 = time.perf_counter()
        r = requests.post(f"{self.url}/api/embed", json={"model": self.model, "input": [text]}, timeout=120)
        r.raise_for_status()
        return (time.perf_counter() - t0) * 1000

    def save(self) -> None:
        np.savez(self.cache_path, **self.cache)


class HashEmbedder:
    """Deterministic offline embedder (signed feature hashing of words + word bigrams).
    For tests and air-gapped dry runs of the retraining workflow; NOT the production model."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        from .text import normalize
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            toks = normalize(t).split()
            feats = toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]
            for f in feats:
                h = int(hashlib.sha1(f.encode()).hexdigest(), 16)
                out[r, h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            n = np.linalg.norm(out[r])
            out[r] = out[r] / n if n else out[r]
            out[r, 0] += 1e-6
        return out
