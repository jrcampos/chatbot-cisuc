"""The ONE model call: Ollama /api/chat with a JSON-schema ``format``, bounded and fail-fast.

- The request carries the generated system prompt + few-shot turns (a byte-stable prefix, so
  Ollama can reuse its KV cache) and the user message as the last turn, delimited as data.
- Output is bounded (``num_predict``), the call has a connect and a read timeout, and a circuit
  breaker skips the model for a cooldown after consecutive failures, so a slow or dead server
  never blocks the request path: the caller falls back to the deterministic rules planner.
- ``keep_alive`` is NOT sent unless configured: the server default applies (shared server; this
  code never unloads anyone else's model).
- Errors carry a short machine-readable ``kind``; nothing that could contain the server URL or
  credentials is ever put in an error, a log line or a result.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

import requests

from .extraction import (
    ExtractionError,
    build_messages,
    extraction_schema,
    parse_extraction,
)


class ExtractorError(RuntimeError):
    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


class CircuitBreaker:
    def __init__(self, failures: int, cooldown_s: float, clock=time.monotonic) -> None:
        self.failures, self.cooldown_s, self.clock = failures, cooldown_s, clock
        self._n = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            return self.clock() >= self._open_until

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._n = 0
                return
            self._n += 1
            if self._n >= self.failures:
                self._open_until = self.clock() + self.cooldown_s
                self._n = 0


class OllamaExtractor:
    """Single-call extractor. ``extract(query) -> (extraction, meta)`` or raises ExtractorError."""

    def __init__(self, cfg: dict[str, Any], model: str, url: str | None = None,
                 session: requests.Session | None = None, keep_alive: str | None = None,
                 timeout_s: float | None = None) -> None:
        llm = cfg["extraction"]["llm"]
        self.cfg = cfg
        self.model = model
        self._url = (url or os.environ.get("OLLAMA_URL") or "http://localhost:11434").rstrip("/")
        self.session = session or requests.Session()
        self.keep_alive = keep_alive or None
        self.timeout = (float(llm["connect_timeout_s"]), float(timeout_s or llm["timeout_s"]))
        self.options = {"temperature": llm["temperature"], "num_predict": int(llm["num_predict"]),
                        "num_ctx": int(llm["num_ctx"])}
        self.think = bool(llm.get("think", False))
        self.schema = extraction_schema(cfg)
        self.breaker = CircuitBreaker(int(llm["breaker_failures"]), float(llm["breaker_cooldown_s"]))

    def __repr__(self) -> str:          # never expose the URL (it may embed credentials)
        return f"OllamaExtractor(model={self.model!r})"

    def body(self, query: str) -> dict[str, Any]:
        b: dict[str, Any] = {"model": self.model, "stream": False, "format": self.schema, "think": self.think,
                             "options": dict(self.options), "messages": build_messages(self.cfg, query)}
        if self.keep_alive:
            b["keep_alive"] = self.keep_alive
        return b

    def extract(self, query: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.breaker.allow():
            raise ExtractorError("breaker_open")
        t0 = time.perf_counter()
        try:
            r = self.session.post(f"{self._url}/api/chat", json=self.body(query), timeout=self.timeout)
        except requests.Timeout:
            self.breaker.record(False)
            raise ExtractorError("timeout") from None
        except requests.RequestException:
            self.breaker.record(False)
            raise ExtractorError("connection") from None
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            self.breaker.record(False)
            raise ExtractorError(f"http_{r.status_code}")
        try:
            payload = r.json()
            content = payload["message"]["content"]
        except (ValueError, KeyError, TypeError):
            self.breaker.record(False)
            raise ExtractorError("bad_response") from None
        if payload.get("done_reason") == "length":
            self.breaker.record(False)
            raise ExtractorError("truncated")
        try:
            ext = parse_extraction(content, self.cfg)
        except ExtractionError as exc:
            self.breaker.record(False)
            raise ExtractorError("invalid_json" if "JSON" in str(exc) else "schema") from None
        self.breaker.record(True)
        meta = {"latency_ms": round(ms, 1), "prompt_tokens": payload.get("prompt_eval_count"),
                "output_tokens": payload.get("eval_count")}
        return ext, meta


def raw_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
