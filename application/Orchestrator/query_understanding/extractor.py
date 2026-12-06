"""The ONE model call: Ollama /api/chat with a JSON-schema ``format``, bounded and fail-fast.

- The request carries the generated system prompt + few-shot turns (a byte-stable prefix, so
  Ollama can reuse its KV cache) and the user message as the last turn, delimited as data.
- Output is bounded (``num_predict``), the call has a connect and a read timeout, and a circuit
  breaker skips the model for a cooldown after consecutive failures, so a slow or dead server
  never blocks the request path: the orchestrator then answers with the Base path.
- ``keep_alive`` is never sent: the server default applies (a shared server; this code never unloads
  anyone else's model).
- Errors carry a short machine-readable ``kind``; nothing that could contain the server URL or
  credentials is ever put in an error, a log line or a result.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

import requests

from .contract import ExtractionError, build_messages, parse_extraction, schema
from .switches import enabled


class ExtractorError(RuntimeError):
    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(kind)
        self.kind = kind
        self.detail = detail      # safe to log: a field path or a fixed message, never model output


def _detail(exc: ExtractionError) -> str:
    """What failed, without the model's own words (a schema message quotes the offending value)."""
    msg = str(exc)
    if msg.startswith("schema: "):
        return "schema " + msg[len("schema: "):].split(": ", 1)[0][:80]
    return msg[:80]


class CircuitBreaker:
    """Opens for ``cooldown_s`` after ``failures`` consecutive failures. With ``half_open`` (see
    QU_BREAKER_TRANSPORT_ONLY) the first request after the cool-down is a single probe: it closes the
    breaker on success and reopens it for a full cool-down on failure, while other requests keep skipping
    the model; without it every request is allowed again as soon as the cool-down ends (the original
    behaviour)."""

    def __init__(self, failures: int, cooldown_s: float, clock=time.monotonic, half_open: bool = False) -> None:
        self.failures, self.cooldown_s, self.clock, self.half_open = failures, cooldown_s, clock, half_open
        self._n = 0
        self._open_until = 0.0
        self._tripped = False
        self._probing = False
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.clock() < self._open_until:
                return False
            if self.half_open and self._tripped:
                if self._probing:
                    return False
                self._probing = True
            return True

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._n = 0
                self._tripped = False
                self._probing = False
                return
            if self.half_open and self._tripped:
                self._open_until = self.clock() + self.cooldown_s
                self._probing = False
                return
            self._n += 1
            if self._n >= self.failures:
                self._open_until = self.clock() + self.cooldown_s
                self._n = 0
                self._tripped = True


class OllamaExtractor:
    """Single-call extractor. ``extract(query) -> (extraction, meta)`` or raises ExtractorError."""

    def __init__(self, cfg: dict[str, Any], model: str, url: str | None = None,
                 session: requests.Session | None = None, timeout_s: float | None = None) -> None:
        llm = cfg["extraction"]["llm"]
        self.cfg = cfg
        self.model = model
        self._url = (url or os.environ.get("OLLAMA_URL") or "http://localhost:11434").rstrip("/")
        self.session = session or requests.Session()
        self.timeout = (float(llm["connect_timeout_s"]), float(timeout_s or llm["timeout_s"]))
        self.options = {"temperature": llm["temperature"], "num_predict": int(llm["num_predict"]),
                        "num_ctx": int(llm["num_ctx"])}
        self.think = bool(llm.get("think", False))
        self.schema = schema(cfg)
        self.breaker = CircuitBreaker(int(llm["breaker_failures"]), float(llm["breaker_cooldown_s"]),
                                      half_open=enabled("QU_BREAKER_TRANSPORT_ONLY"))

    def __repr__(self) -> str:          # never expose the URL (it may embed credentials)
        return f"OllamaExtractor(model={self.model!r})"

    def body(self, query: str) -> dict[str, Any]:
        return {"model": self.model, "stream": False, "format": self.schema, "think": self.think,
                "options": dict(self.options), "messages": build_messages(self.cfg, query)}

    def extract(self, query: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.breaker.allow():
            raise ExtractorError("breaker_open")
        try:
            return self._call(query)
        except ExtractorError:
            raise
        except Exception:      # a probe must always report back, or a half-open breaker would never close
            self.breaker.record(False)
            raise

    def _call(self, query: str) -> tuple[dict[str, Any], dict[str, Any]]:
        # With QU_BREAKER_TRANSPORT_ONLY an answer the model gave but we could not use (cut off, not
        # JSON, wrong schema) proves the server is up: it does not count toward opening the breaker.
        content_ok = enabled("QU_BREAKER_TRANSPORT_ONLY")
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
            self.breaker.record(content_ok)
            raise ExtractorError("truncated")
        try:
            ext = parse_extraction(content, self.cfg)
        except ExtractionError as exc:
            self.breaker.record(content_ok)
            raise ExtractorError("invalid_json" if "JSON" in str(exc) else "schema", _detail(exc)) from None
        self.breaker.record(True)
        meta = {"latency_ms": round(ms, 1), "prompt_tokens": payload.get("prompt_eval_count"),
                "output_tokens": payload.get("eval_count")}
        return ext, meta
