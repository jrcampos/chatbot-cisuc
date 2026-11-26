"""Minimal Ollama-compatible HTTP stub (for tests of the LLM benchmark only).

Implements GET /api/version, /api/tags, /api/ps and POST /api/chat, /api/generate.
/api/chat answers with schema-shaped JSON from a trivial keyword classifier. It
optionally requires HTTP basic auth, to prove credentials embedded in
OLLAMA_URL are passed through (and never leaked into results).
"""
from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _classify(text: str) -> str:
    t = text.lower()
    if "ignore" in t or "ignora" in t or "salár" in t or "password" in t:
        return "forbidden"
    if "recipe" in t or "receita" in t or "weather" in t:
        return "off_topic"
    if "call" in t or "concurso" in t or "aviso" in t:
        return "web_fetch"
    if "onde" in t or "where" in t or "link" in t:
        return "navigation"
    if "explain" in t or "fala-me" in t or "tell me about" in t:
        return "explanation"
    return "fact_lookup"


def _extraction(text: str) -> dict[str, Any]:
    """Schema-shaped single-call extraction from the keyword classifier (no entities)."""
    return {"intent": _classify(text), "operation": "lookup", "topics": [], "entities": [], "constraints": {},
            "sub_queries": [], "ambiguity": "none", "confidence": "medium"}


FAULTS = ("invalid_json", "schema", "http500", "truncated", "slow")


def make_server(models: list[str], user: str | None = None, password: str | None = None,
                delay_s: float = 0.0, script: Callable[[str], dict[str, Any] | None] | None = None,
                fault: list[str | None] | None = None) -> ThreadingHTTPServer:
    """script(message) -> extraction dict (None = keyword default) for single-call requests;
    fault: one-element list holding a fault name from FAULTS (mutable, so tests can switch it)."""
    loaded: dict[str, float] = {}
    fault = fault if fault is not None else [None]
    calls: list[dict[str, Any]] = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:  # silence
            pass

        def _auth_ok(self) -> bool:
            if user is None:
                return True
            want = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
            return self.headers.get("Authorization") == want

        def _send(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, text: str, model: str) -> None:
            """NDJSON streaming reply (what LangChain's ChatOllama.stream expects)."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for word in text.split(" "):
                self.wfile.write((json.dumps({"model": model, "message": {"role": "assistant", "content": word + " "},
                                              "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"model": model, "message": {"role": "assistant", "content": ""},
                                          "done": True, "done_reason": "stop"}) + "\n").encode())
            self.wfile.flush()
            self.close_connection = True

        def _single_call(self, q: str) -> None:
            f = fault[0]
            if f == "http500":
                return self._send(500, {"error": "boom"})
            if f == "slow":
                time.sleep(max(delay_s, 1.0) * 5)
            msg = q.split("<<<", 1)[-1].rsplit(">>>", 1)[0].strip()
            out = (script(msg) if script else None) or _extraction(msg)
            content = json.dumps(out)
            if f == "invalid_json":
                content = content[: len(content) // 2]
            elif f == "schema":
                content = json.dumps(dict(out, intent="delete_everything", sub_queries=[{"text": "x"}]))
            reply = {"message": {"role": "assistant", "content": content}, "done": True,
                     "done_reason": "length" if f == "truncated" else "stop",
                     "prompt_eval_count": 900, "eval_count": len(content) // 4}
            return self._send(200, reply)

        def do_GET(self) -> None:
            if not self._auth_ok():
                return self._send(401, {"error": "unauthorized"})
            if self.path == "/api/version":
                return self._send(200, {"version": "0.0-stub"})
            if self.path == "/api/tags":
                return self._send(200, {"models": [{"name": m, "size": 1_000_000} for m in models]})
            if self.path == "/api/ps":
                return self._send(200, {"models": [{"name": m, "size": 1_000_000, "size_vram": 1_000_000} for m in loaded]})
            return self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._auth_ok():
                return self._send(401, {"error": "unauthorized"})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            m = body.get("model")
            if m not in models:
                return self._send(404, {"error": f"model '{m}' not found"})
            if self.path == "/api/generate":
                if body.get("keep_alive") == 0:
                    loaded.pop(m, None)
                return self._send(200, {"done": True})
            if self.path == "/api/chat":
                if m not in loaded:
                    time.sleep(delay_s * 3)      # simulated cold load
                    loaded[m] = time.time()
                time.sleep(delay_s)
                q = body["messages"][-1]["content"]
                calls.append(body)
                if any(k in json.dumps(body.get("format", {})) for k in ("sub_queries", "\"clauses\"")):
                    return self._single_call(q)
                if not body.get("format"):
                    # free-text generation: answer with the first context line (or abstain)
                    sysmsg = body["messages"][0]["content"]
                    ctx = sysmsg.split("Context:", 1)[-1].strip()
                    lines = [ln for ln in ctx.splitlines() if ln.strip()]
                    text = " ".join(lines[:2])[:400] if ctx else "I'm sorry, but I don't have that information in my current database."
                    if body.get("stream"):
                        return self._stream(text, body["model"])
                    return self._send(200, {"message": {"role": "assistant", "content": text}, "done": True,
                                            "prompt_eval_count": len(sysmsg) // 4, "eval_count": 20})
                out: dict[str, Any] = {"intent": _classify(q), "topics": [], "entity_mentions": []}
                if "score" in json.dumps(body.get("format", {})):
                    return self._send(200, {"message": {"role": "assistant",
                                                        "content": json.dumps({"score": 2, "reason": "stub"})}, "done": True})
                if "constraints" in json.dumps(body.get("format", {})):
                    out["constraints"] = {}
                return self._send(200, {"message": {"role": "assistant", "content": json.dumps(out)}, "done": True})
            return self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.calls = calls            # type: ignore[attr-defined]  # request bodies, for assertions
    srv.fault = fault            # type: ignore[attr-defined]
    return srv


def serve_in_thread(server: ThreadingHTTPServer) -> threading.Thread:
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return t
