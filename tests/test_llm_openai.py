"""The OpenAI-compatible path (Gemini free tier, Ollama) against a tiny local fake server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


@pytest.fixture
def fake_server(monkeypatch):
    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if len(calls) == 1:                       # first call: rate limited
                self.send_response(429); self.send_header("Content-Type", "application/json")
                self.end_headers(); self.wfile.write(b'{"error": {"message": "slow down"}}')
                return
            out = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                   "choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "<think>hmm</think> The answer [1]."}}],
                   "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}}
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.end_headers(); self.wfile.write(json.dumps(out).encode())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from ra_bench import llm
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")
    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    yield calls
    srv.shutdown()


def test_retry_strip_think_and_effort(fake_server, tmp_path, monkeypatch):
    from ra_bench import llm
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    rec = llm.generate("Q?", "openai:gemini-test", system="S", context="C")
    assert rec["text"] == "The answer [1]." and rec["cost"] == 0.0
    assert len(fake_server) == 2 and fake_server[1]["reasoning_effort"] == "low"
    again = llm.generate("Q?", "openai:gemini-test", system="S", context="C")
    assert again["cached"] and len(fake_server) == 2          # cached: no third call
