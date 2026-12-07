"""sable_eval probe against a tiny fake OpenAI-compatible server. No network beyond localhost."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest


def _server(strict: bool, tools: bool):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"object": "list", "data": [{"id": "m1", "object": "model", "created": 0, "owned_by": "x"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            roles = [m["role"] for m in req["messages"]]
            if strict and any(a == b == "assistant" for a, b in zip(roles, roles[1:], strict=False)):
                return self._send(400, {"error": {"message": "roles must alternate"}})
            msg = {"role": "assistant", "content": "OK <execute>print(7)" if "stop" in req else "OK"}
            if tools and req.get("tools"):
                msg = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "execute_code", "arguments": "{\"code\": \"print(4)\"}"}}]}
            self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m1",
                             "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
                             "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.mark.parametrize("strict,tools", [(True, False), (False, True)])
def test_probe_recommends_flags(tmp_path, strict, tools):
    from sable_eval.probe import run_probe

    srv = _server(strict, tools)
    try:
        args = SimpleNamespace(llm="m1", base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key_env=None,
                               max_tokens=64, timeout=10, out=str(tmp_path / "probe.json"))
        rep = run_probe(args)
    finally:
        srv.shutdown()
    rec = rep["recommendation"]
    assert ("--chat-compat" in rec["flags_for_every_run"]) is strict
    assert rec["tools_protocol"] is tools
    assert (tmp_path / "probe.json").exists()
