#!/usr/bin/env python3
"""HTTP wrapper for the agent backend.

POST /chat {conversation_id, message, model: {endpoint, model, api_key}}
The api_key is used for this request only; never stored or logged.
GET /health, GET /conversations/{id}/plan
Auth: Bearer token from AGENT_TOKEN env (same strong-token approach).
"""
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from langchain_openai import ChatOpenAI

from backend import AgentSession, SandboxClient, run_agent

TOKEN = os.environ.get("AGENT_TOKEN", "")
PORT = int(os.environ.get("AGENT_PORT", "8767"))
sandbox = SandboxClient()  # shared across conversations, max one


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("{} {}".format(self.command, self.path), flush=True)

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        return bool(TOKEN) and secrets.compare_digest(
            self.headers.get("Authorization", ""), "Bearer " + TOKEN)

    def do_GET(self):
        if self.path == "/health":
            return self.send_json(200, {"ok": True})
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        parts = self.path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "conversations" and parts[2] == "plan":
            session = AgentSession(parts[1], sandbox)
            return self.send_json(200, session.read_plans())
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        if self.path != "/chat":
            return self.send_json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode())
        cfg = body.get("model") or {}
        if not (cfg.get("endpoint") and cfg.get("model") and cfg.get("api_key")):
            return self.send_json(400, {"error": "model endpoint/model/api_key required"})
        model = ChatOpenAI(base_url=cfg["endpoint"], model=cfg["model"],
                           api_key=cfg["api_key"], temperature=0)
        session = AgentSession(body.get("conversation_id", "default"), sandbox)
        try:
            result = run_agent(model, session, body.get("message", ""), images=body.get("images") or None)
        except Exception as exc:
            return self.send_json(500, {"error": type(exc).__name__,
                                        "detail": str(exc)[:500]})
        return self.send_json(200, result)


def main():
    if not TOKEN:
        raise SystemExit("AGENT_TOKEN environment variable is required")
    print("agent backend listening on :{}".format(PORT), flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
