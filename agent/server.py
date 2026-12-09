#!/usr/bin/env python3
"""HTTP wrapper for the agent backend (async tasks + event polling).

POST /chat {conversation_id, message, history?, images?,
  model:{endpoint,model,api_key}}  history = prior completed turns
  [{role:"user"|"assistant", content}] for conversation context.
  -> 202 {task_id, status:"running"} immediately; the agent runs in a
  background thread and appends events (intent/token/plan/progress/
  tool/usage/terminate/error, token = per-delta, usage = real
  cumulative token usage, start/terminate/error carry timing) to events.jsonl.
GET /tasks/{id}/events?after=N -> {task_id, status, last_seq, events}
  incremental by seq; resume after disconnect by passing last seq.
  status: running | done | error | stopped.
POST /tasks/{id}/stop -> {task_id, status:"stopping"}; the current
  generation finishes whole, then a stopped event is emitted and
  state.json snapshot written (pending_tool_calls not executed).
  Finished tasks return their final status; unknown ids 404.
GET /health, GET /conversations/{id}/plan
The api_key is used for this task only; never stored or logged.
Auth: Bearer token from AGENT_TOKEN env (same strong-token approach).
"""
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from langchain_openai import ChatOpenAI

from backend import (AgentSession, SandboxClient, TaskEvents,
                     UsageTracker, read_task_events, run_agent)

TOKEN = os.environ.get("AGENT_TOKEN", "")
PORT = int(os.environ.get("AGENT_PORT", "8767"))
sandbox = SandboxClient()  # shared across conversations, max one
# Running tasks of this process, for POST /tasks/{id}/stop. A task
# absent here but present on disk already finished (or predates a
# restart); its final status is read from the event log.
running_tasks = {}
running_lock = threading.Lock()


def run_task(events, body):
    cfg = body["model"]
    tracker = UsageTracker()
    events.emit("start", started_at=events.started_at)
    try:
        model = ChatOpenAI(base_url=cfg["endpoint"], model=cfg["model"],
                           api_key=cfg["api_key"], temperature=0,
                           streaming=True, stream_usage=True)
        session = AgentSession(body.get("conversation_id", "default"),
                               sandbox)
        run_agent(model, session, body.get("message", ""),
                  images=body.get("images") or None, emit=events.emit,
                  usage_tracker=tracker, started_at=events.started_at,
                  history=body.get("history"), control=events)
    except Exception as exc:
        finished_at = time.time()
        events.emit("error", error=type(exc).__name__,
                    detail=str(exc)[:500], usage=tracker.snapshot(),
                    started_at=events.started_at,
                    finished_at=finished_at,
                    duration_ms=int(round(
                        (finished_at - events.started_at) * 1000)))
    finally:
        events.finished = True
        with running_lock:
            running_tasks.pop(events.task_id, None)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("{} {}".format(self.command,
                             getattr(self, "path", "?")), flush=True)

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
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            return self.send_json(200, {"ok": True})
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        parts = parsed.path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "conversations" and parts[2] == "plan":
            session = AgentSession(parts[1], sandbox)
            return self.send_json(200, session.read_plans())
        if len(parts) == 3 and parts[0] == "tasks" and parts[2] == "events":
            try:
                after = int(parse_qs(parsed.query).get("after", ["0"])[0])
            except ValueError:
                after = 0
            result = read_task_events(parts[1], after)
            if result is None:
                return self.send_json(404, {"error": "task not found"})
            return self.send_json(200, result)
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        path = urlparse(self.path).path
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "tasks" and parts[2] == "stop":
            return self.stop_task(parts[1])
        if path != "/chat":
            return self.send_json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode())
        cfg = body.get("model") or {}
        if not (cfg.get("endpoint") and cfg.get("model") and cfg.get("api_key")):
            return self.send_json(400, {"error": "model endpoint/model/api_key required"})
        events = TaskEvents()
        with running_lock:
            running_tasks[events.task_id] = events
        threading.Thread(target=run_task, args=(events, body),
                         daemon=True).start()
        return self.send_json(202, {"task_id": events.task_id,
                                    "status": "running",
                                    "started_at": events.started_at})

    def stop_task(self, task_id):
        """Flag a running task to stop at the next generation boundary.

        The in-flight generation finishes whole (frontend stops
        rendering immediately); the task then emits a stopped event
        and snapshots state.json for resume. Already-finished tasks
        return their final status; unknown ids 404.
        """
        with running_lock:
            events = running_tasks.get(task_id)
        if events is not None and not events.finished:
            events.request_stop()
            return self.send_json(200, {"task_id": task_id,
                                        "status": "stopping"})
        result = read_task_events(task_id, after=0)
        if result is None:
            return self.send_json(404, {"error": "task not found"})
        if result["status"] == "running":
            # On disk but not controlled by this process (restart).
            return self.send_json(409, {
                "task_id": task_id, "status": "running",
                "error": "task not controlled by this process"})
        return self.send_json(200, {"task_id": task_id,
                                    "status": result["status"]})


def main():
    if not TOKEN:
        raise SystemExit("AGENT_TOKEN environment variable is required")
    print("agent backend listening on :{}".format(PORT), flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
