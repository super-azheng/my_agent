"""Async task + per-token event streaming tests with a fake stream model."""
import json
import threading
import time
import urllib.request

from langchain_core.messages import AIMessage, AIMessageChunk

import backend

# conftest puts sandbox/ ahead of agent/ on sys.path, so plain
# `import server` would get the sandbox server; load agent's by path.
import importlib.util
import os
_spec = importlib.util.spec_from_file_location(
    "agent_server",
    os.path.join(os.path.dirname(__file__), "..", "agent", "server.py"))
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


class FakeSandbox:
    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        return {"exit_code": 0, "stdout": "hi", "stderr": ""}

    def write_file(self, path, content):
        return {"ok": True}

    def read_file(self, path):
        return {"content": "x"}

    def close(self):
        return {"ok": True}


class FakeStreamModel:
    """Yields each scripted AIMessage as many small chunks: content
    split per character, tool-call args split mid-JSON."""

    def __init__(self, responses):
        self.responses = list(responses)

    def bind_tools(self, tools, **kwargs):
        return self

    def stream(self, messages):
        msg = self.responses.pop(0)
        for ch in msg.content:
            yield AIMessageChunk(content=ch)
        for call in msg.tool_calls or []:
            args = json.dumps(call["args"], ensure_ascii=False)
            half = max(1, len(args) // 2)
            yield AIMessageChunk(content="", tool_call_chunks=[{
                "name": call["name"], "args": args[:half],
                "id": call["id"], "index": 0, "type": "tool_call_chunk"}])
            yield AIMessageChunk(content="", tool_call_chunks=[{
                "name": None, "args": args[half:], "id": None,
                "index": 0, "type": "tool_call_chunk"}])
        if getattr(msg, "usage_metadata", None):
            yield AIMessageChunk(content="",
                                 usage_metadata=msg.usage_metadata)

    def invoke(self, messages):
        return self.responses.pop(0)


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def make(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    return backend.AgentSession("c1", FakeSandbox())


def test_direct_answer_token_events_concat_and_incremental(tmp_path, monkeypatch):
    session = make(tmp_path, monkeypatch)
    model = FakeStreamModel([
        AIMessage(content='{"needs_plan": false, "intent": "greeting"}'),
        AIMessage(content="你好，世界！"),
    ])
    events = backend.TaskEvents()
    result = backend.run_agent(model, session, "你好", emit=events.emit)
    assert result["summary"] == "你好，世界！"

    data = backend.read_task_events(events.task_id, after=0)
    assert data["status"] == "done"
    seqs = [e["seq"] for e in data["events"]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    answer_tokens = [e["delta"] for e in data["events"]
                     if e["type"] == "token" and e["stage"] == "answer"]
    assert len(answer_tokens) > 1
    assert "".join(answer_tokens) == "你好，世界！"
    assert data["events"][-1]["type"] == "terminate"
    assert any(e["type"] == "intent" for e in data["events"])

    # incremental pull: after=N returns only newer events, resumable
    mid = seqs[len(seqs) // 2]
    rest = backend.read_task_events(events.task_id, after=mid)
    assert all(e["seq"] > mid for e in rest["events"])
    assert rest["last_seq"] == seqs[-1]


def test_react_plan_tool_events_and_tool_call_aggregation(tmp_path, monkeypatch):
    session = make(tmp_path, monkeypatch)
    model = FakeStreamModel([
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content="先计划", tool_calls=[call("plan_create", {
            "steps_json": json.dumps(
                [{"seq": 1, "content": "run", "status": "doing"}])}, "1")]),
        AIMessage(content="执行中", tool_calls=[call(
            "exec_command", {"command": "echo hi"}, "2")]),
        AIMessage(content="", tool_calls=[call("terminate", {
            "summary": "完成", "files_json": '["out.txt"]'}, "3")]),
    ])
    events = backend.TaskEvents()
    result = backend.run_agent(model, session, "task", emit=events.emit)
    assert result["status"] == "terminated" and result["summary"] == "完成"
    assert result["files"] == ["out.txt"]

    data = backend.read_task_events(events.task_id)
    types = [e["type"] for e in data["events"]]
    assert "plan" in types and "tool" in types and "progress" in types
    assert types[-1] == "terminate"
    react_tokens = "".join(e["delta"] for e in data["events"]
                           if e["type"] == "token" and e["stage"] == "react")
    assert react_tokens == "先计划执行中"
    plan_event = [e for e in data["events"] if e["type"] == "plan"][0]
    assert plan_event["plan"]["steps"][0]["content"] == "run"


def test_error_event_status(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)

    def boom(**kwargs):
        raise RuntimeError("model down")

    monkeypatch.setattr(server, "ChatOpenAI", boom)
    events = backend.TaskEvents()
    server.run_task(events, {"conversation_id": "c1", "message": "hi",
                             "model": {"endpoint": "x", "model": "m",
                                       "api_key": "k"}})
    data = backend.read_task_events(events.task_id)
    assert data["status"] == "error"
    assert data["events"][-1]["type"] == "error"


def test_post_chat_returns_immediately_then_events(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    monkeypatch.setattr(server, "TOKEN", "test-token")
    monkeypatch.setattr(server, "sandbox", FakeSandbox())

    class SlowModel(FakeStreamModel):
        def stream(self, messages):
            time.sleep(1.5)
            yield from super().stream(messages)

    model = SlowModel([
        AIMessage(content='{"needs_plan": false, "intent": "greeting"}'),
        AIMessage(content="慢回答"),
    ])
    monkeypatch.setattr(server, "ChatOpenAI", lambda **kw: model)

    _opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:{}".format(httpd.server_address[1])
    try:
        req = urllib.request.Request(
            base + "/chat", method="POST",
            data=json.dumps({"conversation_id": "c1", "message": "你好",
                             "model": {"endpoint": "x", "model": "m",
                                       "api_key": "k"}}).encode(),
            headers={"Authorization": "Bearer test-token",
                     "Content-Type": "application/json"})
        start = time.time()
        with _opener.open(req, timeout=5) as resp:
            assert resp.status == 202
            task_id = json.loads(resp.read())["task_id"]
        assert time.time() - start < 1.0  # did not wait for the model

        deadline = time.time() + 10
        data = None
        while time.time() < deadline:
            req = urllib.request.Request(
                "{}/tasks/{}/events?after=0".format(base, task_id),
                headers={"Authorization": "Bearer test-token"})
            with _opener.open(req, timeout=5) as resp:
                data = json.loads(resp.read())
            if data["status"] == "done":
                break
            time.sleep(0.2)
        assert data["status"] == "done"
        tokens = "".join(e["delta"] for e in data["events"]
                         if e["type"] == "token" and e["stage"] == "answer")
        assert tokens == "慢回答"
    finally:
        httpd.shutdown()


def usage(inp, out):
    return {"input_tokens": inp, "output_tokens": out,
            "total_tokens": inp + out}


def test_usage_aggregation_and_duration_events(tmp_path, monkeypatch):
    session = make(tmp_path, monkeypatch)
    model = FakeStreamModel([
        AIMessage(content='{"needs_plan": true, "intent": "task"}',
                  usage_metadata=usage(100, 20)),
        AIMessage(content="先计划", usage_metadata=usage(200, 30),
                  tool_calls=[call("plan_create", {
                      "steps_json": json.dumps(
                          [{"seq": 1, "content": "run",
                            "status": "doing"}])}, "1")]),
        AIMessage(content="", usage_metadata=usage(300, 10),
                  tool_calls=[call("terminate", {
                      "summary": "完成", "files_json": "[]"}, "2")]),
    ])
    events = backend.TaskEvents()
    result = backend.run_agent(model, session, "task", emit=events.emit,
                               started_at=events.started_at)
    # real usage summed across the 3 model calls, total = input+output
    assert result["usage"] == {"input_tokens": 600, "output_tokens": 60,
                               "total_tokens": 660, "calls": 3}
    assert result["started_at"] == events.started_at
    assert result["finished_at"] >= result["started_at"]
    assert result["duration_ms"] >= 0

    data = backend.read_task_events(events.task_id)
    usage_events = [e for e in data["events"] if e["type"] == "usage"]
    assert [e["usage"]["total_tokens"] for e in usage_events] == [120, 350, 660]
    terminate = data["events"][-1]
    assert terminate["type"] == "terminate"
    assert terminate["usage"]["total_tokens"] == 660
    assert terminate["duration_ms"] == result["duration_ms"]
    # top-level fields for resume/polling clients
    assert data["usage"]["total_tokens"] == 660
    assert data["duration_ms"] == result["duration_ms"]
    assert data["finished_at"] == result["finished_at"]


def test_no_usage_returned_stays_none(tmp_path, monkeypatch):
    session = make(tmp_path, monkeypatch)
    model = FakeStreamModel([
        AIMessage(content='{"needs_plan": false, "intent": "hi"}'),
        AIMessage(content="你好"),
    ])
    events = backend.TaskEvents()
    result = backend.run_agent(model, session, "hi", emit=events.emit)
    assert result["usage"] is None  # never fabricated from token events
    data = backend.read_task_events(events.task_id)
    assert data["usage"] is None
    assert not [e for e in data["events"] if e["type"] == "usage"]
    assert data["duration_ms"] is not None
