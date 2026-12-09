"""Stop-at-generation-boundary tests (az-confirmed semantics).

The in-flight generation always finishes whole; tool calls from that
generation are snapshotted as pending, never executed; a tool round
already running finishes, then the task stops before the next
generation.
"""
import json
import threading
import time
import urllib.error
import urllib.request

from langchain_core.messages import AIMessage, AIMessageChunk

import backend

import importlib.util
import os
_spec = importlib.util.spec_from_file_location(
    "agent_server_stop",
    os.path.join(os.path.dirname(__file__), "..", "agent", "server.py"))
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


class FakeSandbox:
    def __init__(self, on_exec=None):
        self.exec_count = 0
        self.on_exec = on_exec

    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        self.exec_count += 1
        if self.on_exec:
            self.on_exec()
        return {"exit_code": 0, "stdout": "hi", "stderr": ""}

    def write_file(self, path, content):
        return {"ok": True}

    def read_file(self, path):
        return {"content": "x"}

    def close(self):
        return {"ok": True}


class FakeStreamModel:
    """Scripted responses; on_response(i) fires mid-stream of reply i."""

    def __init__(self, responses, on_response=None):
        self.responses = list(responses)
        self.on_response = on_response
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def stream(self, messages):
        index = self.calls
        self.calls += 1
        msg = self.responses.pop(0)
        for ch in msg.content:
            yield AIMessageChunk(content=ch)
            if self.on_response:
                self.on_response(index)
        for call in msg.tool_calls or []:
            yield AIMessageChunk(content="", tool_call_chunks=[{
                "name": call["name"],
                "args": json.dumps(call["args"], ensure_ascii=False),
                "id": call["id"], "index": 0,
                "type": "tool_call_chunk"}])

    def invoke(self, messages):
        return self.responses.pop(0)


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def make(tmp_path, monkeypatch, sandbox=None):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    return backend.AgentSession("c1", sandbox or FakeSandbox())


def read_state(events):
    return json.loads((events.dir / "state.json").read_text(
        encoding="utf-8"))


def test_stop_mid_generation_tool_not_executed(tmp_path, monkeypatch):
    sandbox = FakeSandbox()
    session = make(tmp_path, monkeypatch, sandbox)
    events = backend.TaskEvents()

    def stop_during_react(index):
        if index == 1:  # react generation, after intent
            events.request_stop()

    model = FakeStreamModel([
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content="准备执行命令", tool_calls=[call(
            "exec_command", {"command": "echo hi"}, "1")]),
        AIMessage(content="不该到达"),
    ], on_response=stop_during_react)
    result = backend.run_agent(model, session, "task", emit=events.emit,
                               control=events)
    assert result["status"] == "stopped" and result["stage"] == "react"
    assert result["summary"] == "准备执行命令"  # generation whole
    assert sandbox.exec_count == 0  # pending tool call not executed
    assert result["pending_tool_calls"][0]["name"] == "exec_command"
    assert model.calls == 2

    data = backend.read_task_events(events.task_id)
    assert data["status"] == "stopped"
    stopped = data["events"][-1]
    assert stopped["type"] == "stopped"
    assert stopped["result"]["pending_tool_calls"]
    assert not [e for e in data["events"] if e["type"] == "tool"]
    react_tokens = "".join(e["delta"] for e in data["events"]
                           if e["type"] == "token"
                           and e["stage"] == "react")
    assert react_tokens == "准备执行命令"

    state = read_state(events)
    assert state["task_id"] == events.task_id
    assert state["stage"] == "react"
    assert state["pending_tool_calls"][0]["args"] == {"command": "echo hi"}
    assert state["generated_text"] == "准备执行命令"
    assert state["messages"][-1]["tool_calls"][0]["name"] == "exec_command"
    assert state["user_message"] == "task"


def test_stop_during_tool_round_stops_before_next_generation(
        tmp_path, monkeypatch):
    events_holder = {}
    sandbox = FakeSandbox(
        on_exec=lambda: events_holder["events"].request_stop())
    session = make(tmp_path, monkeypatch, sandbox)
    events = backend.TaskEvents()
    events_holder["events"] = events
    model = FakeStreamModel([
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content="执行", tool_calls=[call(
            "exec_command", {"command": "echo hi"}, "1")]),
        AIMessage(content="不该生成"),
    ])
    result = backend.run_agent(model, session, "task", emit=events.emit,
                               control=events)
    assert result["status"] == "stopped"
    assert sandbox.exec_count == 1  # running tool round finished
    assert result["pending_tool_calls"] == []
    assert model.calls == 2  # no next generation
    state = read_state(events)
    assert state["messages"][-1]["type"] == "ToolMessage"
    assert backend.read_task_events(events.task_id)["status"] == "stopped"


def test_stop_mid_direct_answer_keeps_full_text(tmp_path, monkeypatch):
    session = make(tmp_path, monkeypatch)
    events = backend.TaskEvents()

    def stop_during_answer(index):
        if index == 1:
            events.request_stop()

    model = FakeStreamModel([
        AIMessage(content='{"needs_plan": false, "intent": "hi"}'),
        AIMessage(content="完整回答没有半截"),
    ], on_response=stop_during_answer)
    result = backend.run_agent(model, session, "hi", emit=events.emit,
                               control=events)
    assert result["status"] == "stopped" and result["stage"] == "answer"
    assert result["summary"] == "完整回答没有半截"
    assert read_state(events)["generated_text"] == "完整回答没有半截"


def test_stop_http_auth_missing_finished_and_running(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    monkeypatch.setattr(server, "TOKEN", "test-token")
    monkeypatch.setattr(server, "sandbox", FakeSandbox())

    class SlowModel(FakeStreamModel):
        def stream(self, messages):
            time.sleep(1.0)
            yield from super().stream(messages)

    model = SlowModel([
        AIMessage(content='{"needs_plan": false, "intent": "hi"}'),
        AIMessage(content="慢回答"),
    ])
    monkeypatch.setattr(server, "ChatOpenAI", lambda **kw: model)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:{}".format(httpd.server_address[1])

    def post(path, payload=None, token="test-token"):
        req = urllib.request.Request(
            base + path, method="POST",
            data=json.dumps(payload or {}).encode(),
            headers={"Authorization": "Bearer " + token,
                     "Content-Type": "application/json"})
        try:
            with opener.open(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert post("/tasks/nope123/stop", token="wrong")[0] == 401
        assert post("/tasks/nope123/stop")[0] == 404

        status, body = post("/chat", {
            "conversation_id": "c1", "message": "你好",
            "model": {"endpoint": "x", "model": "m", "api_key": "k"}})
        assert status == 202
        task_id = body["task_id"]
        status, body = post("/tasks/{}/stop".format(task_id))
        assert status == 200 and body["status"] == "stopping"

        deadline = time.time() + 10
        data = None
        while time.time() < deadline:
            data = backend.read_task_events(task_id)
            if data["status"] != "running":
                break
            time.sleep(0.2)
        # Stop landed during intent generation: boundary stop.
        assert data["status"] == "stopped"
        assert data["events"][-1]["type"] == "stopped"

        # Already finished: returns final status, not an error.
        status, body = post("/tasks/{}/stop".format(task_id))
        assert status == 200 and body["status"] == "stopped"
    finally:
        httpd.shutdown()
