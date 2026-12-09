import json

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel)
from langchain_core.messages import AIMessage

import backend


class FakeSandbox:
    def __init__(self, exec_result=None, write_result=None):
        self.exec_result = exec_result or {
            "exit_code": 0, "stdout": "done\n", "stderr": ""}
        self.write_result = write_result or {"ok": True}
        self.written = []
        self.commands = []

    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        self.commands.append((command, timeout))
        return dict(self.exec_result)

    def write_file(self, path, content):
        self.written.append((path, content))
        return dict(self.write_result)

    def read_file(self, path):
        return {"path": path, "content": ""}

    def close(self):
        return {"ok": True}


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def make_tools(tmp_path, monkeypatch, sandbox=None, conv="c1"):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    session = backend.AgentSession(conv, sandbox or FakeSandbox())
    return session, {t.name: t for t in backend.build_tools(session)}


def test_run_code_writes_and_runs_in_one_call(tmp_path, monkeypatch):
    sandbox = FakeSandbox()
    _, tools = make_tools(tmp_path, monkeypatch, sandbox)
    out = json.loads(tools["run_code"].invoke(
        {"code": "print('hi')", "filename": "job.py", "timeout": 30}))
    assert out["exit_code"] == 0
    assert out["stdout"] == "done\n"
    assert out["script_path"] == "sessions/c1/job.py"
    assert sandbox.written == [("sessions/c1/job.py", "print('hi')")]
    assert len(sandbox.commands) == 1
    command, timeout = sandbox.commands[0]
    assert timeout == 30
    assert "python3 /workspace/sessions/c1/job.py" in command
    assert "cd /workspace/sessions/c1" in command


def test_run_code_shared_filename(tmp_path, monkeypatch):
    sandbox = FakeSandbox()
    _, tools = make_tools(tmp_path, monkeypatch, sandbox)
    out = json.loads(tools["run_code"].invoke(
        {"code": "pass", "filename": "shared/sales.py"}))
    assert out["script_path"] == "shared/sales.py"
    assert sandbox.written[0][0] == "shared/sales.py"
    assert "python3 /workspace/shared/sales.py" in sandbox.commands[0][0]


def test_run_code_error_returns_stderr(tmp_path, monkeypatch):
    sandbox = FakeSandbox(exec_result={
        "exit_code": 1, "stdout": "", "stderr": "Traceback: boom"})
    _, tools = make_tools(tmp_path, monkeypatch, sandbox)
    out = json.loads(tools["run_code"].invoke({"code": "raise SystemExit(1)"}))
    assert out["exit_code"] == 1
    assert "boom" in out["stderr"]


def test_run_code_write_failure_skips_exec(tmp_path, monkeypatch):
    sandbox = FakeSandbox(write_result={"error": "sandbox HTTP 500",
                                        "detail": "nope"})
    _, tools = make_tools(tmp_path, monkeypatch, sandbox)
    out = json.loads(tools["run_code"].invoke({"code": "pass"}))
    assert out["error"] == "sandbox HTTP 500"
    assert sandbox.commands == []


def test_run_code_failure_count_and_lock(tmp_path, monkeypatch):
    sandbox = FakeSandbox(exec_result={
        "exit_code": 1, "stdout": "", "stderr": "boom"})
    session, tools = make_tools(tmp_path, monkeypatch, sandbox)
    seen = []

    class CheckingModel(FakeModel):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            seen.append([m.content for m in messages if m.type == "tool"])
            return super()._generate(messages, stop, run_manager, **kw)

    model = CheckingModel(responses=[
        AIMessage(content='{"needs_plan": true, "intent": "t"}'),
        AIMessage(content="", tool_calls=[call(
            "run_code", {"code": "x"}, "1")]),
        AIMessage(content="", tool_calls=[call(
            "run_code", {"code": "x"}, "2")]),
        AIMessage(content="", tool_calls=[call(
            "run_code", {"code": "x"}, "3")]),
        AIMessage(content="", tool_calls=[call(
            "run_code", {"code": "x"}, "4")]),
        AIMessage(content="", tool_calls=[call(
            "terminate", {"summary": "locked"}, "5")]),
    ])
    result = backend.run_agent(model, session, "t")
    assert result["status"] == "terminated"
    # 3 real executions, 4th call locked without executing
    assert len(sandbox.commands) == 3
    assert session.tool_attempts["run_code"] == 3
    flat = "\n".join(c for batch in seen for c in batch)
    assert '"consecutive_failures": 1' in flat
    assert '"failures_remaining": 0' in flat
    assert "LOCKED" in flat


def test_system_prompt_prefers_run_code():
    assert "run_code" in backend.SYSTEM_PROMPT
    assert "parallel tool_calls" in backend.SYSTEM_PROMPT
