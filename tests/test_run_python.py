import json
import os
import subprocess
import sys

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel)
from langchain_core.messages import AIMessage

import backend

KERNEL = os.path.join(os.path.dirname(__file__), "..", "sandbox",
                      "kernel.py")


class KernelProcess:
    """Drive sandbox/kernel.py directly over its JSON-line protocol."""

    def __init__(self):
        self.proc = subprocess.Popen(
            [sys.executable, KERNEL, "test-session"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.recv()["type"] == "ready"

    def send(self, message):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def recv(self):
        return json.loads(self.proc.stdout.readline())

    def exec(self, code, timeout=10):
        self.send({"type": "exec", "code": code, "timeout": timeout})
        return self.recv()

    def close(self):
        self.proc.kill()


def test_kernel_variables_survive_across_rounds():
    kernel = KernelProcess()
    try:
        out = kernel.exec("x = 41\nprint('hi')")
        assert out["stdout"] == "hi\n" and out["error"] is None
        out = kernel.exec("x + 1")
        assert out["result"] == "42"
    finally:
        kernel.close()


def test_kernel_error_traceback_and_kernel_survives():
    kernel = KernelProcess()
    try:
        kernel.exec("x = 7")
        out = kernel.exec("1 / 0")
        assert "ZeroDivisionError" in out["error"]
        out = kernel.exec("x")
        assert out["result"] == "7"  # state kept after the error
    finally:
        kernel.close()


def test_kernel_tool_function_emits_request_and_resumes():
    kernel = KernelProcess()
    try:
        kernel.send({"type": "exec", "timeout": 10,
                     "code": "r = web_search('crewai')\nr['results']"})
        request = kernel.recv()
        assert request["type"] == "tool_request"
        assert request["tool"] == "web_search"
        assert request["args"] == {"query": "crewai"}
        kernel.send({"type": "tool_result", "id": request["id"],
                     "result": {"results": ["a", "b"]}})
        out = kernel.recv()
        assert out["result"] == "['a', 'b']" and out["error"] is None
    finally:
        kernel.close()


def test_kernel_reset_clears_state():
    kernel = KernelProcess()
    try:
        kernel.exec("x = 1")
        kernel.send({"type": "reset"})
        assert kernel.recv()["type"] == "reset_done"
        out = kernel.exec("x")
        assert "NameError" in out["error"]
        # Tool functions are re-injected after reset.
        kernel.send({"type": "exec", "timeout": 10,
                     "code": "callable(web_search)"})
        assert kernel.recv()["result"] == "True"
    finally:
        kernel.close()


def test_kernel_timeout_interrupts_but_survives():
    kernel = KernelProcess()
    try:
        kernel.exec("x = 3")
        out = kernel.exec("import time; time.sleep(5)", timeout=1)
        assert out["timed_out"] is True
        assert "TimeoutError" in out["error"]
        assert kernel.exec("x")["result"] == "3"
    finally:
        kernel.close()


class FakeKernelSandbox:
    """Scripted kernel replies for backend-level run_python tests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.tool_results = []
        self.resets = 0

    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def kernel_exec(self, session_id, code, timeout=180):
        return self.replies.pop(0)

    def kernel_tool_result(self, session_id, request_id, result,
                           timeout=180):
        self.tool_results.append((request_id, result))
        return self.replies.pop(0)

    def kernel_reset(self, session_id):
        self.resets += 1
        return {"ok": True}

    def read_file(self, path):
        return {"path": path, "content": "file-body"}

    def close(self):
        return {"ok": True}


def make_tools(tmp_path, monkeypatch, sandbox, conv="c1"):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    session = backend.AgentSession(conv, sandbox)
    return session, {t.name: t for t in backend.build_tools(session)}


def test_run_python_relays_inner_tool_through_guardrails(
        tmp_path, monkeypatch):
    sandbox = FakeKernelSandbox([
        {"status": "tool_request", "id": 1, "tool": "read_file",
         "args": {"path": "shared/a.txt"}},
        {"status": "done", "stdout": "", "result": "'file-body'",
         "error": None, "timed_out": False, "state_reset": False},
    ])
    session, tools = make_tools(tmp_path, monkeypatch, sandbox)
    out = json.loads(tools["run_python"].invoke(
        {"code": "read_file('shared/a.txt')['content']"}))
    assert out["result"] == "'file-body'"
    assert out["inner_tool_calls"][0]["tool"] == "read_file"
    assert out["inner_tool_calls"][0]["ok"] is True
    # Inner call went through guardrails: indexed + counted + the
    # kernel received the annotated observation dict.
    assert out["inner_tool_calls"][0]["tool_call_index"] == 1
    assert session.tool_attempts["read_file"] == 0
    _, delivered = sandbox.tool_results[0]
    assert delivered["content"] == "file-body"
    assert delivered["consecutive_failures"] == 0


def test_run_python_rejects_non_kernel_tool(tmp_path, monkeypatch):
    sandbox = FakeKernelSandbox([
        {"status": "tool_request", "id": 1, "tool": "terminate",
         "args": {"summary": "x"}},
        {"status": "done", "stdout": "", "result": None,
         "error": None, "timed_out": False, "state_reset": False},
    ])
    _, tools = make_tools(tmp_path, monkeypatch, sandbox)
    out = json.loads(tools["run_python"].invoke({"code": "terminate()"}))
    assert out["inner_tool_calls"][0]["ok"] is False
    assert "not available inside run_python" in \
        sandbox.tool_results[0][1]["error"]


def test_run_python_reset_flag(tmp_path, monkeypatch):
    sandbox = FakeKernelSandbox([
        {"status": "done", "stdout": "", "result": "1",
         "error": None, "timed_out": False, "state_reset": False}])
    _, tools = make_tools(tmp_path, monkeypatch, sandbox)
    tools["run_python"].invoke({"code": "1", "reset": True})
    assert sandbox.resets == 1


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def test_run_python_failure_count_and_lock(tmp_path, monkeypatch):
    error_reply = {"status": "done", "stdout": "", "result": None,
                   "error": "Traceback: boom", "timed_out": False,
                   "state_reset": False}
    sandbox = FakeKernelSandbox([dict(error_reply) for _ in range(3)])
    session, _ = make_tools(tmp_path, monkeypatch, sandbox)
    model = FakeModel(responses=[
        AIMessage(content='{"needs_plan": true, "intent": "t"}'),
        AIMessage(content="", tool_calls=[call(
            "run_python", {"code": "boom"}, "1")]),
        AIMessage(content="", tool_calls=[call(
            "run_python", {"code": "boom"}, "2")]),
        AIMessage(content="", tool_calls=[call(
            "run_python", {"code": "boom"}, "3")]),
        AIMessage(content="", tool_calls=[call(
            "run_python", {"code": "boom"}, "4")]),
        AIMessage(content="", tool_calls=[call(
            "terminate", {"summary": "locked"}, "5")]),
    ])
    result = backend.run_agent(model, session, "t")
    assert result["status"] == "terminated"
    assert session.tool_attempts["run_python"] == 3
    assert sandbox.replies == []  # 4th call locked, kernel not touched


def test_system_prompt_describes_persistent_kernel():
    prompt = backend.SYSTEM_PROMPT
    assert "run_python" in prompt
    assert "PERSISTENT" in prompt
    assert "web_search(query)" in prompt
    assert "write_file(path, content)" in prompt
    assert "fix ONLY the failing" in prompt
    # Kernel path rules + no re-reading just-written files.
    assert 'SHARED="/workspace/shared"' in prompt
    assert "SESSION_DIR" in prompt
    assert 'open("shared/x") fails' in prompt
    assert "WRITTEN FILE IS CORRECT BY DEFAULT" in prompt
    assert "by ANY means" in prompt
    assert "ONLY trigger to look back" in prompt
    assert "not even one word" in prompt
    assert "never re-run a succeeded script" in prompt
    assert "ONE program that" in prompt
    assert "produces ALL artifacts in a single run" in prompt


def test_kernel_shared_and_session_dir_constants():
    kernel = KernelProcess()
    try:
        out = kernel.exec("SHARED")
        assert out["result"] == "'/workspace/shared'"
        out = kernel.exec("SESSION_DIR")
        assert out["result"] == "'/workspace/sessions/test-session'"
        # Constants survive reset (variables cleared, paths stay).
        kernel.exec("x = 1")
        kernel.send({"type": "reset"})
        assert kernel.recv()["type"] == "reset_done"
        out = kernel.exec("SHARED")
        assert out["result"] == "'/workspace/shared'"
        out = kernel.exec("x")
        assert "NameError" in out["error"]
    finally:
        kernel.close()
