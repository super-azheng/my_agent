import json

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import backend


class FakeSandbox:
    def __init__(self):
        self.commands = []
        self.files = {}
        self.closed = False

    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        self.commands.append(command)
        return {"exit_code": 0, "stdout": "y" * 500, "stderr": ""}

    def write_file(self, path, content):
        self.files[path] = content
        return {"ok": True, "path": path}

    def read_file(self, path):
        return {"path": path, "content": self.files.get(path, "")}

    def close(self):
        self.closed = True
        return {"ok": True}


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def make_session(tmp_path, monkeypatch, conv="c1"):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    return backend.AgentSession(conv, FakeSandbox())


def test_plan_crud_and_json_file(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    tools = {t.name: t for t in backend.build_tools(session)}
    tools["plan_set"].invoke({"steps_json": json.dumps([
        {"seq": 1, "content": "a", "status": "todo"},
        {"seq": 2, "content": "b", "status": "todo"}])})
    assert session.plan_path.exists()
    assert session.plan_path.suffix == ".json"
    tools["plan_update_step"].invoke({"seq": 1, "status": "done"})
    plan = json.loads(tools["plan_get"].invoke({}))
    assert plan["steps"][0]["status"] == "done"
    assert plan["steps"][1]["status"] == "todo"


def test_full_react_flow_terminate_summary_files(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    model = FakeModel(responses=[
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content="计划", tool_calls=[call("plan_set", {
            "steps_json": json.dumps(
                [{"seq": 1, "content": "run", "status": "doing"}])}, "1")]),
        AIMessage(content="执行", tool_calls=[call(
            "exec_command", {"command": "echo hi"}, "2")]),
        AIMessage(content="", tool_calls=[call("terminate", {
            "summary": "done", "files_json": '["out.txt"]'}, "3")]),
    ])
    result = backend.run_agent(model, session, "task")
    assert result["status"] == "terminated"
    assert result["summary"] == "done"
    assert result["files"] == ["out.txt"]
    assert result["progress"] == ["计划", "执行"]
    # session directory isolation inside sandbox
    assert "sessions/c1" in session.sandbox.commands[0]


def test_observation_full_current_round_logged(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    seen = {}

    class CheckingModel(FakeModel):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            for m in messages:
                if m.type == "tool":
                    seen["obs_len"] = len(m.content)
            return super()._generate(messages, stop, run_manager, **kw)

    model = CheckingModel(responses=[
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content="", tool_calls=[call(
            "exec_command", {"command": "big"}, "1")]),
        AIMessage(content="", tool_calls=[call("terminate", {
            "summary": "ok"}, "2")]),
    ])
    backend.run_agent(model, session, "task")
    assert seen["obs_len"] > 500  # full result in current round
    assert "y" * 500 in session.log_path.read_text(encoding="utf-8")


def test_log_search_grep(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    session.log("tool_result", {"tool": "exec", "full_result": "needle here"})
    session.log("tool_result", {"tool": "exec", "full_result": "other"})
    hits = session.search_log("needle")["hits"]
    assert len(hits) == 1 and "needle" in hits[0]


def test_tool_attempt_limit_three(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)

    class FailingSandbox(FakeSandbox):
        def exec(self, command, timeout=60):
            self.commands.append(command)
            return {"exit_code": 1, "stdout": "", "stderr": "boom"}

    session.sandbox = FailingSandbox()
    responses = [AIMessage(content='{"needs_plan": true, "intent": "t"}')]
    responses += [AIMessage(content="", tool_calls=[call(
        "exec_command", {"command": "fail"}, str(i))]) for i in range(4)]
    responses.append(AIMessage(content="", tool_calls=[call(
        "terminate", {"summary": "give up"}, "9")]))
    result = backend.run_agent(FakeModel(responses=responses), session, "t")
    assert result["status"] == "terminated"
    assert len(session.sandbox.commands) == 3  # 4th blocked
    log = session.log_path.read_text(encoding="utf-8")
    assert "attempted more than 3" in log
    assert "LOCKED for the rest of this task" in log
    assert "不要再调用" in log
    assert '"failures_remaining": 0' in log.replace('\\"', '"')


def test_max_cycles_summary(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    responses = [AIMessage(content='{"needs_plan": true, "intent": "t"}')]
    responses += [AIMessage(content="thinking", tool_calls=[])
                  for _ in range(5)]
    result = backend.run_agent(FakeModel(responses=responses), session, "t",
                               max_cycles=3)
    assert result["status"] == "max_cycles"
    assert result["cycles"] == 3
    assert "plan" in result


def test_sandbox_file_tools_and_close(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    tools = {t.name: t for t in backend.build_tools(session)}
    tools["write_file"].invoke({"path": "a.txt", "content": "hello"})
    out = json.loads(tools["read_file"].invoke({"path": "a.txt"}))
    assert out["content"] == "hello"
    tools["create_sandbox"].invoke({})
    tools["close_sandbox"].invoke({})
    assert session.sandbox.closed is True


def test_file_tools_scoped_to_session_dir(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    tools = {t.name: t for t in backend.build_tools(session)}
    tools["write_file"].invoke({"path": "hello.py", "content": "print(1)"})
    assert "sessions/c1/hello.py" in session.sandbox.files
    tools["write_file"].invoke({"path": "shared/x.txt", "content": "s"})
    assert "shared/x.txt" in session.sandbox.files
    # Absolute /workspace/... resolves to the same real location exec
    # sees, not re-rooted under the session directory.
    tools["write_file"].invoke(
        {"path": "/workspace/shared/y.txt", "content": "s"})
    assert "shared/y.txt" in session.sandbox.files
    assert "sessions/c1//workspace/shared/y.txt" not in session.sandbox.files
    tools["write_file"].invoke(
        {"path": "/workspace/sessions/c1/z.txt", "content": "s"})
    assert "sessions/c1/z.txt" in session.sandbox.files
    # Other absolute paths are rejected, not silently rewritten.
    try:
        tools["write_file"].invoke({"path": "/tmp/x.txt", "content": "s"})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert "shared/<name>" in backend.SYSTEM_PROMPT
    assert "/workspace/shared" in backend.SYSTEM_PROMPT
    assert "failures_remaining" in backend.SYSTEM_PROMPT
    assert "LOCKED for the rest of this task" in backend.SYSTEM_PROMPT
    assert "对外服务（已开通，你能对外暴露端口）" in backend.SYSTEM_PROMPT
    assert "8080-8089" in backend.SYSTEM_PROMPT
    assert "9001-9010" in backend.SYSTEM_PROMPT
    assert "http://8.153.158.112:9001" in backend.SYSTEM_PROMPT


def test_failure_counts_reported_and_reset(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)

    class FlakySandbox(FakeSandbox):
        def __init__(self):
            super().__init__()
            self.results = [1, 1, 0, 1]

        def exec(self, command, timeout=60):
            self.commands.append(command)
            return {"exit_code": self.results.pop(0),
                    "stdout": "", "stderr": "boom"}

    session.sandbox = FlakySandbox()
    responses = [AIMessage(content='{"needs_plan": true, "intent": "t"}')]
    responses += [AIMessage(content="", tool_calls=[call(
        "exec_command", {"command": "x"}, str(i))]) for i in range(4)]
    responses.append(AIMessage(content="", tool_calls=[call(
        "terminate", {"summary": "done"}, "9")]))
    backend.run_agent(FakeModel(responses=responses), session, "t")
    log = session.log_path.read_text(encoding="utf-8").replace('\\"', '"')
    for fragment in ('"consecutive_failures": 1',
                     '"consecutive_failures": 2',
                     '"consecutive_failures": 0',
                     '"failure_limit": 3',
                     '"failures_remaining": 2',
                     '"failures_remaining": 1'):
        assert fragment in log, fragment


def test_multiple_plans_and_latest_update(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    tools = {t.name: t for t in backend.build_tools(session)}
    p1 = json.loads(tools["plan_create"].invoke({"steps_json": json.dumps(
        [{"seq": 1, "content": "a", "status": "todo"}])}))
    p2 = json.loads(tools["plan_create"].invoke({"steps_json": json.dumps(
        [{"seq": 1, "content": "b", "status": "todo"}])}))
    assert p1["plan_id"] == 1 and p2["plan_id"] == 2
    tools["plan_update_step"].invoke({"seq": 1, "status": "done"})
    plans = session.read_plans()["plans"]
    assert plans[0]["steps"][0]["status"] == "todo"
    assert plans[1]["steps"][0]["status"] == "done"
    assert session.plan_path.name == "plans.json"


def test_no_plan_message(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    model = FakeModel(responses=[AIMessage(content=json.dumps(
        {"needs_plan": False, "intent": "greeting",
         "direct_answer": "你好"}))])
    result = backend.run_agent(model, session, "你好")
    assert result["plans"] == []
