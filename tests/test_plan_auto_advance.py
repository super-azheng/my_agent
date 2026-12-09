import json
import subprocess

from langchain_core.language_models.fake_chat_models import \
    FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import backend


class FakeSandbox:
    """Sandbox backed by a tmp dir; exec runs locally with the
    /workspace root remapped, so the real checker script runs."""

    def __init__(self, root):
        self.root = root

    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        command = command.replace("/workspace", str(self.root))
        proc = subprocess.run(command, shell=True, capture_output=True,
                              text=True, timeout=30)
        return {"exit_code": proc.returncode, "stdout": proc.stdout,
                "stderr": proc.stderr}

    def write_file(self, path, content):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "path": path}

    def read_file(self, path):
        target = self.root / path
        if not target.exists():
            return {"error": "sandbox HTTP 404",
                    "detail": "file not found"}
        return {"path": path,
                "content": target.read_text(encoding="utf-8")}

    def close(self):
        return {"ok": True}


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def make_session(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path / "logs")
    root = tmp_path / "ws"
    root.mkdir()
    session = backend.AgentSession("c1", FakeSandbox(root))
    tools = {t.name: t for t in backend.build_tools(session)}
    return session, tools, root


def invoke(session, tools, name, args):
    full, failed, _ = backend.guarded_tool_invoke(
        session, name, args, tools[name].invoke)
    return json.loads(full), failed


STEPS = [
    {"seq": 1, "content": "gen data", "status": "doing",
     "artifacts": ["shared/data.csv"],
     "checks": [{"type": "csv_rows", "path": "shared/data.csv",
                 "min_rows": 3}]},
    {"seq": 2, "content": "report", "status": "todo",
     "artifacts": ["shared/report.md"],
     "checks": [{"type": "contains", "path": "shared/report.md",
                 "text": "异常"}]},
    {"seq": 3, "content": "wrap up", "status": "todo"},
]


def test_artifact_and_checks_auto_done_next_doing(tmp_path, monkeypatch):
    session, tools, _ = make_session(tmp_path, monkeypatch)
    events = []
    session.event_sink = lambda t, **f: events.append((t, f))
    tools["plan_create"].invoke({
        "steps_json": json.dumps(STEPS),
        "termination_criteria": "csv+report in shared"})
    obs, failed = invoke(session, tools, "write_file", {
        "path": "shared/data.csv",
        "content": "date,amount\n2025-01-01,1\n2025-01-02,2\n"
                   "2025-01-03,3\n"})
    assert not failed
    updates = obs["plan_auto_updates"]
    assert [(u["seq"], u["status"]) for u in updates] == [
        (1, "done"), (2, "doing")]
    assert "csv data rows 3" in updates[0]["evidence"]
    assert "plan_update_step" in obs["plan_note"]
    steps = session.latest_plan()["steps"]
    assert [s["status"] for s in steps] == ["done", "doing", "todo"]
    # plan event pushed for the frontend
    assert any(t == "plan" for t, _ in events)


def test_checks_not_passing_no_advance(tmp_path, monkeypatch):
    session, tools, _ = make_session(tmp_path, monkeypatch)
    tools["plan_create"].invoke({"steps_json": json.dumps(STEPS)})
    obs, _ = invoke(session, tools, "write_file", {
        "path": "shared/data.csv", "content": "date,amount\nonly,1\n"})
    assert "plan_auto_updates" not in obs
    steps = session.latest_plan()["steps"]
    assert [s["status"] for s in steps] == ["doing", "todo", "todo"]


def test_skip_multiple_steps_at_once(tmp_path, monkeypatch):
    session, tools, root = make_session(tmp_path, monkeypatch)
    tools["plan_create"].invoke({"steps_json": json.dumps(STEPS)})
    # one exec produces both artifacts
    obs, failed = invoke(session, tools, "exec_command", {"command":
        "mkdir -p /workspace/shared && "
        "printf 'd,a\\n1,1\\n2,2\\n3,3\\n' > /workspace/shared/data.csv && "
        "printf '异常月份分析\\n' > /workspace/shared/report.md"})
    assert not failed
    steps = session.latest_plan()["steps"]
    assert [s["status"] for s in steps] == ["done", "done", "doing"]


def test_stale_artifact_does_not_count_until_rewritten(tmp_path,
                                                       monkeypatch):
    session, tools, root = make_session(tmp_path, monkeypatch)
    (root / "shared").mkdir()
    (root / "shared" / "data.csv").write_text(
        "d,a\n1,1\n2,2\n3,3\n", encoding="utf-8")
    tools["plan_create"].invoke({"steps_json": json.dumps(STEPS)})
    obs, _ = invoke(session, tools, "exec_command",
                    {"command": "echo hi"})
    assert "plan_auto_updates" not in obs
    assert session.latest_plan()["steps"][0]["status"] == "doing"
    obs, _ = invoke(session, tools, "write_file", {
        "path": "shared/data.csv",
        "content": "d,a\n1,1\n2,2\n3,3\n4,4\n"})
    assert session.latest_plan()["steps"][0]["status"] == "done"


def test_locked_tool_marks_current_step_failed(tmp_path, monkeypatch):
    session, tools, _ = make_session(tmp_path, monkeypatch)
    tools["plan_create"].invoke({"steps_json": json.dumps(STEPS)})
    obs = None
    for _ in range(3):
        obs, failed = invoke(session, tools, "read_file",
                             {"path": "shared/nope.txt"})
        assert failed
    assert obs["failures_remaining"] == 0
    assert [(u["seq"], u["status"]) for u in obs["plan_auto_updates"]] \
        == [(1, "failed"), (2, "doing")]
    assert session.latest_plan()["steps"][0]["status"] == "failed"


def test_manual_status_wins_over_auto(tmp_path, monkeypatch):
    session, tools, _ = make_session(tmp_path, monkeypatch)
    tools["plan_create"].invoke({"steps_json": json.dumps(STEPS)})
    # model manually marks step1 done (checks would fail) and step2
    # failed; auto-advance must not override either
    tools["plan_update_step"].invoke({"seq": 1, "status": "done"})
    tools["plan_update_step"].invoke({"seq": 2, "status": "failed"})
    invoke(session, tools, "write_file", {
        "path": "shared/report.md", "content": "异常\n"})
    steps = session.latest_plan()["steps"]
    assert [s["status"] for s in steps] == ["done", "failed", "todo"]


def test_no_declaration_steps_unchanged(tmp_path, monkeypatch):
    session, tools, _ = make_session(tmp_path, monkeypatch)
    tools["plan_create"].invoke({"steps_json": json.dumps([
        {"seq": 1, "content": "a", "status": "doing"},
        {"seq": 2, "content": "b", "status": "todo"}])})
    obs, _ = invoke(session, tools, "exec_command",
                    {"command": "echo ok"})
    assert "plan_auto_updates" not in obs
    steps = session.latest_plan()["steps"]
    assert [s["status"] for s in steps] == ["doing", "todo"]


def test_checker_script_types(tmp_path):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "a.png").write_bytes(
        b"\x89PNG\r\n\x1a\n" + b"x" * 100)
    spec = [{"seq": 1, "artifacts": ["shared/a.png"], "checks": [
        {"type": "image_openable", "path": "shared/a.png"},
        {"type": "min_size", "path": "shared/a.png", "bytes": 50},
        {"type": "exit_code_zero"}]}]
    proc = subprocess.run(
        backend.plan_check_command(spec, root=str(tmp_path)),
        shell=True, capture_output=True, text=True, timeout=30)
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    # PNG magic present but PIL verify may reject the fake body;
    # either way the checker reports evidence, never crashes
    assert "1" in result and result["1"]["evidence"]
    assert "shared/a.png" in result["1"]["signatures"]


def test_intent_and_plan_merged_one_call(tmp_path, monkeypatch):
    session, tools, _ = make_session(tmp_path, monkeypatch)
    events = []
    intent = json.dumps({
        "needs_plan": True, "intent": "make files",
        "plan": {"steps": STEPS,
                 "termination_criteria": "csv+report in shared"}},
        ensure_ascii=False)
    model = FakeModel(responses=[
        AIMessage(content=intent),
        AIMessage(content="", tool_calls=[call(
            "terminate", {"summary": "done"}, "1")]),
    ])
    result = backend.run_agent(
        model, session, "make files",
        emit=lambda t, **f: events.append((t, f)))
    assert result["status"] == "terminated"
    # plan created from the intent reply, no plan_create round spent
    assert result["plan"]["termination_criteria"] == \
        "csv+report in shared"
    assert result["plan"]["steps"][0]["artifacts"] == ["shared/data.csv"]
    assert any(t == "plan" for t, _ in events)
    tool_events = [f for t, f in events if t == "tool"]
    assert [f["tool"] for f in tool_events] == ["terminate"]


def test_simple_question_no_plan(tmp_path, monkeypatch):
    session, tools, _ = make_session(tmp_path, monkeypatch)
    model = FakeModel(responses=[
        AIMessage(content=json.dumps(
            {"needs_plan": False, "intent": "chat", "plan": None})),
        AIMessage(content="你好"),
    ])
    result = backend.run_agent(model, session, "你好")
    assert result["plan"] is None and result["plans"] == []
    assert result["summary"] == "你好"
