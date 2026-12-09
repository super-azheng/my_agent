import json

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import backend


class FakeSandbox:
    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        return {"exit_code": 0, "stdout": "ok", "stderr": ""}

    def write_file(self, path, content):
        return {"ok": True, "path": path}

    def read_file(self, path):
        return {"path": path, "content": ""}

    def close(self):
        return {"ok": True}


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


BIG = "\n".join("line {} {}".format(i, "x" * 40) for i in range(100))


def test_large_arg_digested_in_later_rounds_and_retrievable(tmp_path,
                                                            monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    session = backend.AgentSession("c1", FakeSandbox())
    seen = []

    class CheckingModel(FakeModel):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            seen.append(messages)
            return super()._generate(messages, stop, run_manager, **kw)

    model = CheckingModel(responses=[
        AIMessage(content='{"needs_plan": true, "intent": "t"}'),
        AIMessage(content="", tool_calls=[call(
            "write_file", {"path": "shared/big.py", "content": BIG}, "1")]),
        # next generation: write_file is fresh, then exec runs
        AIMessage(content="", tool_calls=[call(
            "exec_command", {"command": "ls"}, "2")]),
        AIMessage(content="", tool_calls=[call(
            "terminate", {"summary": "ok"}, "3")]),
    ])
    result = backend.run_agent(model, session, "t")
    assert result["status"] == "terminated"
    # generation right after write_file: full content still present
    fresh_args = [c["args"] for m in seen[2]
                  for c in (getattr(m, "tool_calls", None) or [])]
    assert any(a.get("content") == BIG for a in fresh_args)
    # following generation: replaced by index reference
    later_args = [c["args"] for m in seen[3]
                  for c in (getattr(m, "tool_calls", None) or [])]
    refs = [a["content"] for a in later_args if "content" in a]
    assert refs and BIG not in refs[0]
    assert "large content indexed" in refs[0]
    assert "path=shared/big.py" in refs[0]
    assert "search_log index=1" in refs[0]
    assert "{} chars".format(len(BIG)) in refs[0]
    # canonical retrieval: full text and line range by index
    got = session.search_log(index=1)
    assert got["args"]["content"] == BIG
    part = session.search_log(index=1, start_line=2, end_line=3)
    assert part["total_lines"] == 100
    assert part["text"].splitlines()[0].startswith("line 1 ")
    assert len(part["text"].splitlines()) == 2


def test_small_arg_not_replaced_and_pairing_kept():
    msg = AIMessage(content="hi", tool_calls=[
        call("write_file", {"path": "a.py", "content": "small"}, "9"),
        call("run_python", {"code": BIG}, "10")])
    out = backend.context_messages([msg], fresh_tool_call_ids=set(),
                                   index_by_call_id={"9": 4, "10": 5})
    calls = out[0].tool_calls
    assert calls[0]["args"]["content"] == "small"
    assert calls[0]["id"] == "9" and calls[1]["id"] == "10"
    assert "search_log index=5" in calls[1]["args"]["code"]
    # original canonical message untouched (snapshot keeps full text)
    assert msg.tool_calls[1]["args"]["code"] == BIG
    snap = backend.serialize_messages([msg])
    assert snap[0]["tool_calls"][1]["args"]["code"] == BIG
    # fresh round stays complete
    fresh = backend.context_messages([msg], fresh_tool_call_ids={"10"},
                                     index_by_call_id={"10": 5})
    assert fresh[0].tool_calls[1]["args"]["code"] == BIG


def test_plan_termination_criteria_stored_and_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    session = backend.AgentSession("c1", FakeSandbox())
    tools = {t.name: t for t in backend.build_tools(session)}
    plan = json.loads(tools["plan_create"].invoke({
        "steps_json": json.dumps(
            [{"seq": 1, "content": "s", "status": "todo"}]),
        "termination_criteria": "shared/a.png 与 shared/report.md 存在"
                                "且脚本 exit_code 0"}))
    assert plan["termination_criteria"].startswith("shared/a.png")
    assert plan["steps"][0]["content"] == "s"
    # old plans without the field / no criteria still work (frontend
    # renders steps; extra field is additive)
    plan2 = json.loads(tools["plan_create"].invoke({
        "steps_json": "[]"}))
    assert plan2["termination_criteria"] == ""
    assert session.latest_plan()["plan_id"] == plan2["plan_id"]
    prompt = backend.SYSTEM_PROMPT
    assert "termination_criteria" in prompt
    assert "do NOT keep" in prompt and "polishing" in prompt
    assert "large" in prompt and "search_log index=N" in prompt
