"""Conversation history must reach every model call, capped, and a
no-plan direct answer must not carry the conversation's old plan."""
import json

from langchain_core.messages import AIMessage, AIMessageChunk

import backend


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


class RecordingModel:
    """Scripted replies; records the messages of every stream call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools, **kwargs):
        return self

    def stream(self, messages):
        self.calls.append(list(messages))
        msg = self.responses.pop(0)
        if msg.content:
            yield AIMessageChunk(content=msg.content)
        for call in msg.tool_calls or []:
            yield AIMessageChunk(content="", tool_call_chunks=[{
                "name": call["name"],
                "args": json.dumps(call["args"], ensure_ascii=False),
                "id": call["id"], "index": 0, "type": "tool_call_chunk"}])


def make(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    return backend.AgentSession("c1", FakeSandbox())


HISTORY = [
    {"role": "user", "content": "给我讲一下 CrewAI 是什么"},
    {"role": "assistant", "content": "CrewAI 是多智能体编排框架。"},
]


def kinds(messages):
    return [(type(m).__name__, m.content) for m in messages]


def test_direct_answer_sees_history_and_no_old_plan(tmp_path, monkeypatch):
    session = make(tmp_path, monkeypatch)
    # an old plan from an earlier task in this conversation
    session.create_plan([{"seq": 1, "content": "old", "status": "done"}])
    model = RecordingModel([
        AIMessage(content='{"needs_plan": false, "intent": "follow-up"}'),
        AIMessage(content="不是实时的。"),
    ])
    result = backend.run_agent(model, session, "你这是最新信息吗",
                               history=HISTORY)
    assert result["summary"] == "不是实时的。"
    assert result["plan"] is None and result["plans"] == []
    # both intent judging and the direct answer saw the history,
    # in order, between system prompt and the current message
    for call in model.calls:
        seen = kinds(call)
        assert seen[0][0] == "SystemMessage"
        assert seen[1] == ("HumanMessage", "给我讲一下 CrewAI 是什么")
        assert seen[2] == ("AIMessage", "CrewAI 是多智能体编排框架。")
        assert seen[3] == ("HumanMessage", "你这是最新信息吗")


def test_react_loop_sees_history(tmp_path, monkeypatch):
    session = make(tmp_path, monkeypatch)
    model = RecordingModel([
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content="", tool_calls=[{
            "name": "terminate",
            "args": {"summary": "done", "files_json": "[]"},
            "id": "1", "type": "tool_call"}]),
    ])
    result = backend.run_agent(model, session, "把刚才说的写成文件",
                               history=HISTORY)
    assert result["summary"] == "done"
    react_call = kinds(model.calls[1])
    assert react_call[0][0] == "SystemMessage"
    assert react_call[1] == ("HumanMessage", "给我讲一下 CrewAI 是什么")
    assert react_call[2] == ("AIMessage", "CrewAI 是多智能体编排框架。")
    assert react_call[3][0] == "HumanMessage"
    assert "把刚才说的写成文件" in react_call[3][1]
    # terminated without touching any plan: no old plan attached
    assert result["plan"] is None and result["plans"] == []


def test_history_caps_and_validation():
    history = [{"role": "user", "content": "m{}".format(i)}
               for i in range(25)]
    history.append({"role": "assistant", "content": "x" * 5000})
    history.append({"role": "system", "content": "nope"})
    history.append({"role": "user", "content": 123})
    history.append("garbage")
    history.append({"role": "user", "content": "   "})
    messages = backend.history_messages(history)
    assert len(messages) == backend.HISTORY_MAX_MESSAGES == 20
    # oldest dropped first: 26 valid entries, keep the last 20
    assert messages[0].content == "m6"
    assert len(messages[-1].content) == backend.HISTORY_MAX_CHARS == 4000
    assert backend.history_messages(None) == []
    assert backend.history_messages("nope") == []
