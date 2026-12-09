import json

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage

import backend


class FakeSandbox:
    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        return {"exit_code": 0, "stdout": "z" * 1000, "stderr": ""}

    def write_file(self, path, content):
        return {"ok": True}

    def read_file(self, path):
        return {"path": path, "content": ""}

    def close(self):
        return {"ok": True}


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def make_session(tmp_path, monkeypatch, conv="c1"):
    monkeypatch.setattr(backend, "LOG_ROOT", tmp_path)
    return backend.AgentSession(conv, FakeSandbox())


def test_full_then_digest_then_retrieve_by_index(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    seen = []

    class CheckingModel(FakeModel):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            seen.append([m.content for m in messages if m.type == "tool"])
            return super()._generate(messages, stop, run_manager, **kw)

    model = CheckingModel(responses=[
        AIMessage(content='{"needs_plan": true, "intent": "t"}'),
        AIMessage(content="", tool_calls=[call(
            "exec_command", {"command": "big"}, "1")]),
        # this generation sees the full result; it asks search_log #1
        AIMessage(content="", tool_calls=[call(
            "search_log", {"index": 1}, "2")]),
        AIMessage(content="", tool_calls=[call(
            "terminate", {"summary": "ok"}, "3")]),
    ])
    result = backend.run_agent(model, session, "t")
    assert result["status"] == "terminated"
    # generation after exec: full 1000-char stdout present
    assert any("z" * 1000 in c for c in seen[2])
    # generation after search_log: exec result compressed to digest,
    # search_log result (fresh) carries the full text back
    last = seen[3]
    digest = [c for c in last if c.startswith("[tool call #1")]
    assert digest and "z" * 1000 not in digest[0]
    assert "search_log index=1" in digest[0]
    assert any("z" * 1000 in c for c in last if not c.startswith("[tool"))
    # direct retrieval
    got = session.search_log(index=1)
    assert "z" * 1000 in got["full_result"]
    assert session.search_log(index=999)["error"]


def test_index_increases_across_tasks(tmp_path, monkeypatch):
    s1 = make_session(tmp_path, monkeypatch)
    assert s1.record_tool_result("exec_command", {}, "a") == 1
    assert s1.record_tool_result("exec_command", {}, "b") == 2
    s2 = make_session(tmp_path, monkeypatch)  # next task, same conv
    assert s2.record_tool_result("exec_command", {}, "c") == 3
    other = make_session(tmp_path, monkeypatch, conv="c2")
    assert other.record_tool_result("exec_command", {}, "d") == 1


def test_oversize_capped_with_index_note(tmp_path, monkeypatch):
    full = "q" * (backend.OBSERVATION_FULL_LIMIT + 5000)
    obs = backend.full_observation(full, 7)
    assert len(obs) < len(full)
    assert "search_log index=7" in obs
    assert backend.full_observation("short", 1) == "short"


def test_keyword_search_still_works(tmp_path, monkeypatch):
    session = make_session(tmp_path, monkeypatch)
    session.record_tool_result("exec_command", {}, "needle here")
    hits = session.search_log("needle")["hits"]
    assert len(hits) == 1 and "needle" in hits[0]


def test_digest_preserves_pairing_and_snapshot_index(tmp_path, monkeypatch):
    msg = ToolMessage(content="w" * 500, tool_call_id="abc",
                      additional_kwargs={"tool_call_index": 3,
                                         "tool_name": "read_file"})
    out = backend.context_messages([msg], fresh_tool_call_ids=set())
    assert out[0].tool_call_id == "abc"
    assert out[0].content.startswith("[tool call #3 read_file]")
    fresh = backend.context_messages([msg], fresh_tool_call_ids={"abc"})
    assert fresh[0].content == "w" * 500
    snap = backend.serialize_messages([msg])
    assert snap[0]["additional_kwargs"]["tool_call_index"] == 3
