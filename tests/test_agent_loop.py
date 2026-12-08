"""Verify the Plan + ReAct loop with a scripted fake model.

Run: python tests/test_agent_loop.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
os.environ["AGENT_LOG_ROOT"] = tempfile.mkdtemp()

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import backend


class FakeSandbox:
    def ensure_sandbox(self):
        return {"sandbox_id": "fake"}

    def exec(self, command, timeout=60):
        return {"exit_code": 0, "stdout": "x" * 500, "stderr": ""}

    def write_file(self, path, content):
        return {"ok": True}

    def read_file(self, path):
        return {"content": "hello"}

    def close(self):
        return {"ok": True}


def tool_call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def main():
    responses = [
        AIMessage(content='{"needs_plan": true, "intent": "task"}'),
        AIMessage(content="先制定计划", tool_calls=[tool_call(
            "plan_set",
            {"steps_json": json.dumps([
                {"seq": 1, "content": "执行命令", "status": "todo"},
                {"seq": 2, "content": "总结", "status": "todo"}])},
            "c1")]),
        AIMessage(content="执行第一步", tool_calls=[tool_call(
            "exec_command", {"command": "echo hi"}, "c2")]),
        AIMessage(content="", tool_calls=[tool_call(
            "terminate",
            {"summary": "完成了", "files_json": '["result.txt"]'}, "c3")]),
    ]
    class FakeModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = FakeModel(responses=responses)
    session = backend.AgentSession("test-conv", FakeSandbox())
    result = backend.run_agent(model, session, "做个测试任务")
    assert result["status"] == "terminated", result
    assert result["summary"] == "完成了"
    assert result["files"] == ["result.txt"]
    assert result["plan"]["steps"][0]["content"] == "执行命令"
    log = session.log_path.read_text(encoding="utf-8")
    assert "x" * 500 in log, "full tool result must be in log file"
    print("PASS", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
