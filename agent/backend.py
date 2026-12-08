#!/usr/bin/env python3
"""Plan + ReAct agent backend (LangChain), minimal controllable chunk.

Intent (user-confirmed, see agent/README.md):
- First produce an overall Plan, then loop plan/execute/observe.
- Max 100 ReAct cycles; at the limit, summarize done/not-done/next.
- Tools: sandbox tools, Plan CRUD, termination tool.
- Tool results fed back to the model are truncated to 200 chars;
  full results and all context originals go to searchable log files.
- Plan is a JSON file, at most one per conversation, shown live in UI.
- Model text for humans uses the normal text channel, not a tool.

The loop is written out explicitly (not a black-box executor) so every
step can be predicted, explained, and modified.
"""
import json
import os
import time
import urllib.request
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

SANDBOX_URL = os.environ.get("SANDBOX_URL", "http://127.0.0.1:8765")
SANDBOX_TOKEN = os.environ.get("SANDBOX_TOKEN", "")
LOG_ROOT = Path(os.environ.get("AGENT_LOG_ROOT", "/var/lib/my-agent/logs"))
MAX_CYCLES = 100
OBSERVATION_LIMIT = 200
MAX_TOOL_ATTEMPTS = 3

SYSTEM_PROMPT = """You are a Plan + ReAct agent.
First, use the plan tools to write an overall plan (steps with sequence
number, content, status). Then loop: think, call a tool, observe.
Update plan step statuses as you go. A tool may be attempted at most
3 times; after each failure, adjust before retrying. If a step fails
3 times, revise the plan or terminate. When the task is complete,
call the terminate tool with a summary and the list of files produced.
Tool observations are truncated to 200 characters; full results are in
the log files and can be retrieved with the log search tool.
Text you output normally is shown to the user as progress."""


class SandboxClient:
    def __init__(self, base_url=SANDBOX_URL, token=SANDBOX_TOKEN):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.sandbox_id = None

    def _call(self, method, path, body=None):
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={"Authorization": "Bearer " + self.token,
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return {"error": "sandbox HTTP {}".format(exc.code),
                    "detail": exc.read().decode(errors="replace")}

    def ensure_sandbox(self):
        if not self.sandbox_id:
            result = self._call("POST", "/sandboxes", {})
            if "sandbox_id" in result:
                self.sandbox_id = result["sandbox_id"]
            else:
                return result
        return {"sandbox_id": self.sandbox_id}

    def exec(self, command, timeout=60):
        ready = self.ensure_sandbox()
        if "error" in ready:
            return ready
        return self._call("POST", "/sandboxes/{}/exec".format(self.sandbox_id),
                          {"command": command, "timeout": timeout})

    def write_file(self, path, content):
        ready = self.ensure_sandbox()
        if "error" in ready:
            return ready
        return self._call("POST", "/sandboxes/{}/files/write".format(self.sandbox_id),
                          {"path": path, "content": content})

    def read_file(self, path):
        ready = self.ensure_sandbox()
        if "error" in ready:
            return ready
        return self._call("POST", "/sandboxes/{}/files/read".format(self.sandbox_id),
                          {"path": path})

    def close(self):
        if self.sandbox_id:
            result = self._call("DELETE", "/sandboxes/{}".format(self.sandbox_id))
            self.sandbox_id = None
            return result
        return {"ok": True, "note": "no sandbox open"}


class AgentSession:
    """One conversation: its own log file, plan file, sandbox directory."""

    def __init__(self, conversation_id, sandbox):
        self.conversation_id = conversation_id
        self.sandbox = sandbox
        self.dir = LOG_ROOT / conversation_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "context.jsonl"
        self.plan_path = self.dir / "plan.json"
        self.terminated = None
        self.tool_attempts = {}

    def log(self, kind, payload):
        entry = {"ts": time.time(), "kind": kind, "payload": payload}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_plan(self):
        if self.plan_path.exists():
            return json.loads(self.plan_path.read_text(encoding="utf-8"))
        return {"steps": []}

    def write_plan(self, plan):
        self.plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log("plan", plan)
        return plan

    def search_log(self, keyword):
        hits = []
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                if keyword in line:
                    hits.append(line)
        return {"keyword": keyword, "hits": hits[-20:]}


def build_tools(session):
    @tool
    def plan_set(steps_json: str) -> str:
        """Set the overall plan. steps_json: JSON list of
        {"seq": int, "content": str, "status": "todo|doing|done|failed"}."""
        steps = json.loads(steps_json)
        return json.dumps(session.write_plan({"steps": steps}),
                          ensure_ascii=False)

    @tool
    def plan_get() -> str:
        """Get the current plan."""
        return json.dumps(session.read_plan(), ensure_ascii=False)

    @tool
    def plan_update_step(seq: int, status: str, content: str = "") -> str:
        """Update one plan step's status (and optionally content)."""
        plan = session.read_plan()
        for step in plan["steps"]:
            if step.get("seq") == seq:
                step["status"] = status
                if content:
                    step["content"] = content
        return json.dumps(session.write_plan(plan), ensure_ascii=False)

    @tool
    def exec_command(command: str, timeout: int = 60) -> str:
        """Execute a shell command in the sandbox."""
        workdir = "sessions/{}".format(session.conversation_id)
        wrapped = "mkdir -p /workspace/{} && cd /workspace/{} && {}".format(
            workdir, workdir, command)
        return json.dumps(session.sandbox.exec(wrapped, timeout),
                          ensure_ascii=False)

    def scoped(path):
        # File tools and exec share the session directory, so a file
        # written here is visible to commands run there. Paths under
        # shared/ stay shared across conversations.
        if path.startswith(("sessions/", "shared/")):
            return path
        return "sessions/{}/{}".format(session.conversation_id, path)

    @tool
    def read_file(path: str) -> str:
        """Read a file from the sandbox workspace (session directory)."""
        return json.dumps(session.sandbox.read_file(scoped(path)),
                          ensure_ascii=False)

    @tool
    def write_file(path: str, content: str) -> str:
        """Write a file in the sandbox workspace (session directory)."""
        return json.dumps(session.sandbox.write_file(scoped(path), content),
                          ensure_ascii=False)

    @tool
    def create_sandbox() -> str:
        """Create the sandbox (shared across conversations, max one)."""
        return json.dumps(session.sandbox.ensure_sandbox(), ensure_ascii=False)

    @tool
    def close_sandbox() -> str:
        """Close the sandbox. Only call when explicitly needed."""
        return json.dumps(session.sandbox.close(), ensure_ascii=False)

    @tool
    def search_log(keyword: str) -> str:
        """Search full tool results and context originals in the log file."""
        return json.dumps(session.search_log(keyword), ensure_ascii=False)

    @tool
    def terminate(summary: str, files_json: str = "[]") -> str:
        """Terminate the task with a summary and produced files list."""
        session.terminated = {"summary": summary,
                              "files": json.loads(files_json)}
        return json.dumps(session.terminated, ensure_ascii=False)

    return [plan_set, plan_get, plan_update_step, exec_command, read_file,
            write_file, create_sandbox, close_sandbox, search_log, terminate]


def run_agent(model, session, user_message, max_cycles=MAX_CYCLES):
    """Explicit Plan + ReAct loop. Returns a result dict for the UI."""
    tools = build_tools(session)
    tools_by_name = {t.name: t for t in tools}
    bound = model.bind_tools(tools)
    messages = [SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_message)]
    session.log("user", user_message)
    progress = []

    for cycle in range(1, max_cycles + 1):
        response = bound.invoke(messages)
        messages.append(response)
        session.log("assistant", {
            "content": response.content,
            "tool_calls": getattr(response, "tool_calls", [])})
        if response.content:
            progress.append(response.content)
        tool_calls = getattr(response, "tool_calls", []) or []
        if not tool_calls:
            # No tool call and no termination: nudge once via observation.
            messages.append(HumanMessage(
                content="Continue with a tool call, or call terminate."))
            continue
        for call in tool_calls:
            name, args = call["name"], call.get("args", {})
            failures = session.tool_attempts.get(name, 0)
            if failures >= MAX_TOOL_ATTEMPTS and name != "terminate":
                full = json.dumps({"error": "tool {} attempted more than "
                                   "{} times; revise plan or terminate".format(
                                       name, MAX_TOOL_ATTEMPTS)})
            else:
                try:
                    full = tools_by_name[name].invoke(args)
                except Exception as exc:  # tool layer must report fully
                    full = json.dumps({"error": type(exc).__name__,
                                       "detail": str(exc)})
            # Retry rule: at most 3 consecutive failures of the same
            # tool; a success resets the count.
            try:
                parsed = json.loads(full)
            except ValueError:
                parsed = {}
            failed = bool(parsed.get("error")) or parsed.get("exit_code") not in (0, None)
            session.tool_attempts[name] = failures + 1 if failed else 0
            session.log("tool_result", {"tool": name, "args": args,
                                        "full_result": full})
            observation = full[:OBSERVATION_LIMIT]
            messages.append(ToolMessage(content=observation,
                                        tool_call_id=call["id"]))
        if session.terminated:
            return {"status": "terminated", "cycles": cycle,
                    "progress": progress, "plan": session.read_plan(),
                    **session.terminated}

    return {"status": "max_cycles", "cycles": max_cycles,
            "progress": progress, "plan": session.read_plan(),
            "summary": "Reached {} cycles. Plan state shows what is done, "
                       "not done, and still to do.".format(max_cycles),
            "files": []}
