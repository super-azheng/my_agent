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
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from langchain_core.messages import (AIMessage, HumanMessage,
                                     SystemMessage, ToolMessage)
from langchain_core.tools import tool

SANDBOX_URL = os.environ.get("SANDBOX_URL", "http://127.0.0.1:8765")
SANDBOX_TOKEN = os.environ.get("SANDBOX_TOKEN", "")
LOG_ROOT = Path(os.environ.get("AGENT_LOG_ROOT", "/var/lib/my-agent/logs"))
MAX_CYCLES = 100
OBSERVATION_LIMIT = 200
MAX_TOOL_ATTEMPTS = 3
# Conversation history sent by the client is capped (not compressed):
# only the most recent messages, each truncated, oldest dropped first.
HISTORY_MAX_MESSAGES = 20
HISTORY_MAX_CHARS = 4000

SYSTEM_PROMPT = """You are a Plan + ReAct agent with a real sandbox: you CAN and MUST execute commands and code with exec_command when the task requires it, never claim you cannot run code.
First judge whether the user's message needs a plan. Simple questions
or chat that need no tools: answer directly and call terminate with
your answer as the summary, without creating a plan. Tasks that need
tools or multiple steps: create a new plan with plan_create (steps
with sequence number, content, status), or if the message continues
or changes the latest existing plan, modify that latest plan instead.
Then loop: think, call a tool, observe. Update plan step statuses as
you go. A tool may fail at most 3 consecutive times; after each
failure, adjust before retrying. If a step fails 3 times, revise the
plan or terminate. When done, call terminate with a summary and the
list of files produced. Tool observations are truncated to 200
characters; full results are in the log files and can be retrieved
with the log search tool. Text you output normally is shown to the
user as progress."""


class TaskEvents:
    """Append-only event log for one async task.

    Every event (intent/plan/progress/token/tool/terminate/error) is
    one JSON line in LOG_ROOT/tasks/<task_id>/events.jsonl with a
    monotonically increasing seq, so clients poll incrementally with
    ?after=N and can resume after disconnect/refresh without loss.
    Token events carry the incremental delta text, never cumulative.
    """

    def __init__(self, task_id=None):
        self.task_id = task_id or uuid.uuid4().hex[:16]
        self.dir = LOG_ROOT / "tasks" / self.task_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "events.jsonl"
        self.path.touch(exist_ok=True)  # pollable before first event
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.seq = 0
        if self.path.exists():
            self.seq = sum(1 for _ in self.path.open(encoding="utf-8"))

    def emit(self, event_type, **fields):
        with self._lock:
            self.seq += 1
            event = {"seq": self.seq, "ts": time.time(),
                     "type": event_type}
            event.update(fields)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
                fh.flush()
            return event


def read_task_events(task_id, after=0):
    """Incremental read: events with seq > after, plus task status."""
    if not task_id or not all(c.isalnum() or c in "-_" for c in task_id):
        return None
    path = LOG_ROOT / "tasks" / task_id / "events.jsonl"
    if not path.exists():
        return None
    events, status, last_seq = [], "running", 0
    started_at = finished_at = duration_ms = usage = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue  # tolerate a partially written last line
        last_seq = max(last_seq, event.get("seq", 0))
        if event.get("type") == "start":
            started_at = event.get("started_at", event.get("ts"))
        if event.get("usage"):
            usage = event["usage"]
        if event.get("type") in ("terminate", "error"):
            status = "done" if event["type"] == "terminate" else "error"
            finished_at = event.get("finished_at", event.get("ts"))
            duration_ms = event.get("duration_ms")
            result = event.get("result") or {}
            started_at = started_at or event.get("started_at") or result.get("started_at")
            usage = usage or result.get("usage")
        if event.get("seq", 0) > after:
            events.append(event)
    return {"task_id": task_id, "status": status,
            "last_seq": last_seq, "events": events,
            "started_at": started_at, "finished_at": finished_at,
            "duration_ms": duration_ms, "usage": usage}


def _chunk_text(chunk):
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
        elif isinstance(part, str):
            parts.append(part)
    return "".join(parts)


class UsageTracker:
    """Cumulative real token usage across a task's model calls.

    Per call, usage_metadata may appear only on the final chunk
    (OpenAI/DeepSeek include_usage) or cumulatively on every chunk;
    taking the max per call handles both without double counting.
    """

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.calls = 0

    def add_call(self, usage):
        if not usage:
            return None
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        total = int(usage.get("total_tokens") or (inp + out))
        if not (inp or out or total):
            return None
        self.input_tokens += inp
        self.output_tokens += out
        self.total_tokens += total
        self.calls += 1
        return self.snapshot()

    def snapshot(self):
        if not self.calls:
            return None
        return {"input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "calls": self.calls}


def stream_model(model, messages, emit=None, stage="react", usage_tracker=None):
    """Stream one model call, emitting a token event per text delta.

    Chunks are aggregated with AIMessageChunk addition, which merges
    tool_call_chunks into complete tool_calls, so the tool loop sees
    exactly what a non-streaming invoke would return.
    """
    aggregated = None
    call_usage = None
    try:
        chunks = model.stream(messages)
    except Exception:
        chunks = [model.invoke(messages)]
    for chunk in chunks:
        delta = _chunk_text(chunk)
        if delta and emit:
            emit("token", stage=stage, delta=delta)
        usage = getattr(chunk, "usage_metadata", None)
        if usage and (call_usage is None or
                      (usage.get("total_tokens") or 0) >=
                      (call_usage.get("total_tokens") or 0)):
            call_usage = usage
        aggregated = chunk if aggregated is None else aggregated + chunk
    if usage_tracker is not None:
        snapshot = usage_tracker.add_call(call_usage)
        if snapshot and emit:
            emit("usage", stage=stage, usage=snapshot)
    return aggregated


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
        self.plan_path = self.dir / "plans.json"
        self.plans_touched = []
        self.terminated = None
        self.tool_attempts = {}
        self.event_sink = None  # callable(type, **fields), set per task

    def emit(self, event_type, **fields):
        if self.event_sink:
            self.event_sink(event_type, **fields)

    def log(self, kind, payload):
        entry = {"ts": time.time(), "kind": kind, "payload": payload}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_plans(self):
        if self.plan_path.exists():
            return json.loads(self.plan_path.read_text(encoding="utf-8"))
        return {"plans": []}

    def write_plans(self, data):
        self.plan_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log("plans", data)
        return data

    def create_plan(self, steps):
        data = self.read_plans()
        plan = {"plan_id": len(data["plans"]) + 1, "steps": steps}
        data["plans"].append(plan)
        self.write_plans(data)
        if plan["plan_id"] not in self.plans_touched:
            self.plans_touched.append(plan["plan_id"])
        self.emit("plan", plan=plan, plans=self.touched_plans())
        return plan

    def latest_plan(self):
        plans = self.read_plans()["plans"]
        return plans[-1] if plans else {"plan_id": None, "steps": []}

    def update_plan_step(self, plan_id, seq, status, content=""):
        data = self.read_plans()
        target = None
        for plan in data["plans"]:
            if plan_id is None or plan["plan_id"] == plan_id:
                target = plan
        if target is None:
            return {"error": "plan not found"}
        for step in target["steps"]:
            if step.get("seq") == seq:
                step["status"] = status
                if content:
                    step["content"] = content
        self.write_plans(data)
        if target["plan_id"] not in self.plans_touched:
            self.plans_touched.append(target["plan_id"])
        self.emit("plan", plan=target, plans=self.touched_plans())
        return target

    def touched_plans(self):
        plans = {p["plan_id"]: p for p in self.read_plans()["plans"]}
        return [plans[i] for i in self.plans_touched if i in plans]

    # Back-compat helpers
    def read_plan(self):
        return self.latest_plan()

    def search_log(self, keyword):
        hits = []
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                if keyword in line:
                    hits.append(line)
        return {"keyword": keyword, "hits": hits[-20:]}


def build_tools(session):
    @tool
    def plan_create(steps_json: str) -> str:
        """Create a new plan for this message. steps_json: JSON list of
        {"seq": int, "content": str, "status": "todo|doing|done|failed"}.
        Returns the plan with its plan_id."""
        return json.dumps(session.create_plan(json.loads(steps_json)),
                          ensure_ascii=False)

    @tool
    def plan_set(steps_json: str) -> str:
        """Alias of plan_create: create a new plan."""
        return json.dumps(session.create_plan(json.loads(steps_json)),
                          ensure_ascii=False)

    @tool
    def plan_get() -> str:
        """Get the latest plan."""
        return json.dumps(session.latest_plan(), ensure_ascii=False)

    @tool
    def plan_update_step(seq: int, status: str, content: str = "",
                         plan_id: int = 0) -> str:
        """Update a step in a plan (plan_id 0 = latest plan)."""
        return json.dumps(session.update_plan_step(
            plan_id or None, seq, status, content), ensure_ascii=False)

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
    def web_search(query: str) -> str:
        """Search the web. Returns titles, URLs and snippets."""
        import re as _re
        import urllib.parse as _up
        url = "https://lite.duckduckgo.com/lite/?q=" + _up.quote(query)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        links = _re.findall(r'<a[^>]+href="([^"]+)"[^>]*class=.result-link.[^>]*>(.*?)</a>', html)
        snippets = _re.findall(r"class=.result-snippet.[^>]*>(.*?)</td>", html, _re.S)
        clean = lambda t: _re.sub(r"<[^>]+>", "", t).strip()
        results = []
        for i, (href, title) in enumerate(links[:8]):
            results.append({"title": clean(title), "url": href,
                            "snippet": clean(snippets[i]) if i < len(snippets) else ""})
        return json.dumps({"query": query, "results": results}, ensure_ascii=False)

    @tool
    def web_fetch(url: str) -> str:
        """Fetch a web page and return its text content (truncated)."""
        import ipaddress as _ip
        import re as _re
        import socket as _sock
        import urllib.parse as _up
        host = _up.urlparse(url).hostname or ""
        if _up.urlparse(url).scheme not in ("http", "https"):
            return json.dumps({"error": "only http/https"}, ensure_ascii=False)
        try:
            for info in _sock.getaddrinfo(host, None):
                addr = _ip.ip_address(info[4][0])
                if addr.is_private or addr.is_loopback or addr.is_link_local:
                    return json.dumps({"error": "blocked private address"}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            raw = urllib.request.urlopen(req, timeout=20).read(500000)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        text = raw.decode("utf-8", "ignore")
        text = _re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
        text = _re.sub(r"<[^>]+>", " ", text)
        text = _re.sub(r"\s+", " ", text).strip()
        return json.dumps({"url": url, "text": text[:8000]}, ensure_ascii=False)

    @tool
    def terminate(summary: str, files_json: str = "[]") -> str:
        """Terminate the task with a summary and produced files list."""
        session.terminated = {"summary": summary,
                              "files": json.loads(files_json)}
        return json.dumps(session.terminated, ensure_ascii=False)

    return [plan_create, plan_set, plan_get, plan_update_step, exec_command, read_file,
            write_file, create_sandbox, close_sandbox, search_log, web_search,
            web_fetch, terminate]


INTENT_PROMPT = """You are the intent judge for a sandboxed agent that CAN
execute code and commands in its sandbox via tools (exec_command,
read_file, write_file, create/close sandbox). Never claim the agent
cannot run code. Judge the user's intent before anything else.
Reply with ONLY a JSON object:
{"needs_plan": true/false, "intent": "one sentence"}
needs_plan is true when the user asks to search the web, fetch a URL, run, execute, create, write,
test, compute with code, or anything requiring tools or multiple steps.
Questions about the agent's own capabilities: needs_plan false.
Simple questions, chat, explanations: needs_plan false.
Prior conversation turns may precede the current message; judge the
current message in that context (follow-ups refer to earlier turns)."""

ANSWER_PROMPT = """You are a sandboxed agent that CAN execute commands
and code in its sandbox, read/write files, search the web, and run
multi-step tasks with a plan; never claim you cannot run code. This
message needs no tools: answer it directly and helpfully, using the
prior conversation turns above as context for follow-up questions."""


def _multimodal(text, images):
    if not images:
        return text
    parts=[{"type":"text","text":text or "请看这张图片"}]
    for img in images:
        parts.append({"type":"image_url","image_url":{"url":img}})
    return parts


def history_messages(history):
    """Client-sent prior turns -> LangChain messages, capped.

    history: [{role: "user"|"assistant", content: str}] for completed
    messages before the current one. Invalid entries are skipped; only
    the last HISTORY_MAX_MESSAGES survive, each truncated to
    HISTORY_MAX_CHARS. This is a safety cap, not context compression.
    """
    if not isinstance(history, list):
        return []
    messages = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        role, content = entry.get("role"), entry.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = content[:HISTORY_MAX_CHARS]
        if not content.strip():
            continue
        cls = HumanMessage if role == "user" else AIMessage
        messages.append(cls(content=content))
    return messages[-HISTORY_MAX_MESSAGES:]


def judge_intent(model, session, user_message, images=None, emit=None,
                 usage_tracker=None, history=None):
    """First step for every message: intent + whether a plan is needed.

    Streamed like every model call; its JSON deltas are token events
    with stage="intent" (clients do not render them as the reply).
    """
    try:
        reply = stream_model(
            model,
            [SystemMessage(content=INTENT_PROMPT)]
            + history_messages(history)
            + [HumanMessage(content=_multimodal(user_message, images))],
            emit=emit, stage="intent", usage_tracker=usage_tracker)
        text = _chunk_text(reply)
        start, end = text.find("{"), text.rfind("}")
        verdict = json.loads(text[start:end + 1])
        verdict = {"needs_plan": bool(verdict.get("needs_plan")),
                   "intent": str(verdict.get("intent", "")),
                   "direct_answer": str(verdict.get("direct_answer", ""))}
    except Exception as exc:
        verdict = {"needs_plan": True, "intent": "",
                   "direct_answer": "", "judge_error": str(exc)}
    session.log("intent", verdict)
    return verdict


def direct_answer(model, session, user_message, images=None, emit=None,
                  usage_tracker=None, history=None):
    """No-plan reply, streamed token by token (stage="answer")."""
    reply = stream_model(
        model,
        [SystemMessage(content=ANSWER_PROMPT)]
        + history_messages(history)
        + [HumanMessage(content=_multimodal(user_message, images))],
        emit=emit, stage="answer", usage_tracker=usage_tracker)
    return _chunk_text(reply)


def run_agent(model, session, user_message, max_cycles=MAX_CYCLES,
              images=None, emit=None, usage_tracker=None, started_at=None,
              history=None):
    """Explicit Plan + ReAct loop. Returns a result dict for the UI.

    When emit is given (async task), every step also emits events:
    intent, token (per model delta), plan, progress, tool, terminate.
    """
    if emit:
        session.event_sink = emit
    usage_tracker = usage_tracker if usage_tracker is not None else UsageTracker()
    started_at = started_at if started_at is not None else time.time()

    def finish(result):
        finished_at = time.time()
        result.update({
            "started_at": started_at, "finished_at": finished_at,
            "duration_ms": int(round((finished_at - started_at) * 1000)),
            "usage": usage_tracker.snapshot()})
        if emit:
            emit("terminate", result=result, usage=result["usage"],
                 started_at=started_at, finished_at=finished_at,
                 duration_ms=result["duration_ms"])
        return result

    verdict = judge_intent(model, session, user_message, images, emit=emit,
                           usage_tracker=usage_tracker, history=history)
    if emit:
        emit("intent", intent=verdict["intent"],
             needs_plan=verdict["needs_plan"])
    if not verdict["needs_plan"]:
        session.log("user", user_message)
        answer = verdict["direct_answer"]
        if answer:
            if emit:
                emit("token", stage="answer", delta=answer)
        else:
            answer = direct_answer(model, session, user_message,
                                   images, emit=emit,
                                   usage_tracker=usage_tracker,
                                   history=history)
        # No plan was made for this message: never attach the
        # conversation's latest (old) plan to a direct answer.
        result = {"status": "terminated", "cycles": 0, "progress": [],
                  "plan": None, "plans": [],
                  "intent": verdict["intent"], "needs_plan": False,
                  "summary": answer, "files": []}
        return finish(result)
    tools = build_tools(session)
    tools_by_name = {t.name: t for t in tools}
    bound = model.bind_tools(tools)
    messages = ([SystemMessage(content=SYSTEM_PROMPT)]
                + history_messages(history)
                + [HumanMessage(content=_multimodal(
                    "Intent: {}\n\n{}".format(verdict["intent"], user_message),
                    images))])
    session.log("user", user_message)
    progress = []

    for cycle in range(1, max_cycles + 1):
        response = stream_model(bound, messages, emit=emit, stage="react",
                                usage_tracker=usage_tracker)
        messages.append(response)
        session.log("assistant", {
            "content": response.content,
            "tool_calls": getattr(response, "tool_calls", [])})
        if response.content:
            progress.append(response.content)
            if emit:
                emit("progress", cycle=cycle, text=response.content)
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
            if emit:
                emit("tool", tool=name, args=args, ok=not failed,
                     observation=full[:OBSERVATION_LIMIT])
            observation = full[:OBSERVATION_LIMIT]
            messages.append(ToolMessage(content=observation,
                                        tool_call_id=call["id"]))
        if session.terminated:
            touched = session.touched_plans()
            result = {"status": "terminated", "cycles": cycle,
                      "progress": progress,
                      "plan": touched[-1] if touched else None,
                      "plans": touched,
                      "intent": verdict["intent"], "needs_plan": True,
                      **session.terminated}
            return finish(result)

    touched = session.touched_plans()
    result = {"status": "max_cycles", "cycles": max_cycles,
              "progress": progress,
              "plan": touched[-1] if touched else None,
              "plans": touched,
              "intent": verdict["intent"], "needs_plan": True,
              "summary": "Reached {} cycles. Plan state shows what is done, "
                         "not done, and still to do.".format(max_cycles),
              "files": []}
    return finish(result)
