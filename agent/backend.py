#!/usr/bin/env python3
"""Plan + ReAct agent backend (LangChain), minimal controllable chunk.

Intent (user-confirmed, see agent/README.md):
- First produce an overall Plan, then loop plan/execute/observe.
- Max 100 ReAct cycles; at the limit, summarize done/not-done/next.
- Tools: sandbox tools, Plan CRUD, termination tool.
- Tool results return to the agent in full in the current round
  (safety cap OBSERVATION_FULL_LIMIT); in later rounds they are
  compressed to a 200-char digest tagged with a stable per-
  conversation tool_call_index, and the full text can be retrieved
  any time via search_log(index=N). Full results also go to the
  searchable log file.
- Plan is a JSON file, at most one per conversation, shown live in UI.
- Model text for humans uses the normal text channel, not a tool.

The loop is written out explicitly (not a black-box executor) so every
step can be predicted, explained, and modified.
"""
import base64
import html as _html
import json
import os
import re
import shlex
import threading
import time
import urllib.parse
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
OBSERVATION_LIMIT = 200  # digest length for historical tool results
# Safety cap for a full tool result in the current round, so one huge
# output cannot blow the context window; beyond it the observation is
# truncated with a note and the full text stays retrievable by index.
OBSERVATION_FULL_LIMIT = 20000
# Large tool-call arguments (script/content bodies) in history are
# replaced by an index reference in later rounds, like tool results:
# the canonical messages keep the full text, only the copy sent to
# the model is digested. Full text: search_log index=N.
LARGE_ARG_LIMIT = 2000
LARGE_ARG_KEYS = ("content", "code", "command")
MAX_TOOL_ATTEMPTS = 3
# Conversation history sent by the client is capped (not compressed):
# only the most recent messages, each truncated, oldest dropped first.
HISTORY_MAX_MESSAGES = 20
HISTORY_MAX_CHARS = 4000

SYSTEM_PROMPT = """You are a Plan + ReAct agent with a real sandbox: you CAN and MUST execute code with run_python (and commands with exec_command) when the task requires it, never claim you cannot run code.
First judge whether the user's message needs a plan. Simple questions
or chat that need no tools: answer directly and call terminate with
your answer as the summary, without creating a plan. Tasks that need
tools or multiple steps: a plan is normally already created together
with the intent judgment and given to you below; do not recreate it.
Only if no plan was given, create one with plan_create (steps with
sequence number, content, status, artifacts, checks), or if the
message continues or changes the latest existing plan, modify that
latest plan instead. Then loop: think, call a tool, observe. Plan
step statuses advance automatically from declared artifacts/checks;
update them manually only to correct a wrong automatic status. A tool may fail at most 3 consecutive times; after each
failure, adjust before retrying. Every tool observation reports
consecutive_failures, failure_limit (3) and failures_remaining for
that tool, so you always know how many attempts are left; a success
resets the count to 0. Once failures_remaining reaches 0 the tool is
LOCKED for the rest of this task: do NOT call it again in this task
(retrying only wastes tokens), use other tools instead, or terminate
explaining the blockage. When done, call terminate with a summary and the
list of files produced. Tool results are returned to you IN FULL in
the current round, so read them completely instead of re-probing.
In later rounds each historical tool result is compressed to a
200-character digest tagged [tool call #N name]; if you need the
full text again, call search_log with index=N to retrieve it exactly
(keyword search also remains available). Likewise, a large
content/code argument you sent in an earlier round (over 2000 chars)
appears in later rounds only as an index reference with size, line
count and head/tail; retrieve the full text or a line range with
search_log index=N (optionally start_line/end_line) instead of
rewriting it from memory. Text you output normally is
shown to the user as progress.
Sandbox environment (already set up, do not waste calls probing it):
Python 3.12 with pandas, numpy, matplotlib, openpyxl, requests,
httpx, beautifulsoup4, pytest preinstalled; Node.js/npm and git
available. Path rules (file tools and exec_command see the SAME
filesystem; follow these exactly):
- exec_command starts in /workspace/sessions/<conversation_id> (your
  session directory). A relative path in a command resolves there.
- write_file/read_file with a bare relative path like "script.py"
  also resolves in the session directory, i.e. the same file exec
  sees as ./script.py or /workspace/sessions/<conversation_id>/script.py.
- Shared files (across conversations): write_file/read_file path
  "shared/<name>" is the canonical form; "/workspace/shared/<name>"
  is accepted and means exactly the same file. In exec_command that
  file is /workspace/shared/<name> (create the directory first with
  mkdir -p /workspace/shared if missing).
- "/workspace/sessions/<conversation_id>/<name>" in file tools also
  resolves to that real location. Never invent other absolute paths
  (e.g. /tmp/... or /home/...) for file tools; they are not the
  session/shared directories exec sees.
Web services you build can be exposed to the user: container ports
8080-8099 are pre-mapped to host ports 18080-18099 (env EXPOSED_PORTS
lists container:host pairs, PUBLIC_HOST is the public IP). To serve:
pick a free container port from 8080 up (check with ss -tln or try
binding), start the service detached so it survives the exec session:
setsid nohup <cmd> > /workspace/service-<port>.log 2>&1 < /dev/null &
then self-test with curl -s http://127.0.0.1:<container_port>/ and
report the public URL http://<PUBLIC_HOST>:<host_port> to the user.
Never bind other ports expecting public access; only 8080-8099 map out.
For pip installs use the Tsinghua mirror:
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple <pkg>
(it is also the configured default index). No CJK font is installed
in the sandbox, so matplotlib charts must use English labels/titles
(Chinese text in Markdown reports is fine); do not spend calls
downloading fonts. Prefer writing one complete script and running it
over exploratory ls/cat rounds.
Code-as-Action (primary way to do multi-step work): use run_python,
a PERSISTENT Python kernel. Variables survive across calls (df from
an earlier round is directly usable; cwd is your session directory),
so write SHORT snippets, not a whole script every round: one snippet
can compose many steps with loops/conditions/data flow. Tool
functions injected into the kernel, callable directly from your
code, each returning the same dict as the tool observation:
  web_search(query), web_fetch(url), read_file(path),
  write_file(path, content), exec_command(command, timeout=60),
  search_log(keyword="", index=0, start_line=0, end_line=0)
Example: results = [web_search(q) for q in queries]; then process
and write_file("shared/report.md", text) in the same snippet.
Kernel path rules: the kernel cwd is your SESSION directory, so in
plain Python code (open(), pd.read_csv(), plt.savefig()) a relative
path like "shared/x.csv" does NOT reach the shared directory and
will fail. The kernel predefines SHARED="/workspace/shared" and
SESSION_DIR="/workspace/sessions/<conversation_id>": read/write
shared files in code as f"{SHARED}/x.csv" (or the literal
/workspace/shared/x.csv); relative paths are only for session-dir
files. The injected read_file/write_file FUNCTIONS instead follow
the file-tool rules above ("shared/<name>" canonical, bare name =
session dir) -- do not confuse the two: open("shared/x") fails,
read_file("shared/x") works, open(f"{SHARED}/x") works.
WRITTEN FILE IS CORRECT BY DEFAULT (strict): a file you just wrote
contains exactly what you wrote and is assumed correct. NEVER
re-read, re-check or re-print it by ANY means -- read_file,
open()/Path.read_text() in run_python, exec_command cat/sed/head/
tail/grep, printing line ranges, cat-ing a report you just
generated: all forbidden, no exceptions for "just confirming".
Do not rewrite/re-save it either. The ONLY trigger to look back
at a written file is a concrete failure signal afterwards: an
execution error/traceback, a non-zero exit_code, or a declared
artifact/check failing. Only then inspect just the part the
error points to (search_log index=N line range for indexed large
content) and fix that part. If it ran successfully and checks
pass, the file is done: move on or terminate, never loop back.
The last expression's value comes back as result (REPL-style);
print() output comes back as stdout. On error you get the traceback
and the kernel plus its variables survive: fix ONLY the failing
part in the next snippet, never rewrite everything or re-run data
generation that already succeeded. run_python(reset=true) clears
all variables when you truly want a clean state. Independent
top-level operations in one round should be parallel tool_calls.
Even when the task asks for a script file, prefer ONE program that
produces ALL artifacts in a single run for deliverable-style tasks
(data + charts + report etc.): write the complete script once
(run_code, or write_file + one run), run it, and deliver when it
succeeds -- do NOT split generation across multiple programs or
rounds and then shuttle data back and forth between them to align
outputs (that re-reading/reconciling is where rounds explode).
Only for exploratory/uncertain tasks (unknown data shape, debugging,
iterative analysis) build incrementally in the run_python kernel
first, then write the final script file at the end. If the single
script errors, fix only the failing part and re-run the same
script; do not fall back to generating artifacts piecemeal. plan_create/plan_update_step/terminate are
NOT kernel functions; call them as top-level tool_calls only.
Termination criteria (mandatory): when you call plan_create, also
pass termination_criteria stating the delivery standard up front:
the exact artifact list plus how each is verified (e.g. script runs
with exit_code 0, both PNGs exist in shared, report covers trend and
anomaly months). The moment every criterion is met, call terminate
and deliver immediately -- you judge when to stop, and meeting the
criteria IS that moment. Once criteria are met, do NOT keep
polishing, strictly: no rewording the report (not even one word
or one character), no fixing phrasing/wording you merely dislike,
no retuning parameters or anomaly thresholds, no chart-aesthetic
tweaks, no extra analysis beyond what the user asked for, and
never re-run a succeeded script just to apply such a tweak.
Wording that is merely imperfect is acceptable and final. Continue
working only while a criterion is unmet, a step actually failed,
or execution produced a concrete error.
Plan step acceptance (mandatory for steps producing files): each
step in steps_json may declare "artifacts": [paths] (outputs that
step must produce, same path rules as file tools, e.g.
"shared/report.md") and "checks": [programmatic acceptance checks].
Supported checks: {"type":"file_exists","path":P},
{"type":"min_size","path":P,"bytes":N},
{"type":"csv_rows","path":P,"min_rows":N} (data rows, header
excluded), {"type":"contains","path":P,"text":S},
{"type":"image_openable","path":P}, {"type":"exit_code_zero"}
(a tool in this task ran with exit_code 0). After EVERY tool call
the backend verifies declared artifacts/checks itself: a step whose
artifacts exist non-empty and whose checks all pass is marked done
automatically and the next step becomes doing (several steps may
complete at once); a tool locking after 3 consecutive failures
marks the current doing step failed. The observation reports these
as plan_auto_updates with evidence. So once you declare
artifacts/checks, do NOT call plan_update_step for bookkeeping;
use it only to correct a wrong automatic status. Artifacts must be
outputs produced during this task: a stale file from an earlier
task does not count until rewritten. Steps without declarations
behave as before (manual plan_update_step).
Cost guardrail for web access: if web_search or web_fetch fails, do
NOT detour into the sandbox with exec_command curling various APIs to
verify the same thing more than twice. If search is unavailable,
terminate soon and state in the summary that web verification was not
possible, answering from training knowledge with its time point noted.
For "is that the latest / up to date" follow-ups, try web_search
once; on failure answer from training knowledge and declare the time
point instead of building a heavy verification plan."""


# --- Web search: pluggable provider chain ---------------------------
# SEARCH_PROVIDERS env sets the order, e.g. "bocha,tavily,bing,baidu,
# duckduckgo" (the default). API providers (bocha/tavily) are skipped
# automatically when their key env var is absent. Each provider gets
# at most SEARCH_PROVIDER_TIMEOUT seconds; the whole chain gives up
# after SEARCH_TOTAL_TIMEOUT so a dead network fails fast instead of
# burning minutes and tokens. Measured from the cloud host
# (2026-12-09): cn.bing.com and so.com reachable, baidu returns a
# captcha page, duckduckgo times out.
SEARCH_PROVIDERS_DEFAULT = "bocha,tavily,bing,so"
SEARCH_PROVIDER_TIMEOUT = 8
SEARCH_TOTAL_TIMEOUT = 25
SEARCH_MAX_RESULTS = 8
_SEARCH_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/126.0 Safari/537.36")


def _clean_text(fragment):
    text = re.sub(r"<[^>]+>", " ", fragment or "")
    return re.sub(r"\s+", " ", _html.unescape(text)).strip()


def _http_get_text(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": _SEARCH_UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(800000)
        charset = resp.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, "ignore")


def _http_post_json(url, payload, api_key, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"User-Agent": _SEARCH_UA,
                 "Content-Type": "application/json",
                 "Authorization": "Bearer " + api_key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read(800000).decode("utf-8", "ignore"))


def parse_bing_html(page):
    """cn.bing.com result blocks: <li class="b_algo"><h2><a>..</a></h2><p>.."""
    results = []
    for block in re.split(r'<li class="b_algo"', page)[1:]:
        m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                      block, re.S)
        if not m:
            continue
        p = (re.search(r'class="b_caption"[^>]*>\s*<p[^>]*>(.*?)</p>',
                       block, re.S)
             or re.search(r'<p[^>]*>(.*?)</p>', block, re.S))
        results.append({"title": _clean_text(m.group(2)),
                        "url": _html.unescape(m.group(1)),
                        "snippet": _clean_text(p.group(1)) if p else ""})
    return results


def parse_baidu_html(page):
    """Baidu blocks: <div class="result c-container"><h3><a>..</a></h3>..
    Note: from the cloud host Baidu currently serves a captcha page,
    which yields no results and the chain moves on."""
    results = []
    for block in re.split(r'class="result[^"]*c-container', page)[1:]:
        m = re.search(r'<h3[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                      block, re.S)
        if not m:
            continue
        p = re.search(r'class="[^"]*(?:c-abstract|content-right)[^"]*"[^>]*>(.*?)</(?:div|span)>',
                      block, re.S)
        results.append({"title": _clean_text(m.group(2)),
                        "url": _html.unescape(m.group(1)),
                        "snippet": _clean_text(p.group(1)) if p else ""})
    return results


def parse_so_html(page):
    """so.com (360) blocks: <li class="res-list"><h3 class="res-title">
    <a data-mdurl="real-url">..</a></h3><p class="res-desc">.."""
    results = []
    for block in re.split(r'<li class="res-list"', page)[1:]:
        m = re.search(r'<h3[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                      block, re.S)
        if not m:
            continue
        md = re.search(r'data-mdurl="([^"]+)"', block)
        p = re.search(r'class="res-desc"[^>]*>(.*?)</p>', block, re.S)
        results.append({"title": _clean_text(m.group(2)),
                        "url": _html.unescape(md.group(1) if md else m.group(1)),
                        "snippet": _clean_text(p.group(1)) if p else ""})
    return results


def parse_duckduckgo_html(page):
    links = re.findall(
        r'<a[^>]+href="([^"]+)"[^>]*class=.result-link.[^>]*>(.*?)</a>', page)
    snippets = re.findall(r"class=.result-snippet.[^>]*>(.*?)</td>", page, re.S)
    return [{"title": _clean_text(title), "url": _html.unescape(href),
             "snippet": _clean_text(snippets[i]) if i < len(snippets) else ""}
            for i, (href, title) in enumerate(links)]


def parse_bocha_json(data):
    """Bocha web-search: data.webPages.value[] with name/url/snippet.
    Per public API docs; pending verification with a real key."""
    pages = ((data or {}).get("data") or {}).get("webPages") or {}
    return [{"title": p.get("name", ""), "url": p.get("url", ""),
             "snippet": p.get("snippet") or p.get("summary") or ""}
            for p in pages.get("value") or []]


def parse_tavily_json(data):
    """Tavily search: results[] with title/url/content.
    Per public API docs; pending verification with a real key."""
    return [{"title": r.get("title", ""), "url": r.get("url", ""),
             "snippet": r.get("content", "")}
            for r in (data or {}).get("results") or []]


def _search_bocha(query, timeout):
    key = os.environ.get("BOCHA_API_KEY", "")
    if not key:
        return None  # no key: provider skipped, not a failure
    data = _http_post_json(
        "https://api.bochaai.com/v1/web-search",
        {"query": query, "freshness": "noLimit", "summary": True,
         "count": SEARCH_MAX_RESULTS}, key, timeout)
    return parse_bocha_json(data)


def _search_tavily(query, timeout):
    key = os.environ.get("TAVILY_API_KEY", "")
    if not key:
        return None
    data = _http_post_json(
        "https://api.tavily.com/search",
        {"query": query, "max_results": SEARCH_MAX_RESULTS,
         "search_depth": "basic"}, key, timeout)
    return parse_tavily_json(data)


def _search_bing(query, timeout):
    url = "https://cn.bing.com/search?q=" + urllib.parse.quote(query)
    return parse_bing_html(_http_get_text(url, timeout))


def _search_baidu(query, timeout):
    url = "https://www.baidu.com/s?wd=" + urllib.parse.quote(query)
    return parse_baidu_html(_http_get_text(url, timeout))


def _search_so(query, timeout):
    url = "https://www.so.com/s?q=" + urllib.parse.quote(query)
    return parse_so_html(_http_get_text(url, timeout))


def _search_duckduckgo(query, timeout):
    url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query)
    return parse_duckduckgo_html(_http_get_text(url, timeout))


SEARCH_PROVIDER_FUNCS = {
    "bocha": _search_bocha,
    "tavily": _search_tavily,
    "bing": _search_bing,
    "baidu": _search_baidu,
    "so": _search_so,
    "duckduckgo": _search_duckduckgo,
}


def run_web_search(query, providers=None, provider_funcs=None):
    """Try providers in order; first non-empty result wins.

    Returns the historical shape {"query", "results": [{title, url,
    snippet}]} plus "provider". All providers failing/empty returns
    {"query", "results": [], "error": ...} quickly (bounded by
    SEARCH_TOTAL_TIMEOUT) so the agent can terminate instead of
    detouring. Providers returning None are skipped (missing API key).
    """
    if providers is None:
        providers = [p.strip() for p in os.environ.get(
            "SEARCH_PROVIDERS", SEARCH_PROVIDERS_DEFAULT).split(",")
            if p.strip()]
    funcs = provider_funcs or SEARCH_PROVIDER_FUNCS
    deadline = time.time() + SEARCH_TOTAL_TIMEOUT
    failures = []
    for name in providers:
        func = funcs.get(name)
        if func is None:
            failures.append("{}: unknown provider".format(name))
            continue
        remaining = deadline - time.time()
        if remaining <= 0:
            failures.append("{}: skipped, total timeout".format(name))
            break
        try:
            results = func(query, min(SEARCH_PROVIDER_TIMEOUT, remaining))
        except Exception as exc:
            failures.append("{}: {}".format(name, exc))
            continue
        if results is None:
            continue  # skipped (no API key configured)
        results = [r for r in results if r.get("url")][:SEARCH_MAX_RESULTS]
        if results:
            return {"query": query, "provider": name, "results": results}
        failures.append("{}: no results".format(name))
    return {"query": query, "results": [],
            "error": "all search providers failed: " + "; ".join(failures)}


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
        # Stop semantics (user-confirmed): the flag is only checked at
        # generation boundaries, so the in-flight model generation
        # always finishes whole; no partial text/tool_calls exist.
        self._stop = threading.Event()
        self.finished = False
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

    def request_stop(self):
        self._stop.set()

    def stop_requested(self):
        return self._stop.is_set()

    def write_state(self, state):
        """Persist the resume snapshot next to the event log."""
        state = dict(state, task_id=self.task_id, saved_at=time.time())
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(self.dir / "state.json")
        return state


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
        if event.get("type") in ("terminate", "error", "stopped"):
            status = {"terminate": "done", "error": "error",
                      "stopped": "stopped"}[event["type"]]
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

    def _call(self, method, path, body=None, timeout=180):
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={"Authorization": "Bearer " + self.token,
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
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

    # Persistent kernel (one per conversation, inside the container).
    # kernel_exec may return status="tool_request": model code called
    # an injected tool function and is blocked waiting; the backend
    # executes that tool through its guarded layer and resumes the
    # same exec with kernel_tool_result. Repeat until status="done".
    def kernel_exec(self, session_id, code, timeout=180):
        ready = self.ensure_sandbox()
        if "error" in ready:
            return ready
        return self._call(
            "POST",
            "/sandboxes/{}/kernel/{}/exec".format(
                self.sandbox_id, session_id),
            {"code": code, "timeout": timeout}, timeout=timeout + 120)

    def kernel_tool_result(self, session_id, request_id, result,
                           timeout=180):
        return self._call(
            "POST",
            "/sandboxes/{}/kernel/{}/tool_result".format(
                self.sandbox_id, session_id),
            {"id": request_id, "result": result, "timeout": timeout},
            timeout=timeout + 120)

    def kernel_reset(self, session_id):
        ready = self.ensure_sandbox()
        if "error" in ready:
            return ready
        return self._call(
            "POST",
            "/sandboxes/{}/kernel/{}/reset".format(
                self.sandbox_id, session_id), {})

    def close(self):
        if self.sandbox_id:
            result = self._call("DELETE", "/sandboxes/{}".format(self.sandbox_id))
            self.sandbox_id = None
            return result
        return {"ok": True, "note": "no sandbox open"}


# --- Plan step acceptance checks ------------------------------------
# A step may declare artifacts (output paths) and checks (programmatic
# acceptance). The executor verifies them inside the sandbox after
# every tool call and advances the plan itself, so the model does not
# spend rounds on plan_update_step bookkeeping. Existence/quality
# that can be formalized is checked here; subjective quality stays
# with the model. Supported check types are listed in SYSTEM_PROMPT.
PLAN_CHECK_TYPES = ("file_exists", "min_size", "csv_rows", "contains",
                    "image_openable", "exit_code_zero")

_PLAN_CHECK_SCRIPT = r'''
import json, os, sys
spec = json.loads(sys.argv[1])
root = sys.argv[2]
out = {}
for item in spec:
    evidence, signatures, passed = [], {}, True
    for path in item.get("artifacts") or []:
        full = os.path.join(root, path)
        if os.path.isfile(full) and os.path.getsize(full) > 0:
            st = os.stat(full)
            signatures[path] = [st.st_size, st.st_mtime]
            evidence.append("%s exists (%d bytes)" % (path, st.st_size))
        else:
            passed = False
            evidence.append("%s missing or empty" % path)
    for check in item.get("checks") or []:
        ctype, path = check.get("type"), check.get("path") or ""
        full = os.path.join(root, path) if path else ""
        if path and os.path.isfile(full):
            st = os.stat(full)
            signatures[path] = [st.st_size, st.st_mtime]
        try:
            if ctype == "file_exists":
                ok = os.path.isfile(full)
                evidence.append("%s %s" % (path, "exists" if ok else "missing"))
            elif ctype == "min_size":
                size = os.path.getsize(full) if os.path.isfile(full) else 0
                ok = size >= int(check.get("bytes") or 0)
                evidence.append("%s size %d >= %s: %s" % (
                    path, size, check.get("bytes"), ok))
            elif ctype == "csv_rows":
                with open(full, encoding="utf-8", errors="replace") as fh:
                    rows = sum(1 for line in fh if line.strip()) - 1
                rows = max(rows, 0)
                if check.get("rows") is not None:
                    ok = rows == int(check["rows"])
                    evidence.append("%s csv data rows %d == %s: %s" % (
                        path, rows, check["rows"], ok))
                else:
                    ok = rows >= int(check.get("min_rows") or 0)
                    evidence.append("%s csv data rows %d >= %s: %s" % (
                        path, rows, check.get("min_rows"), ok))
            elif ctype == "contains":
                with open(full, encoding="utf-8", errors="replace") as fh:
                    ok = str(check.get("text") or "") in fh.read()
                evidence.append("%s contains %r: %s" % (
                    path, check.get("text"), ok))
            elif ctype == "image_openable":
                try:
                    from PIL import Image
                    with Image.open(full) as img:
                        img.verify()
                    ok = True
                except ImportError:
                    with open(full, "rb") as fh:
                        magic = fh.read(12)
                    ok = magic.startswith((b"\x89PNG", b"\xff\xd8",
                                           b"GIF8", b"RIFF"))
                evidence.append("%s image openable: %s" % (path, ok))
            elif ctype == "exit_code_zero":
                ok = True  # judged backend-side from tool results
                evidence.append("exit_code_zero judged by backend")
            else:
                ok = False
                evidence.append("unknown check type %r" % (ctype,))
        except Exception as exc:
            ok = False
            evidence.append("%s check %s failed: %s" % (path, ctype, exc))
        passed = passed and ok
    out[str(item["seq"])] = {"passed": passed, "evidence": evidence,
                             "signatures": signatures}
print(json.dumps(out))
'''


def plan_check_command(spec, root="/workspace"):
    """Shell command running the acceptance checker in the sandbox.

    spec: [{seq, artifacts: [scoped paths], checks: [{type, path
    (scoped), ...}]}]. Prints one JSON line keyed by seq.
    """
    return ("python3 -c \"import base64,sys;exec(base64.b64decode("
            "sys.argv[3]).decode())\" {} {} {}".format(
                shlex.quote(json.dumps(spec)), shlex.quote(root),
                shlex.quote(base64.b64encode(
                    _PLAN_CHECK_SCRIPT.encode("utf-8")).decode("ascii"))))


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
        # Stable per-conversation tool-call index: starts at 1 and
        # keeps increasing across tasks of the same conversation,
        # derived from the persisted log so restarts continue it.
        self._tool_index = self._last_tool_index()
        self.tool_index_by_call_id = {}
        # Plan acceptance: artifact signatures captured when a plan is
        # created, so stale files from earlier tasks do not count as
        # this task's output until rewritten. exit_code_zero checks
        # pass once any tool in this task ran with exit_code 0.
        self._plan_baseline = {}
        self._saw_exit_code_zero = False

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

    def scoped_path(self, path):
        """File-tool path -> path relative to the sandbox /workspace.

        Canonical forms: "name.py" -> sessions/<id>/name.py (exec cwd),
        "shared/name.py" -> shared/name.py, "/workspace/..." absolute
        forms resolve to the same real locations exec sees. Other
        absolute paths are rejected instead of silently rewritten.
        """
        p = (path or "").strip()
        if p.startswith("/workspace/"):
            p = p[len("/workspace/"):]
        elif p.startswith("workspace/"):
            p = p[len("workspace/"):]
        elif p.startswith("/"):
            raise ValueError(
                "absolute path {!r} is outside /workspace; use a bare "
                "relative path (session directory) or shared/<name> "
                "for shared files".format(path))
        if p.startswith("./"):
            p = p[2:]
        if p.startswith(("sessions/", "shared/")):
            return p
        return "sessions/{}/{}".format(self.conversation_id, p)

    @staticmethod
    def _normalize_steps(steps):
        """Keep artifacts/checks declarations additive and well-typed."""
        out = []
        for step in steps or []:
            if not isinstance(step, dict):
                continue
            step = dict(step)
            artifacts = step.get("artifacts") or []
            if isinstance(artifacts, str):
                artifacts = [artifacts]
            step["artifacts"] = [str(a) for a in artifacts if a]
            checks = step.get("checks") or []
            if isinstance(checks, dict):
                checks = [checks]
            step["checks"] = [dict(c) for c in checks
                              if isinstance(c, dict) and c.get("type")]
            out.append(step)
        return out

    def _plan_check_spec(self, plan, statuses=("todo", "doing")):
        """Checker spec for declared steps in the given statuses."""
        spec = []
        for step in plan.get("steps", []):
            if step.get("status") not in statuses:
                continue
            if not step.get("artifacts") and not step.get("checks"):
                continue
            checks = []
            for check in step.get("checks") or []:
                check = dict(check)
                if check.get("path"):
                    try:
                        check["path"] = self.scoped_path(check["path"])
                    except ValueError:
                        check["path"] = check["path"].lstrip("/")
                checks.append(check)
            artifacts = []
            for path in step.get("artifacts") or []:
                try:
                    artifacts.append(self.scoped_path(path))
                except ValueError:
                    artifacts.append(path.lstrip("/"))
            spec.append({"seq": step.get("seq"), "artifacts": artifacts,
                         "checks": checks})
        return spec

    def _run_plan_checks(self, spec):
        """Run the acceptance checker in the sandbox; {} on failure."""
        if not spec:
            return {}
        try:
            result = self.sandbox.exec(plan_check_command(spec), 60)
        except Exception:
            return {}
        if not isinstance(result, dict) or result.get("error"):
            return {}
        stdout = (result.get("stdout") or "").strip().splitlines()
        if not stdout:
            return {}
        try:
            return json.loads(stdout[-1])
        except ValueError:
            return {}

    def create_plan(self, steps, termination_criteria=""):
        steps = self._normalize_steps(steps)
        data = self.read_plans()
        plan = {"plan_id": len(data["plans"]) + 1, "steps": steps,
                "termination_criteria": termination_criteria or ""}
        # Baseline: signatures of declared files as they are NOW, so
        # pre-existing stale outputs do not auto-complete steps.
        spec = self._plan_check_spec(
            plan, statuses=("todo", "doing", "done", "failed"))
        baseline = {}
        for seq, res in self._run_plan_checks(spec).items():
            for path, sig in (res.get("signatures") or {}).items():
                baseline[path] = sig
        self._plan_baseline = baseline
        self._saw_exit_code_zero = False
        data["plans"].append(plan)
        self.write_plans(data)
        if plan["plan_id"] not in self.plans_touched:
            self.plans_touched.append(plan["plan_id"])
        self.emit("plan", plan=plan, plans=self.touched_plans())
        return plan

    def auto_advance_plan(self, tool_name="", failed=False,
                          locked=False, exit_code=None):
        """Verify declared artifacts/checks; advance plan statuses.

        Called by the executor after every tool call. Steps (todo or
        doing) whose artifacts exist non-empty, were produced during
        this task (signature differs from the plan-creation baseline)
        and whose checks all pass become done; several may complete
        at once. A tool locking marks the current doing step failed.
        Manual statuses (done/failed set by the model) are never
        overridden. Returns [{seq, status, evidence}] for the
        observation so the model sees what changed and why.
        """
        if exit_code == 0:
            self._saw_exit_code_zero = True
        if not self.plans_touched:
            return []
        data = self.read_plans()
        plan = None
        for candidate in data["plans"]:
            if candidate["plan_id"] in self.plans_touched:
                plan = candidate
        if plan is None:
            return []
        steps = sorted(plan.get("steps", []),
                       key=lambda s: s.get("seq") or 0)
        updates = []
        if locked:
            for step in steps:
                if step.get("status") == "doing":
                    step["status"] = "failed"
                    updates.append({
                        "seq": step.get("seq"), "status": "failed",
                        "evidence": "tool {} locked after {} "
                                    "consecutive failures".format(
                                        tool_name, MAX_TOOL_ATTEMPTS)})
                    break
        else:
            spec = self._plan_check_spec(plan)
            results = self._run_plan_checks(spec)
            by_seq = {s.get("seq"): s for s in steps}
            for item in spec:
                res = results.get(str(item["seq"])) or {}
                if not res.get("passed"):
                    continue
                # Freshness: every declared file must differ from
                # its plan-creation baseline (rewritten this task).
                stale = [p for p, sig in
                         (res.get("signatures") or {}).items()
                         if self._plan_baseline.get(p) == sig]
                if stale:
                    continue
                step = by_seq.get(item["seq"])
                if step is None or step.get("status") not in (
                        "todo", "doing"):
                    continue
                checks = step.get("checks") or []
                if any(c.get("type") == "exit_code_zero"
                       for c in checks) and not self._saw_exit_code_zero:
                    continue
                step["status"] = "done"
                updates.append({"seq": item["seq"], "status": "done",
                                "evidence": "; ".join(
                                    res.get("evidence") or [])})
        if updates and not any(s.get("status") == "doing"
                               for s in steps):
            for step in steps:
                if step.get("status") == "todo":
                    step["status"] = "doing"
                    updates.append({"seq": step.get("seq"),
                                    "status": "doing",
                                    "evidence": "next step after "
                                                "auto-advance"})
                    break
        if updates:
            self.write_plans(data)
            self.emit("plan", plan=plan, plans=self.touched_plans())
        return updates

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

    def _last_tool_index(self):
        last = 0
        if self.log_path.exists():
            for line in self.log_path.read_text(
                    encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if entry.get("kind") == "tool_result":
                    last = max(last, int(
                        entry.get("payload", {}).get(
                            "tool_call_index") or 0))
        return last

    def record_tool_result(self, name, args, full):
        """Persist a full tool result; return its stable index."""
        self._tool_index += 1
        index = self._tool_index
        self.log("tool_result", {"tool_call_index": index, "tool": name,
                                 "args": args, "full_result": full})
        return index

    def search_log(self, keyword="", index=None,
                   start_line=0, end_line=0):
        if index:
            if self.log_path.exists():
                for line in self.log_path.read_text(
                        encoding="utf-8").splitlines():
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    payload = entry.get("payload", {})
                    if (entry.get("kind") == "tool_result" and
                            payload.get("tool_call_index") == index):
                        args = payload.get("args") or {}
                        if start_line or end_line:
                            body = ""
                            for key in LARGE_ARG_KEYS:
                                if isinstance(args.get(key), str):
                                    body = args[key]
                                    break
                            lines = body.splitlines()
                            lo = max(1, int(start_line or 1))
                            hi = min(len(lines),
                                     int(end_line or len(lines)))
                            return {"index": index,
                                    "tool": payload.get("tool"),
                                    "start_line": lo, "end_line": hi,
                                    "total_lines": len(lines),
                                    "text": "\n".join(
                                        lines[lo - 1:hi])}
                        return {"index": index, "tool": payload.get("tool"),
                                "args": args,
                                "full_result": payload.get("full_result")}
            return {"index": index,
                    "error": "no tool call with index {}".format(index)}
        hits = []
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                if keyword in line:
                    hits.append(line)
        return {"keyword": keyword, "hits": hits[-20:]}


def guarded_tool_invoke(session, name, args, invoke):
    """Execute one tool call under the shared guardrails.

    At most MAX_TOOL_ATTEMPTS consecutive failures per tool; a success
    resets the count; a locked tool is not executed and its count
    stays at the limit. The observation always reports
    consecutive_failures/failure_limit/failures_remaining. The full
    result is persisted with a stable tool_call_index and emitted as
    a tool event. Used for top-level tool_calls AND for tool
    functions called from inside run_python code, so both paths share
    counting, locking, indexing and UI events.
    Returns (full_observation_json, failed_bool).
    """
    failures = session.tool_attempts.get(name, 0)
    locked = failures >= MAX_TOOL_ATTEMPTS and name != "terminate"
    if locked:
        full = json.dumps({
            "error": "tool {} is LOCKED for the rest of this "
                     "task after {} consecutive failures "
                     "(attempted more than {} times). Do NOT "
                     "call {} again in this task; use other "
                     "tools, or terminate explaining the "
                     "blockage. 该工具在本任务内已锁定，"
                     "不要再调用，改用其他工具或 terminate "
                     "说明。".format(name, MAX_TOOL_ATTEMPTS,
                                    MAX_TOOL_ATTEMPTS, name)},
            ensure_ascii=False)
    else:
        try:
            full = invoke(args)
        except Exception as exc:  # tool layer must report fully
            full = json.dumps({"error": type(exc).__name__,
                               "detail": str(exc)})
    try:
        parsed = json.loads(full)
    except (ValueError, TypeError):
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {"result": parsed}
    failed = bool(parsed.get("error")) or \
        parsed.get("exit_code") not in (0, None)
    if locked:
        count = failures
    else:
        count = failures + 1 if failed else 0
    session.tool_attempts[name] = count
    parsed["consecutive_failures"] = count
    parsed["failure_limit"] = MAX_TOOL_ATTEMPTS
    parsed["failures_remaining"] = max(0, MAX_TOOL_ATTEMPTS - count)
    if failed and count >= MAX_TOOL_ATTEMPTS and not locked:
        parsed["note"] = (
            "tool {} has reached the consecutive-failure limit "
            "and is now LOCKED for the rest of this task; do "
            "not call it again, use other tools or terminate "
            "explaining the blockage.".format(name))
    # Executor-side plan acceptance: verify declared artifacts/checks
    # and advance statuses; report it in the observation so the model
    # does not spend rounds on plan_update_step bookkeeping.
    if name not in ("plan_create", "plan_set", "terminate"):
        try:
            updates = session.auto_advance_plan(
                tool_name=name, failed=failed,
                locked=bool(failed and count >= MAX_TOOL_ATTEMPTS),
                exit_code=parsed.get("exit_code"))
        except Exception:
            updates = []
        if updates:
            parsed["plan_auto_updates"] = updates
            parsed["plan_note"] = (
                "Plan auto-advanced by backend acceptance checks: "
                + "; ".join("step {} -> {} ({})".format(
                    u["seq"], u["status"], u["evidence"])
                    for u in updates)
                + ". Do NOT call plan_update_step for bookkeeping; "
                  "continue with the doing step, or terminate if "
                  "all steps are done and criteria are met.")
    full = json.dumps(parsed, ensure_ascii=False)
    index = session.record_tool_result(name, args, full)
    session.emit("tool", tool=name, args=args, ok=not failed,
                 tool_call_index=index,
                 observation=full[:OBSERVATION_LIMIT])
    return full, failed, index


# Tool functions injected into the persistent kernel. Plan/terminate
# stay top-level tool_calls; run_python/run_code are not callable
# from inside code (no recursion).
KERNEL_TOOL_NAMES = ("web_search", "web_fetch", "read_file",
                     "write_file", "exec_command", "search_log")


def build_tools(session):
    registry = {}  # name -> tool, filled at the end; run_python uses it
    @tool
    def plan_create(steps_json: str,
                    termination_criteria: str = "") -> str:
        """Create a new plan for this message. steps_json: JSON list of
        {"seq": int, "content": str, "status": "todo|doing|done|failed",
         "artifacts": [output paths this step must produce],
         "checks": [{"type": "file_exists|min_size|csv_rows|contains|
                     image_openable|exit_code_zero", "path": ...,
                     "bytes"/"min_rows"/"text": ...}]}.
        Declare artifacts/checks for every file-producing step: the
        backend verifies them after each tool call and marks steps
        done (next step doing) automatically, reporting
        plan_auto_updates in the observation; do not then use
        plan_update_step for bookkeeping. termination_criteria
        (required): the delivery standard decided up front, artifact
        list plus verification for each. Once met, terminate
        immediately without polishing. Returns the plan."""
        return json.dumps(session.create_plan(
            json.loads(steps_json), termination_criteria),
            ensure_ascii=False)

    @tool
    def plan_set(steps_json: str,
                 termination_criteria: str = "") -> str:
        """Alias of plan_create: create a new plan."""
        return json.dumps(session.create_plan(
            json.loads(steps_json), termination_criteria),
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

    scoped = session.scoped_path

    @tool
    def read_file(path: str) -> str:
        """Read a file. Bare relative path = session directory (exec
        cwd); shared/<name> = shared directory (/workspace/shared in
        exec); /workspace/... absolute forms resolve to the same.
        Never use this to re-read a file you just wrote in this task
        by any means: it is correct by default, exactly what you
        wrote. Only look back after a concrete execution error or
        failed check, and only at the part the error points to."""
        return json.dumps(session.sandbox.read_file(scoped(path)),
                          ensure_ascii=False)

    @tool
    def write_file(path: str, content: str) -> str:
        """Write a file. Bare relative path = session directory (exec
        cwd); shared/<name> = shared directory (/workspace/shared in
        exec); /workspace/... absolute forms resolve to the same."""
        return json.dumps(session.sandbox.write_file(scoped(path), content),
                          ensure_ascii=False)

    @tool
    def run_code(code: str, filename: str = "run_code.py",
                 timeout: int = 180) -> str:
        """Code-as-Action: write a complete Python script and run it
        in ONE call, returning exit_code/stdout/stderr/script_path.

        Prefer this for multi-step work: put data generation,
        aggregation, charting and report writing in a single complete
        script instead of write_file + exec_command rounds. filename
        follows the file-tool path rules: bare name = session
        directory, shared/<name> = shared directory. The script runs
        with the session directory as cwd, so relative output paths
        land there; use /workspace/shared/... inside the script for
        shared outputs (mkdir -p first).
        """
        target = scoped(filename or "run_code.py")
        written = session.sandbox.write_file(target, code)
        if isinstance(written, dict) and written.get("error"):
            return json.dumps(
                {"error": written["error"],
                 "detail": written.get("detail", ""),
                 "script_path": target}, ensure_ascii=False)
        workdir = "sessions/{}".format(session.conversation_id)
        script_abs = "/workspace/" + target
        command = ("mkdir -p /workspace/{wd} /workspace/shared && "
                   "cd /workspace/{wd} && python3 {script}").format(
                       wd=workdir, script=shlex.quote(script_abs))
        result = session.sandbox.exec(command, timeout)
        if not isinstance(result, dict):
            result = {"result": result}
        result = dict(result)
        result.setdefault("exit_code", 0 if not result.get("error") else 1)
        result["script_path"] = target
        return json.dumps(result, ensure_ascii=False)

    @tool
    def run_python(code: str, timeout: int = 180,
                   reset: bool = False) -> str:
        """Run a short Python snippet in the PERSISTENT kernel.

        Variables survive across calls (df from an earlier round is
        directly usable), cwd is the session directory. Injected
        tool functions callable from the code (each returns the same
        dict as the tool observation):
          web_search(query), web_fetch(url), read_file(path),
          write_file(path, content), exec_command(command, timeout=60),
          search_log(keyword="", index=0, start_line=0, end_line=0)
        Compose them with loops/conditions/data flow in ONE snippet
        instead of one tool_call per round. Kernel cwd is the
        SESSION directory: in plain Python code use the predefined
        SHARED (="/workspace/shared") / SESSION_DIR constants, e.g.
        pd.read_csv(f"{SHARED}/x.csv"); a relative "shared/x.csv"
        in open()/read_csv() will FAIL. Only the injected
        read_file/write_file functions accept "shared/<name>".
        Never re-read/print/cat a file you just wrote by ANY means
        (open(), read_text(), line ranges): it is correct by
        default. Only inspect it after a concrete execution error
        or failed check. Returns stdout, result
        (repr of the last expression, REPL-style), error (traceback
        or null; the kernel and its variables survive errors),
        timed_out, state_reset and inner_tool_calls. On error, fix
        only the failing part in the next snippet; do not rewrite
        everything. reset=true clears all variables first.
        """
        conv = session.conversation_id
        if reset:
            session.sandbox.kernel_reset(conv)
        reply = session.sandbox.kernel_exec(conv, code, timeout)
        inner = []
        # Relay: model code calling an injected tool function blocks
        # in the kernel; execute it here under the same guardrails
        # (failure counting/locking/index/events), then resume.
        while isinstance(reply, dict) and \
                reply.get("status") == "tool_request":
            name = reply.get("tool")
            args = reply.get("args") or {}
            if name in KERNEL_TOOL_NAMES and name in registry:
                full, failed, index = guarded_tool_invoke(
                    session, name, args, registry[name].invoke)
                result = json.loads(full)
            else:
                failed, index = True, None
                result = {"error": "tool {!r} is not available inside "
                                   "run_python".format(name)}
            inner.append({"tool": name, "ok": not failed,
                          "tool_call_index": index})
            reply = session.sandbox.kernel_tool_result(
                conv, reply.get("id"), result, timeout)
        if not isinstance(reply, dict):
            reply = {"error": "kernel reply not a dict: {!r}".format(reply)}
        out = {"stdout": reply.get("stdout", ""),
               "result": reply.get("result"),
               "error": reply.get("error"),
               "timed_out": bool(reply.get("timed_out")),
               "state_reset": bool(reply.get("state_reset")),
               "inner_tool_calls": inner}
        if reply.get("detail"):
            out["detail"] = reply["detail"]
        return json.dumps(out, ensure_ascii=False)

    @tool
    def create_sandbox() -> str:
        """Create the sandbox (shared across conversations, max one)."""
        return json.dumps(session.sandbox.ensure_sandbox(), ensure_ascii=False)

    @tool
    def close_sandbox() -> str:
        """Close the sandbox. Only call when explicitly needed."""
        return json.dumps(session.sandbox.close(), ensure_ascii=False)

    @tool
    def search_log(keyword: str = "", index: int = 0,
                   start_line: int = 0, end_line: int = 0) -> str:
        """Retrieve full tool results / large arguments from the log.

        Historical tool results are compressed to a 200-char digest
        and large content/code arguments to an index reference, both
        tagged [tool call #N name]. Pass index=N to get that call's
        complete original args and result; add start_line/end_line
        to get only that line range of its large content/code body
        (e.g. when editing a script). Or pass keyword to grep.
        """
        return json.dumps(session.search_log(
            keyword, index or None, start_line, end_line),
            ensure_ascii=False)


    @tool
    def web_search(query: str) -> str:
        """Search the web. Returns titles, URLs and snippets.

        Tries the configured provider chain (SEARCH_PROVIDERS env,
        default bocha,tavily,bing,so) with short
        per-provider timeouts; fails fast with a clear error when
        every provider is unreachable. On failure, do not detour into
        sandbox curl verification more than twice; terminate and say
        web verification was not possible.
        """
        return json.dumps(run_web_search(query), ensure_ascii=False)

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

    tools = [plan_create, plan_set, plan_get, plan_update_step,
             run_python, run_code,
             exec_command, read_file, write_file, create_sandbox,
             close_sandbox, search_log, web_search, web_fetch, terminate]
    registry.update({t.name: t for t in tools})
    return tools


INTENT_PROMPT = """You are the intent judge for a sandboxed agent that CAN
execute code and commands in its sandbox via tools (run_python,
run_code, exec_command, read_file, write_file, create/close sandbox). Never claim the agent
cannot run code. Judge the user's intent before anything else.
Reply with ONLY a JSON object. Intent judgment and plan creation
are ONE call: when needs_plan is true, include the full plan in the
same reply so no second model round is spent creating it:
{"needs_plan": true, "intent": "one sentence",
 "plan": {"steps": [{"seq": 1, "content": "...", "status": "doing",
                     "artifacts": ["shared/<output>"],
                     "checks": [{"type": "file_exists",
                                 "path": "shared/<output>"}]}],
          "termination_criteria": "delivery standard: exact artifact
          list plus how each is verified; once met, terminate
          immediately without polishing"}}
{"needs_plan": false, "intent": "one sentence", "plan": null}
Plan rules: 2-6 concrete steps, first step status "doing", rest
"todo". Every file-producing step declares "artifacts" (output
paths; bare name = session directory, "shared/<name>" = shared
directory) and "checks" (programmatic acceptance the backend
verifies automatically after each tool call, marking steps done
without bookkeeping rounds). Supported checks:
{"type":"file_exists","path":P}, {"type":"min_size","path":P,
"bytes":N}, {"type":"csv_rows","path":P,"min_rows":N} (data rows,
header excluded), {"type":"contains","path":P,"text":S},
{"type":"image_openable","path":P}, {"type":"exit_code_zero"}.
Steps producing no files may omit artifacts/checks.
needs_plan is true when the user asks to search the web, fetch a URL, run, execute, create, write,
test, compute with code, or anything requiring tools or multiple steps.
Exception: "is that the latest / up to date" follow-ups about a prior
answer need at most one web_search, not a heavy verification plan;
if search fails, answer from training knowledge and declare the time
point. Never plan sandbox curl detours to verify the same fact after
web_search/web_fetch failure (at most two such attempts).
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
    """First step: intent judgment AND plan creation in ONE call.

    When needs_plan is true the same reply carries the full plan
    (steps with artifacts/checks, termination_criteria), so the
    ReAct loop does not spend its first round on plan_create.
    Simple questions return plan=None and are answered directly
    with no plan shown. Streamed like every model call; its JSON
    deltas are token events with stage="intent" (clients do not
    render them as the reply).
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
        plan = verdict.get("plan")
        if not (isinstance(plan, dict)
                and isinstance(plan.get("steps"), list)
                and plan["steps"]):
            plan = None
        verdict = {"needs_plan": bool(verdict.get("needs_plan")),
                   "intent": str(verdict.get("intent", "")),
                   "direct_answer": str(verdict.get("direct_answer", "")),
                   "plan": plan if verdict.get("needs_plan") else None}
    except Exception as exc:
        verdict = {"needs_plan": True, "intent": "",
                   "direct_answer": "", "plan": None,
                   "judge_error": str(exc)}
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


def serialize_messages(messages):
    """LangChain messages -> JSON-safe dicts for the resume snapshot."""
    out = []
    for msg in messages:
        entry = {"type": type(msg).__name__, "content": msg.content}
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            entry["tool_calls"] = tool_calls
        tool_call_id = getattr(msg, "tool_call_id", None)
        if tool_call_id:
            entry["tool_call_id"] = tool_call_id
        extra = getattr(msg, "additional_kwargs", None)
        if extra:
            entry["additional_kwargs"] = extra
        out.append(entry)
    return out


def full_observation(full, index):
    """Current-round observation: complete, capped only for safety."""
    if len(full) <= OBSERVATION_FULL_LIMIT:
        return full
    return (full[:OBSERVATION_FULL_LIMIT] +
            "\n...[truncated at {} chars for context safety; full "
            "result: search_log index={}]".format(
                OBSERVATION_FULL_LIMIT, index))


def digest_observation(msg):
    """Historical tool result -> 200-char digest tagged with index."""
    extra = getattr(msg, "additional_kwargs", {}) or {}
    index = extra.get("tool_call_index")
    name = extra.get("tool_name", "tool")
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    if index is None:
        return msg
    digest = "[tool call #{} {}] {}".format(
        index, name, content[:OBSERVATION_LIMIT])
    if len(content) > OBSERVATION_LIMIT:
        digest += ("... (full result: search_log index={})".format(index))
    return ToolMessage(content=digest, tool_call_id=msg.tool_call_id,
                       additional_kwargs=extra)


def _large_arg_reference(name, key, value, args, index):
    lines = value.count("\n") + 1
    where = args.get("path") or args.get("filename") or ""
    ref = ("[large {} indexed: tool call #{} {} {} chars, {} lines{}; "
           "head: {!r} tail: {!r}; full text: search_log index={} "
           "(add start_line/end_line for a line range)]").format(
               key, index, name, len(value), lines,
               " path=" + str(where) if where else "",
               value[:120], value[-120:], index)
    return ref


def digest_large_args(msg, fresh_tool_call_ids, index_by_call_id):
    """Historical AIMessage: large content/code/command arguments
    become index references; everything else is untouched.

    The most recent round's calls (fresh ids) stay complete, exactly
    like fresh tool results. Pairing is preserved: tool_call ids,
    names and other args are unchanged, only the large string value
    is replaced in the copy sent to the model.
    """
    tool_calls = getattr(msg, "tool_calls", None) or []
    if not tool_calls:
        return msg
    changed = False
    new_calls = []
    for call in tool_calls:
        args = dict(call.get("args") or {})
        if call.get("id") not in fresh_tool_call_ids:
            index = (index_by_call_id or {}).get(call.get("id"))
            for key in LARGE_ARG_KEYS:
                value = args.get(key)
                if isinstance(value, str) and len(value) > LARGE_ARG_LIMIT:
                    args[key] = _large_arg_reference(
                        call.get("name", "tool"), key, value, args, index)
                    changed = True
        new_calls.append(dict(call, args=args))
    if not changed:
        return msg
    return AIMessage(content=msg.content, tool_calls=new_calls,
                     additional_kwargs=getattr(
                         msg, "additional_kwargs", {}) or {})


def context_messages(messages, fresh_tool_call_ids,
                     index_by_call_id=None):
    """Messages for the next generation.

    Tool results and large tool-call arguments from the most recent
    round stay complete; older tool results compress to a 200-char
    digest and older large content/code arguments to an index
    reference. The canonical messages list keeps full text (for
    snapshots), only the copy sent to the model is compressed.
    Tool call/result pairing is preserved.
    """
    out = []
    for msg in messages:
        if (isinstance(msg, ToolMessage) and
                msg.tool_call_id not in fresh_tool_call_ids):
            out.append(digest_observation(msg))
        elif isinstance(msg, AIMessage):
            out.append(digest_large_args(
                msg, fresh_tool_call_ids, index_by_call_id))
        else:
            out.append(msg)
    return out


def run_agent(model, session, user_message, max_cycles=MAX_CYCLES,
              images=None, emit=None, usage_tracker=None, started_at=None,
              history=None, control=None):
    """Explicit Plan + ReAct loop. Returns a result dict for the UI.

    When emit is given (async task), every step also emits events:
    intent, token (per model delta), plan, progress, tool, terminate.
    """
    if emit:
        session.event_sink = emit
    usage_tracker = usage_tracker if usage_tracker is not None else UsageTracker()
    started_at = started_at if started_at is not None else time.time()

    def finish(result, event_type="terminate"):
        finished_at = time.time()
        result.update({
            "started_at": started_at, "finished_at": finished_at,
            "duration_ms": int(round((finished_at - started_at) * 1000)),
            "usage": usage_tracker.snapshot()})
        if emit:
            emit(event_type, result=result, usage=result["usage"],
                 started_at=started_at, finished_at=finished_at,
                 duration_ms=result["duration_ms"])
        return result

    def stop_pending():
        return control is not None and control.stop_requested()

    def finish_stopped(stage, verdict, generated_text="", messages=None,
                       pending_tool_calls=None, progress=None, cycles=0):
        """Boundary stop: snapshot state for a later resume, emit stopped.

        Called only after a generation completed whole (or before the
        next one starts), so generated_text is never partial and any
        tool_calls are complete but deliberately not executed.
        """
        touched = session.touched_plans()
        result = {"status": "stopped", "stage": stage, "cycles": cycles,
                  "progress": progress or [],
                  "plan": touched[-1] if touched else None,
                  "plans": touched,
                  "intent": verdict["intent"],
                  "needs_plan": verdict["needs_plan"],
                  "summary": generated_text, "files": [],
                  "pending_tool_calls": pending_tool_calls or []}
        if control is not None:
            control.write_state({
                "version": 1, "stage": stage,
                "conversation_id": session.conversation_id,
                "user_message": user_message, "history": history,
                "verdict": verdict,
                "messages": serialize_messages(messages or []),
                "pending_tool_calls": pending_tool_calls or [],
                "plan": result["plan"], "plans": touched,
                "progress": progress or [],
                "generated_text": generated_text, "cycles": cycles,
                "usage": usage_tracker.snapshot(),
                "started_at": started_at})
        return finish(result, event_type="stopped")

    verdict = judge_intent(model, session, user_message, images, emit=emit,
                           usage_tracker=usage_tracker, history=history)
    if emit:
        emit("intent", intent=verdict["intent"],
             needs_plan=verdict["needs_plan"])
    if stop_pending():
        # Intent generation finished whole; stop before answering/loop.
        return finish_stopped("intent", verdict)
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
        if stop_pending():
            # Direct-answer generation completed whole; keep full text.
            return finish_stopped("answer", verdict,
                                  generated_text=answer)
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
    # Intent+plan merged: the plan arrived with the intent verdict,
    # create it now (emits the plan event for the frontend) and tell
    # the loop not to spend a round recreating it. Without a plan in
    # the verdict (parse fallback), the loop creates one as before.
    plan_note = ""
    if verdict.get("plan"):
        created = session.create_plan(
            verdict["plan"].get("steps") or [],
            verdict["plan"].get("termination_criteria") or "")
        plan_note = (
            "\n\nA plan was already created together with the intent "
            "judgment (plan_id {}): {}\nTermination criteria: {}\n"
            "Do NOT call plan_create again; start executing the "
            "doing step now. Declared artifacts/checks are verified "
            "by the backend after each tool call and steps advance "
            "automatically (see plan_auto_updates); do not use "
            "plan_update_step for bookkeeping.".format(
                created["plan_id"],
                json.dumps(created["steps"], ensure_ascii=False),
                created["termination_criteria"]))
    messages = ([SystemMessage(content=SYSTEM_PROMPT)]
                + history_messages(history)
                + [HumanMessage(content=_multimodal(
                    "Intent: {}\n\n{}{}".format(
                        verdict["intent"], user_message, plan_note),
                    images))])
    session.log("user", user_message)
    progress = []
    fresh_tool_call_ids = set()

    for cycle in range(1, max_cycles + 1):
        if stop_pending():
            # Previous tool round finished; stop before next generation.
            return finish_stopped("react", verdict, messages=messages,
                                  progress=progress, cycles=cycle - 1)
        response = stream_model(
            bound, context_messages(messages, fresh_tool_call_ids,
                                    session.tool_index_by_call_id),
            emit=emit, stage="react",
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
        if stop_pending():
            # Generation completed whole; do not execute its tool
            # calls, snapshot them as pending for resume.
            return finish_stopped(
                "react", verdict,
                generated_text=_chunk_text(response),
                messages=messages, pending_tool_calls=tool_calls,
                progress=progress, cycles=cycle)
        if not tool_calls:
            # No tool call and no termination: nudge once via observation.
            messages.append(HumanMessage(
                content="Continue with a tool call, or call terminate."))
            continue
        fresh_tool_call_ids = set()
        for call in tool_calls:
            name, args = call["name"], call.get("args", {})
            full, failed, index = guarded_tool_invoke(
                session, name, args, tools_by_name[name].invoke)
            # Current round: the agent sees the complete result.
            messages.append(ToolMessage(
                content=full_observation(full, index),
                tool_call_id=call["id"],
                additional_kwargs={"tool_call_index": index,
                                   "tool_name": name}))
            fresh_tool_call_ids.add(call["id"])
            session.tool_index_by_call_id[call["id"]] = index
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
