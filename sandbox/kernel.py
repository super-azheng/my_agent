#!/usr/bin/env python3
"""Persistent Python kernel running INSIDE the sandbox container.

One kernel process per conversation session. Variables survive across
exec requests (df created in one round is usable in the next), so the
agent writes short code snippets that compose injected tool functions
with loops/conditions/data flow instead of rewriting a whole script
every round (Code-as-Action, smolagents-style compromise).

Protocol: JSON lines on stdin/stdout.
  in : {"type": "exec", "code": str, "timeout": seconds}
       {"type": "tool_result", "id": n, "result": <parsed tool result>}
       {"type": "reset"} / {"type": "shutdown"}
  out: {"type": "ready"}
       {"type": "tool_request", "id": n, "tool": name, "args": {...}}
       {"type": "done", "stdout": str, "result": repr|None,
        "error": traceback|None, "timed_out": bool}
       {"type": "reset_done"}

Tool functions (web_search, web_fetch, read_file, write_file,
exec_command, search_log) do NOT execute here: they emit a
tool_request and block for the tool_result, which the agent backend
produces through its normal guarded tool layer (failure counting,
locking, result index). No backend token/key ever enters this
process, so model code cannot read one from the environment.

The protocol channel is a dup of the original stdout; fd 1 itself is
redirected to stderr so stray os.write(1, ...) from model code cannot
corrupt the protocol. print() during exec is captured and returned
in the done message.
"""
import ast
import io
import json
import os
import signal
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout

MAX_STDOUT_CHARS = 20000
MAX_RESULT_CHARS = 4000

_proto_out = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)  # model code writing fd 1 lands on stderr, not protocol
_proto_in = sys.stdin


def _send(message):
    _proto_out.write(json.dumps(message, ensure_ascii=False) + "\n")
    _proto_out.flush()


def _recv():
    line = _proto_in.readline()
    if not line:
        return None
    return json.loads(line)


class _ExecTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _ExecTimeout()


class Kernel:
    def __init__(self, session_id):
        self.session_id = session_id
        self._tool_seq = 0
        self._deadline = None
        self.globals = {}
        self.reset_state()

    # --- injected tool functions -------------------------------------
    def _call_tool(self, name, args):
        self._tool_seq += 1
        request_id = self._tool_seq
        # Pause the exec alarm while the backend runs the tool; the
        # remaining budget is re-armed when the result comes back.
        remaining = None
        if self._deadline is not None:
            remaining = max(0.0, self._deadline - _now())
            signal.setitimer(signal.ITIMER_REAL, 0)
        _send({"type": "tool_request", "id": request_id,
               "tool": name, "args": args})
        message = _recv()
        if self._deadline is not None:
            left = max(0.01, self._deadline - _now())
            signal.setitimer(signal.ITIMER_REAL, left)
        if message is None:
            raise RuntimeError("kernel protocol closed during tool call")
        if message.get("type") != "tool_result" or \
                message.get("id") != request_id:
            raise RuntimeError("unexpected kernel protocol message: "
                               + str(message)[:200])
        return message.get("result")

    def _tool_functions(self):
        def web_search(query):
            """Search the web; returns dict with results list."""
            return self._call_tool("web_search", {"query": query})

        def web_fetch(url):
            """Fetch a URL; returns dict with text."""
            return self._call_tool("web_fetch", {"url": url})

        def read_file(path):
            """Read a file (bare name = session dir, shared/<name> =
            shared dir); returns dict with content."""
            return self._call_tool("read_file", {"path": path})

        def write_file(path, content):
            """Write a file (bare name = session dir, shared/<name> =
            shared dir); returns dict with ok/path."""
            return self._call_tool("write_file",
                                   {"path": path, "content": content})

        def exec_command(command, timeout=60):
            """Run a shell command in the session dir; returns dict
            with exit_code/stdout/stderr."""
            return self._call_tool("exec_command",
                                   {"command": command,
                                    "timeout": timeout})

        def search_log(keyword="", index=0):
            """Retrieve a full historical tool result by index, or
            grep the conversation log by keyword."""
            return self._call_tool("search_log",
                                   {"keyword": keyword, "index": index})

        return {"web_search": web_search, "web_fetch": web_fetch,
                "read_file": read_file, "write_file": write_file,
                "exec_command": exec_command, "search_log": search_log}

    def reset_state(self):
        self.globals = {"__name__": "__main__", "__builtins__": __builtins__,
                        # Path constants for model code: kernel cwd is the
                        # session dir, so a bare relative path never reaches
                        # shared files. Use SHARED + "/<name>" (or
                        # f"{SHARED}/<name>") for shared outputs/inputs.
                        "SHARED": "/workspace/shared",
                        "SESSION_DIR": "/workspace/sessions/"
                                       + str(self.session_id)}
        self.globals.update(self._tool_functions())

    # --- execution ----------------------------------------------------
    def execute(self, code, timeout):
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        result_repr = None
        error = None
        timed_out = False
        timeout = max(1, min(int(timeout or 180), 600))
        self._deadline = _now() + timeout
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            tree = ast.parse(code, mode="exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = tree.body.pop()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                if tree.body:
                    exec(compile(tree, "<run_python>", "exec"), self.globals)
                if last_expr is not None:
                    value = eval(
                        compile(ast.Expression(last_expr.value),
                                "<run_python>", "eval"),
                        self.globals)
                    if value is not None:
                        result_repr = repr(value)[:MAX_RESULT_CHARS]
        except _ExecTimeout:
            timed_out = True
            error = ("TimeoutError: code exceeded {}s and was "
                     "interrupted; kernel state (variables) is kept, "
                     "but the interrupted statement may be partially "
                     "applied".format(timeout))
        except BaseException:  # noqa: BLE001 - report, kernel survives
            error = traceback.format_exc()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
            self._deadline = None
        stdout = stdout_buf.getvalue()
        stderr = stderr_buf.getvalue()
        if stderr:
            stdout = stdout + ("\n[stderr]\n" if stdout else "") + stderr
        return {"type": "done",
                "stdout": stdout[:MAX_STDOUT_CHARS],
                "result": result_repr,
                "error": error,
                "timed_out": timed_out}

    def serve(self):
        _send({"type": "ready", "session_id": self.session_id})
        while True:
            message = _recv()
            if message is None:
                return
            kind = message.get("type")
            if kind == "exec":
                _send(self.execute(message.get("code", ""),
                                   message.get("timeout", 180)))
            elif kind == "reset":
                self.reset_state()
                _send({"type": "reset_done"})
            elif kind == "shutdown":
                return
            else:
                _send({"type": "done", "stdout": "", "result": None,
                       "error": "unknown kernel message: " + str(kind),
                       "timed_out": False})


def _now():
    import time
    return time.time()


def main():
    session_id = sys.argv[1] if len(sys.argv) > 1 else "default"
    session_dir = "/workspace/sessions/" + session_id
    try:
        os.makedirs(session_dir, exist_ok=True)
        os.makedirs("/workspace/shared", exist_ok=True)
        os.chdir(session_dir)
    except OSError:
        pass  # local test runs outside the container
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    Kernel(session_id).serve()


if __name__ == "__main__":
    main()
