#!/usr/bin/env python3
"""Minimal Docker sandbox backend.

Design goals (see docs/architecture.md):
- One Docker container per sandbox, created on demand, destroyed explicitly.
- Model-generated code is untrusted: no network, dropped capabilities,
  read-only root filesystem, CPU/memory/pids limits, execution timeout.
- Bearer-token authentication on every endpoint except /health.
- Python standard library only, so the host needs no pip installs.
"""
import json
import os
import re
import secrets
import select
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
try:
    from http.server import ThreadingHTTPServer
except ImportError:  # Python < 3.7 on older hosts
    from socketserver import ThreadingMixIn

    class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True
from pathlib import Path

TOKEN = os.environ.get("SANDBOX_TOKEN", "")
IMAGE = os.environ.get("SANDBOX_IMAGE", "my-agent-sandbox:latest")
WORKSPACE_ROOT = Path(os.environ.get("SANDBOX_WORKSPACE_ROOT", "/var/lib/my-agent/workspaces"))
PORT = int(os.environ.get("SANDBOX_PORT", "8765"))
CPUS = os.environ.get("SANDBOX_CPUS", "0.5")
MEMORY = os.environ.get("SANDBOX_MEMORY", "1g")
PIDS_LIMIT = os.environ.get("SANDBOX_PIDS_LIMIT", "128")
DEFAULT_TIMEOUT = 30
MAX_TIMEOUT = 120
MAX_OUTPUT_CHARS = 20000
STORAGE_LIMIT_BYTES = int(os.environ.get("SANDBOX_STORAGE_BYTES", str(5 * 1024**3)))
# Predefined exposed port range: host 18080-18099 -> container 8080-8099.
# The agent picks a free container port dynamically; mapping is fixed here
# (trusted layer) so the agent needs no host/docker permission.
EXPOSED_HOST_PORT_START = int(os.environ.get("SANDBOX_EXPOSED_HOST_PORT_START", "18080"))
EXPOSED_CONTAINER_PORT_START = int(os.environ.get("SANDBOX_EXPOSED_CONTAINER_PORT_START", "8080"))
EXPOSED_PORT_COUNT = int(os.environ.get("SANDBOX_EXPOSED_PORT_COUNT", "20"))
PUBLIC_HOST = os.environ.get("SANDBOX_PUBLIC_HOST", "8.153.158.112")


def exposed_port_pairs():
    return [
        (EXPOSED_CONTAINER_PORT_START + i, EXPOSED_HOST_PORT_START + i)
        for i in range(EXPOSED_PORT_COUNT)
    ]

SANDBOX_ID_RE = re.compile(r"^[a-f0-9]{12}$")
sandboxes = {}  # id -> {"created_at": float}


def container_name(sandbox_id: str) -> str:
    return f"my-agent-sandbox-{sandbox_id}"


def workspace_dir(sandbox_id: str) -> Path:
    return WORKSPACE_ROOT / sandbox_id


def workspace_usage_bytes(sandbox_id: str) -> int:
    base = workspace_dir(sandbox_id)
    total = 0
    for path in base.rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def run_capture(args, timeout):
    # capture_output/text kwargs need Python 3.7+; host runs 3.6.
    return subprocess.run(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True, timeout=timeout,
    )


def run_docker(args, timeout=60):
    return run_capture(["docker", *args], timeout=timeout)


def create_sandbox():
    if sandboxes:
        # Shared single sandbox: adopting the existing one keeps the
        # at-most-one rule while surviving backend restarts.
        return next(iter(sandboxes))
    sandbox_id = uuid.uuid4().hex[:12]
    ws = workspace_dir(sandbox_id)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / ".home").mkdir(exist_ok=True)
    (ws / ".cache").mkdir(exist_ok=True)
    # Container runs as uid 1000; make the workspace writable by it.
    for path in (ws, ws / ".home", ws / ".cache"):
        os.chown(path, 1000, 1000)
    port_args = []
    for container_port, host_port in exposed_port_pairs():
        port_args += ["-p", f"{host_port}:{container_port}"]
    exposed_env = ",".join(f"{c}:{h}" for c, h in exposed_port_pairs())
    result = run_docker([
        "run", "-d",
        "--name", container_name(sandbox_id),
        *port_args,
        "-e", f"EXPOSED_PORTS={exposed_env}",
        "-e", f"PUBLIC_HOST={PUBLIC_HOST}",
        "--network", os.environ.get("SANDBOX_NETWORK", "sandbox-net"),
        # Only egress is the whitelist proxy (npm / pip / git domains).
        "-e", "HTTP_PROXY=http://172.30.0.1:8766",
        "-e", "HTTPS_PROXY=http://172.30.0.1:8766",
        "-e", "http_proxy=http://172.30.0.1:8766",
        "-e", "https_proxy=http://172.30.0.1:8766",
        "-e", "NO_PROXY=localhost,127.0.0.1",
        # Root fs is read-only; caches must live in the workspace.
        "-e", "HOME=/workspace/.home",
        "-e", "npm_config_cache=/workspace/.cache/npm",
        "-e", "PIP_CACHE_DIR=/workspace/.cache/pip",
        "-e", "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple",
        "--cpus", CPUS,
        "--memory", MEMORY,
        "--memory-swap", MEMORY,
        "--pids-limit", PIDS_LIMIT,
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "1000:1000",
        "-v", f"{ws}:/workspace",
        "-w", "/workspace",
        IMAGE,
        "sleep", "infinity",
    ])
    if result.returncode != 0:
        raise RuntimeError(f"docker run failed: {result.stderr.strip()[:500]}")
    sandboxes[sandbox_id] = {"created_at": time.time()}
    return sandbox_id


def destroy_sandbox(sandbox_id: str):
    with kernels_lock:
        keys = [k for k in kernels if k[0] == sandbox_id]
    for key in keys:
        _drop_kernel(*key)
    run_docker(["rm", "-f", container_name(sandbox_id)], timeout=30)
    sandboxes.pop(sandbox_id, None)


def exec_in_sandbox(sandbox_id: str, command: str, timeout: int):
    if workspace_usage_bytes(sandbox_id) > STORAGE_LIMIT_BYTES:
        return {"exit_code": None, "stdout": "", "stderr": "sandbox storage limit exceeded (5GB)", "timed_out": False, "duration_ms": 0}
    timeout = max(1, min(int(timeout or DEFAULT_TIMEOUT), MAX_TIMEOUT))
    started = time.time()
    try:
        result = run_capture(
            ["docker", "exec", container_name(sandbox_id),
             "timeout", "--signal=KILL", str(timeout),
             "sh", "-c", command],
            timeout=timeout + 15,
        )
        return {
            "exit_code": result.returncode,
            "stdout": result.stdout[:MAX_OUTPUT_CHARS],
            "stderr": result.stderr[:MAX_OUTPUT_CHARS],
            "timed_out": result.returncode in (124, 137),
            "duration_ms": int((time.time() - started) * 1000),
        }
    except subprocess.TimeoutExpired:
        return {
            "exit_code": None,
            "stdout": "",
            "stderr": "execution timed out and was killed",
            "timed_out": True,
            "duration_ms": int((time.time() - started) * 1000),
        }


# --- Persistent Python kernels (one per conversation session) -------
# A kernel is a long-lived `docker exec -i ... python3 kernel.py`
# process inside the sandbox container; variables survive across
# exec calls. The agent backend drives it through the kernel
# endpoints below. When model code calls an injected tool function,
# the kernel emits a tool_request and blocks; this service returns it
# to the backend, which executes the tool through its guarded layer
# and posts the result back (tool_result endpoint) to resume the
# same exec. No token/key is passed into the container for this.
KERNEL_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
kernels = {}  # (sandbox_id, session_id) -> kernel record
kernels_lock = threading.Lock()


def _kernel_source_path():
    return Path(__file__).resolve().parent / "kernel.py"


class KernelRecord:
    def __init__(self, proc):
        self.proc = proc
        self.buffer = b""
        self.lock = threading.Lock()  # held across an exec+tool relay
        self.pending = False  # waiting for a tool_result from backend
        self.stderr_tail = []
        self._drain = threading.Thread(target=self._drain_stderr,
                                       daemon=True)
        self._drain.start()

    def _drain_stderr(self):
        try:
            for line in self.proc.stderr:
                self.stderr_tail.append(line.rstrip())
                del self.stderr_tail[:-20]
        except Exception:
            pass

    def send(self, message):
        self.proc.stdin.write(
            (json.dumps(message, ensure_ascii=False) + "\n").encode())
        self.proc.stdin.flush()

    def read_message(self, timeout):
        """One JSON line from the kernel, or None on timeout/EOF."""
        deadline = time.time() + timeout
        while b"\n" not in self.buffer:
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([self.proc.stdout], [], [],
                                        remaining)
            if not ready:
                return None
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                return None  # EOF: kernel died
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line.decode("utf-8", "replace"))

    def alive(self):
        return self.proc.poll() is None

    def kill(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            pass


def _install_kernel_file(sandbox_id):
    """Copy kernel.py into the workspace (container sees /workspace)."""
    source = _kernel_source_path()
    if not source.is_file():
        raise RuntimeError("kernel.py missing next to sandbox server")
    target_dir = workspace_dir(sandbox_id) / ".kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "kernel.py"
    data = source.read_bytes()
    if not target.is_file() or target.read_bytes() != data:
        target.write_bytes(data)
    for path in (target_dir, target):
        try:
            os.chown(path, 1000, 1000)
        except OSError:
            pass


def _start_kernel(sandbox_id, session_id):
    _install_kernel_file(sandbox_id)
    session_dir = workspace_dir(sandbox_id) / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    for path in (session_dir.parent, session_dir):
        try:
            os.chown(path, 1000, 1000)
        except OSError:
            pass
    proc = subprocess.Popen(
        ["docker", "exec", "-i",
         "-w", "/workspace/sessions/" + session_id,
         container_name(sandbox_id),
         "python3", "/workspace/.kernel/kernel.py", session_id],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE)
    record = KernelRecord(proc)
    ready = record.read_message(timeout=60)
    if not ready or ready.get("type") != "ready":
        tail = "; ".join(record.stderr_tail[-5:])
        record.kill()
        raise RuntimeError("kernel failed to start: " + tail[:500])
    return record


def _get_kernel(sandbox_id, session_id):
    key = (sandbox_id, session_id)
    with kernels_lock:
        record = kernels.get(key)
        if record is not None and not record.alive():
            kernels.pop(key, None)
            record = None
        if record is None:
            record = _start_kernel(sandbox_id, session_id)
            kernels[key] = record
        return record


def _drop_kernel(sandbox_id, session_id):
    with kernels_lock:
        record = kernels.pop((sandbox_id, session_id), None)
    if record is not None:
        record.kill()
    return record


def _kernel_reply(sandbox_id, session_id, record, timeout):
    """Read the kernel's next message for an in-flight exec.

    Returns the HTTP payload: tool_request (exec stays pending, lock
    kept) or done (lock released). Timeout/EOF kills the kernel; the
    next exec starts a fresh one and the payload says state_reset.
    """
    message = record.read_message(timeout=timeout)
    if message is None:
        _drop_kernel(sandbox_id, session_id)
        if record.lock.locked():
            record.lock.release()
        return {"status": "done", "stdout": "", "result": None,
                "error": "kernel timed out or died and was restarted; "
                         "variables from earlier rounds are lost "
                         "(state reset)",
                "timed_out": True, "state_reset": True}
    if message.get("type") == "tool_request":
        record.pending = True
        return {"status": "tool_request", "id": message.get("id"),
                "tool": message.get("tool"), "args": message.get("args")}
    record.pending = False
    if record.lock.locked():
        record.lock.release()
    return {"status": "done", "stdout": message.get("stdout", ""),
            "result": message.get("result"),
            "error": message.get("error"),
            "timed_out": bool(message.get("timed_out")),
            "state_reset": False}


def kernel_exec(sandbox_id, session_id, code, timeout):
    timeout = max(1, min(int(timeout or 180), MAX_TIMEOUT * 5))
    record = _get_kernel(sandbox_id, session_id)
    if record.pending:
        # A previous exec is still waiting for its tool_result; the
        # backend relay was abandoned. Restart for a clean state.
        _drop_kernel(sandbox_id, session_id)
        record = _get_kernel(sandbox_id, session_id)
        state_reset = True
    else:
        state_reset = False
    if not record.lock.acquire(timeout=timeout + 60):
        return {"status": "done", "stdout": "", "result": None,
                "error": "kernel busy with another exec",
                "timed_out": False, "state_reset": False}
    try:
        record.send({"type": "exec", "code": code, "timeout": timeout})
    except Exception as exc:
        _drop_kernel(sandbox_id, session_id)
        record.lock.release()
        return {"status": "done", "stdout": "", "result": None,
                "error": "kernel write failed ({}); state reset".format(exc),
                "timed_out": False, "state_reset": True}
    reply = _kernel_reply(sandbox_id, session_id, record, timeout + 30)
    if state_reset and reply.get("status") == "done":
        reply["state_reset"] = True
    return reply


def kernel_tool_result(sandbox_id, session_id, request_id, result,
                       timeout):
    with kernels_lock:
        record = kernels.get((sandbox_id, session_id))
    if record is None or not record.pending:
        return {"status": "done", "stdout": "", "result": None,
                "error": "no pending tool request for this kernel; "
                         "state reset", "timed_out": False,
                "state_reset": True}
    timeout = max(1, min(int(timeout or 180), MAX_TIMEOUT * 5))
    try:
        record.send({"type": "tool_result", "id": request_id,
                     "result": result})
    except Exception as exc:
        _drop_kernel(sandbox_id, session_id)
        if record.lock.locked():
            record.lock.release()
        return {"status": "done", "stdout": "", "result": None,
                "error": "kernel write failed ({}); state reset".format(exc),
                "timed_out": False, "state_reset": True}
    return _kernel_reply(sandbox_id, session_id, record, timeout + 30)


def kernel_reset(sandbox_id, session_id):
    with kernels_lock:
        record = kernels.get((sandbox_id, session_id))
    if record is None:
        return {"ok": True, "note": "no kernel running"}
    if record.pending or not record.alive():
        _drop_kernel(sandbox_id, session_id)
        return {"ok": True, "note": "kernel restarted"}
    with record.lock:
        try:
            record.send({"type": "reset"})
            message = record.read_message(timeout=30)
        except Exception:
            message = None
        if not message or message.get("type") != "reset_done":
            _drop_kernel(sandbox_id, session_id)
            return {"ok": True, "note": "kernel restarted"}
    return {"ok": True}


def safe_workspace_path(sandbox_id: str, relative: str) -> Path:
    """Resolve a path inside the sandbox workspace, rejecting escapes."""
    base = workspace_dir(sandbox_id).resolve()
    target = (base / relative).resolve()
    if base != target and base not in target.parents:
        raise ValueError("path escapes workspace")
    return target


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep stdout clean; systemd journals it
        print(f"{self.command} {self.path}", flush=True)

    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode())

    def authorized(self):
        if not TOKEN:
            return False
        header = self.headers.get("Authorization", "")
        return secrets.compare_digest(header, f"Bearer {TOKEN}")

    def do_GET(self):
        if self.path == "/health":
            return self.send_json(200, {"ok": True, "sandboxes": len(sandboxes)})
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        try:
            body = self.read_json()
        except (ValueError, UnicodeDecodeError):
            return self.send_json(400, {"error": "invalid json"})
        if self.path == "/sandboxes":
            try:
                sandbox_id = create_sandbox()
            except RuntimeError as exc:
                status = 409 if "limit reached" in str(exc) else 500
                return self.send_json(status, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - report to caller
                return self.send_json(500, {"error": str(exc)})
            return self.send_json(201, {"sandbox_id": sandbox_id})
        km = re.match(
            r"^/sandboxes/([a-f0-9]{12})/kernel/([A-Za-z0-9_-]{1,64})/"
            r"(exec|tool_result|reset)$", self.path)
        if km:
            sandbox_id, session_id, action = km.groups()
            if sandbox_id not in sandboxes:
                return self.send_json(404, {"error": "sandbox not found"})
            try:
                if action == "exec":
                    return self.send_json(200, kernel_exec(
                        sandbox_id, session_id, body.get("code", ""),
                        body.get("timeout", 180)))
                if action == "tool_result":
                    return self.send_json(200, kernel_tool_result(
                        sandbox_id, session_id, body.get("id"),
                        body.get("result"), body.get("timeout", 180)))
                return self.send_json(
                    200, kernel_reset(sandbox_id, session_id))
            except Exception as exc:  # noqa: BLE001
                return self.send_json(500, {"error": str(exc)})
        m = re.match(r"^/sandboxes/([a-f0-9]{12})/(exec|files/read|files/write)$", self.path)
        if not m:
            return self.send_json(404, {"error": "not found"})
        sandbox_id, action = m.group(1), m.group(2)
        if sandbox_id not in sandboxes:
            return self.send_json(404, {"error": "sandbox not found"})
        if action == "exec":
            command = body.get("command", "")
            if not command:
                return self.send_json(400, {"error": "command is required"})
            return self.send_json(200, exec_in_sandbox(
                sandbox_id, command, body.get("timeout", DEFAULT_TIMEOUT)))
        if action == "files/write":
            return self.write_file(sandbox_id, body)
        return self.read_file(sandbox_id, body)

    def do_DELETE(self):
        if not self.authorized():
            return self.send_json(401, {"error": "unauthorized"})
        m = re.match(r"^/sandboxes/([a-f0-9]{12})$", self.path)
        if not m:
            return self.send_json(404, {"error": "not found"})
        destroy_sandbox(m.group(1))
        return self.send_json(200, {"ok": True})

    def list_files(self, sandbox_id):
        if sandbox_id not in sandboxes:
            return self.send_json(404, {"error": "sandbox not found"})
        base = workspace_dir(sandbox_id)
        files = []
        for path in sorted(base.rglob("*")):
            if path.is_file():
                files.append({
                    "path": str(path.relative_to(base)),
                    "size": path.stat().st_size,
                })
        return self.send_json(200, {"files": files})

    def write_file(self, sandbox_id, body):
        try:
            target = safe_workspace_path(sandbox_id, body.get("path", ""))
        except ValueError as exc:
            return self.send_json(400, {"error": str(exc)})
        content = body.get("content", "")
        if workspace_usage_bytes(sandbox_id) + len(content.encode()) > STORAGE_LIMIT_BYTES:
            return self.send_json(413, {"error": "sandbox storage limit exceeded (5GB)"})
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        os.chown(target, 1000, 1000)
        # Session directories created here must be writable by the
        # sandbox user (uid 1000) when commands run there.
        base = workspace_dir(sandbox_id).resolve()
        parent = target.parent
        while parent != base and base in parent.parents:
            os.chown(parent, 1000, 1000)
            parent = parent.parent
        return self.send_json(200, {"ok": True, "path": body.get("path", "")})

    def read_file(self, sandbox_id, body):
        try:
            target = safe_workspace_path(sandbox_id, body.get("path", ""))
        except ValueError as exc:
            return self.send_json(400, {"error": str(exc)})
        if not target.is_file():
            return self.send_json(404, {"error": "file not found"})
        return self.send_json(200, {
            "path": body.get("path", ""),
            "content": target.read_text(encoding="utf-8", errors="replace")[:MAX_OUTPUT_CHARS],
        })


def adopt_existing():
    """Recover sandbox records from running containers after restart."""
    result = run_docker(["ps", "--format", "{{.Names}}"], timeout=30)
    for name in result.stdout.splitlines():
        if name.startswith("my-agent-sandbox-"):
            sandbox_id = name[len("my-agent-sandbox-"):]
            if SANDBOX_ID_RE.match(sandbox_id):
                sandboxes[sandbox_id] = {"created_at": time.time()}


def main():
    if not TOKEN:
        raise SystemExit("SANDBOX_TOKEN environment variable is required")
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    adopt_existing()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"sandbox backend listening on :{PORT}, image={IMAGE}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
