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
import subprocess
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
    result = run_docker([
        "run", "-d",
        "--name", container_name(sandbox_id),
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
