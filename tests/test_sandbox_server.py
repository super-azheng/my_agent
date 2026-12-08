import importlib
import os

import pytest


@pytest.fixture()
def srv(tmp_path, monkeypatch):
    monkeypatch.setenv("SANDBOX_TOKEN", "test-token")
    monkeypatch.setenv("SANDBOX_WORKSPACE_ROOT", str(tmp_path))
    spec = importlib.util.spec_from_file_location(
        "sandbox_server",
        os.path.join(os.path.dirname(__file__), "..", "sandbox", "server.py"))
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server.sandboxes.clear()
    return server


def test_single_sandbox_limit(srv, monkeypatch):
    monkeypatch.setattr(srv, "run_docker",
                        lambda args, timeout=60: type("R", (), {
                            "returncode": 0, "stdout": "", "stderr": ""})())
    sid = srv.create_sandbox()
    assert len(sid) == 12
    # second create adopts the shared sandbox instead of making another
    assert srv.create_sandbox() == sid
    assert len(srv.sandboxes) == 1
    srv.destroy_sandbox(sid)
    assert srv.sandboxes == {}


def test_path_escape_rejected(srv, tmp_path):
    (tmp_path / "abc123abc123").mkdir()
    with pytest.raises(ValueError):
        srv.safe_workspace_path("abc123abc123", "../etc/passwd")
    ok = srv.safe_workspace_path("abc123abc123", "sub/file.txt")
    assert str(ok).startswith(str(tmp_path))


def test_storage_limit_blocks_exec(srv, tmp_path, monkeypatch):
    sid = "abc123abc123"
    ws = tmp_path / sid
    ws.mkdir()
    (ws / "big.bin").write_bytes(b"x" * 100)
    monkeypatch.setattr(srv, "STORAGE_LIMIT_BYTES", 50)
    result = srv.exec_in_sandbox(sid, "echo hi", 5)
    assert "storage limit" in result["stderr"]


def test_memory_and_network_config(srv):
    assert srv.MEMORY == "1g"
    assert srv.STORAGE_LIMIT_BYTES == 5 * 1024 ** 3


def test_exec_timeout_kills(srv, monkeypatch):
    import subprocess

    def fake_run(args, timeout):
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(srv, "run_capture", fake_run)
    result = srv.exec_in_sandbox("abc123abc123", "sleep 99", 1)
    assert result["timed_out"] is True
