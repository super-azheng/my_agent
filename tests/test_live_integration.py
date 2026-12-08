"""Live integration tests against the deployed cloud host.

Run only when env vars are set:
  SANDBOX_URL=http://<host>:8765 SANDBOX_TOKEN=... \
  AGENT_URL=http://<host>:8767 AGENT_TOKEN=... pytest tests/test_live_integration.py
"""
import json
import os
import urllib.request

import pytest

SANDBOX_URL = os.environ.get("SANDBOX_URL")
AGENT_URL = os.environ.get("AGENT_URL")
pytestmark = pytest.mark.skipif(
    not (SANDBOX_URL and AGENT_URL), reason="live env not set")


def call(base, method, path, token=None, body=None):
    req = urllib.request.Request(
        base + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json",
                 **({"Authorization": "Bearer " + token} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "{}")


def test_sandbox_auth_and_lifecycle():
    token = os.environ["SANDBOX_TOKEN"]
    status, _ = call(SANDBOX_URL, "POST", "/sandboxes", body={})
    assert status == 401
    status, created = call(SANDBOX_URL, "POST", "/sandboxes", token, {})
    assert status == 201
    sid = created["sandbox_id"]
    try:
        status, again = call(SANDBOX_URL, "POST", "/sandboxes", token, {})
        assert again["sandbox_id"] == sid  # shared, at most one
        status, out = call(SANDBOX_URL, "POST",
                           "/sandboxes/{}/exec".format(sid), token,
                           {"command": "python3 -c 'print(40+2)'"})
        assert "42" in out["stdout"]
        status, out = call(SANDBOX_URL, "POST",
                           "/sandboxes/{}/exec".format(sid), token,
                           {"command": "curl -sI --max-time 10 https://example.com | head -1"})
        assert "403" in out["stdout"]  # whitelist blocks
    finally:
        call(SANDBOX_URL, "DELETE", "/sandboxes/{}".format(sid), token)


def test_agent_health_and_auth():
    status, out = call(AGENT_URL, "GET", "/health")
    assert status == 200 and out["ok"]
    status, _ = call(AGENT_URL, "POST", "/chat", body={})
    assert status == 401
