import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "agent"))
sys.path.insert(0, os.path.join(ROOT, "sandbox"))
os.environ.setdefault("AGENT_LOG_ROOT", tempfile.mkdtemp())
os.environ.setdefault("SANDBOX_TOKEN", "test-token")
