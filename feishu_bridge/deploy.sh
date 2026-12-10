#!/usr/bin/env bash
# Deploy the Feishu bridge to the cloud host as a Docker container.
# Credentials live only in /etc/my-agent-feishu.env on the host
# (placeholder values until az provides App ID/Secret; the bridge
# waits gracefully without them). Never put real secrets in this repo.
set -euo pipefail

HOST="${FEISHU_BRIDGE_HOST:-root@8.153.158.112}"
SSH_OPTS="-F $HOME/.ssh/config -o UserKnownHostsFile=$HOME/.ssh/known_hosts"
DIR="$(cd "$(dirname "$0")" && pwd)"

ssh $SSH_OPTS "$HOST" "mkdir -p /opt/my-agent/feishu_bridge /var/lib/my-agent/feishu-state"
scp $SSH_OPTS "$DIR/bridge.py" "$DIR/requirements.txt" "$DIR/Dockerfile" \
    "$HOST:/opt/my-agent/feishu_bridge/"

ssh $SSH_OPTS "$HOST" bash -s <<'REMOTE'
set -euo pipefail
if [ ! -f /etc/my-agent-feishu.env ]; then
  umask 077
  cat > /etc/my-agent-feishu.env <<'ENV'
FEISHU_APP_ID=PLACEHOLDER
FEISHU_APP_SECRET=PLACEHOLDER
AGENT_BACKEND_URL=http://127.0.0.1:8767
AGENT_TOKEN=PLACEHOLDER
MODEL_ENDPOINT=https://api.deepseek.com
MODEL_NAME=deepseek-flash
MODEL_API_KEY=PLACEHOLDER
BRIDGE_STATE_DIR=/state
ENV
  chmod 600 /etc/my-agent-feishu.env
fi
# Reuse the agent backend token already on this host (value never
# printed or leaves the host); only fills the placeholder once.
if grep -q '^AGENT_TOKEN=PLACEHOLDER' /etc/my-agent-feishu.env \
   && [ -f /etc/my-agent-backend.env ]; then
  TOKEN_LINE=$(grep '^AGENT_TOKEN=' /etc/my-agent-backend.env | head -1)
  if [ -n "$TOKEN_LINE" ]; then
    sed -i "s|^AGENT_TOKEN=.*|$TOKEN_LINE|" /etc/my-agent-feishu.env
  fi
fi
cd /opt/my-agent/feishu_bridge
docker build -t my-agent-feishu-bridge:latest .
docker rm -f my-agent-feishu-bridge >/dev/null 2>&1 || true
docker run -d --name my-agent-feishu-bridge \
  --network host --restart unless-stopped \
  --env-file /etc/my-agent-feishu.env \
  -v /var/lib/my-agent/feishu-state:/state \
  my-agent-feishu-bridge:latest
sleep 2
docker ps --filter name=my-agent-feishu-bridge --format '{{.Names}} {{.Status}}'
docker logs my-agent-feishu-bridge --tail 5
REMOTE
