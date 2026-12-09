# 部署沙盒后端（云主机）

前提：云主机已安装 Docker 并启动。

```bash
# 1. 放代码
mkdir -p /opt/my-agent/sandbox /var/lib/my-agent/workspaces
cp sandbox/server.py sandbox/kernel.py /opt/my-agent/sandbox/  # kernel.py 必须与 server.py 同目录

# 2. 写环境变量（令牌自己生成，不要提交到仓库）
cat > /etc/my-agent-sandbox.env <<EOF
SANDBOX_TOKEN=$(openssl rand -hex 24)
SANDBOX_PORT=8765
SANDBOX_IMAGE=python:3.12-slim
EOF
chmod 600 /etc/my-agent-sandbox.env

# 3. 预拉沙盒镜像
docker pull python:3.12-slim

# 4. 装 systemd 服务
cp sandbox/deploy/my-agent-sandbox.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now my-agent-sandbox

# 5. 验证
curl http://127.0.0.1:8765/health
```

云主机安全组需要放行后端端口（默认 8765），接口靠 Bearer Token 鉴权。
