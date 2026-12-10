# 飞书桥接服务（feishu_bridge）

沙盒 Agent 的飞书机器人入口。本质是**协议翻译器 + 状态映射器**：独立进程，不改 agent 本体。

```text
飞书（长连接 WebSocket，出站连接，不开公网端口）
  ↕  消息事件 / 卡片消息
桥接服务（本目录，Docker 容器 my-agent-feishu-bridge）
  ↕  POST /chat + GET /tasks/{id}/events（Bearer token）
agent 后端 :8767（现有异步任务接口）
```

## 行为

- 私聊全响应；群聊只响应 @机器人 的消息
- 收到消息立刻回「思考中」卡片，任务在后台跑；轮询 agent 事件，
  聚合后编辑同一张卡片：思考中 → 进度 → 完成（Plan/工具调用在折叠区、
  生成文件列表、用时与 Token 在页脚）；失败显示人话错误卡片
- 飞书 chat_id 映射 agent conversation_id 并持久化（`state/` 目录），
  每个群/私聊是独立会话；message_id 去重持久化，事件重投不重复跑任务
- 卡片编辑限频（默认 ≥3 秒一次）；任务最长等待 30 分钟
- 长连接模式断线期间的消息飞书不补发（已知取舍）

## 配置（环境变量）

| 变量 | 说明 |
|---|---|
| `FEISHU_APP_ID` / `FEISHU_APP_SECRET` | 飞书自建应用凭证；未填时服务优雅等待不崩溃 |
| `AGENT_BACKEND_URL` | 默认 `http://127.0.0.1:8767` |
| `AGENT_TOKEN` | agent 后端 Bearer token |
| `MODEL_ENDPOINT` / `MODEL_NAME` / `MODEL_API_KEY` | 每次 /chat 透传的模型配置（后端不保存） |
| `FEISHU_BOT_OPEN_ID` | 可选，群聊 @ 过滤精确匹配机器人 |
| `BRIDGE_STATE_DIR` | 映射/去重状态目录，默认 `./state` |

## 飞书开放平台侧需要做的（az）

1. 飞书开放平台创建**企业自建应用**，开启「机器人」能力
2. 权限：`im:message`（收发消息）、`im:message.group_at_msg`（群聊 @ 消息）
   或按控制台提示开通消息相关权限
3. 事件订阅选择**长连接**模式，订阅 `im.message.receive_v1`
4. 发布应用，把机器人拉进群或直接私聊
5. 把 App ID / App Secret 填进云主机 `/etc/my-agent-feishu.env`
   （连同 `AGENT_TOKEN`、`MODEL_API_KEY`），然后
   `docker restart my-agent-feishu-bridge`

## 部署

```bash
bash feishu_bridge/deploy.sh   # 同步代码到云主机、构建镜像、重建容器
```

## 测试

```bash
python -m pytest tests/test_feishu_bridge.py -q
```

核心逻辑（映射/去重/@过滤/卡片聚合/轮询）纯标准库，mock 飞书与
agent 后端测试；lark-oapi SDK 只在真实连接时懒加载。
