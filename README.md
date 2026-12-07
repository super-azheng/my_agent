# my_agent

一个从零手写、逐步可控迭代的 Agent 项目。原则：意图先行、最小可控单元、每一层都能预测、能解释、能修改之后，再叠下一层。

## 结构

```text
my_agent/
├── sandbox/      # 沙盒系统：Docker 隔离执行层（后端服务 + 部署脚本）
├── agent/        # 单 Agent 系统：模型抽象、工具、Agent 循环
├── multi_agent/  # 多 Agent 系统（后续：在单 Agent 之上升级）
├── docs/         # 架构与设计取舍记录
└── tests/        # 测试
```

## 当前进度

- [x] 聊天 GUI（任务输入 → 聊天形态，含 API 配置、Markdown 渲染、加载气泡）
- [x] 沙盒后端：Docker 容器隔离、资源限制、鉴权接口（`sandbox/`）
- [ ] Agent 工具循环：模型通过 tool calling 调用沙盒工具
- [ ] 多 Agent：规划 / 执行 / 审查 / 测试协作

## 沙盒后端接口

所有接口（除 `/health`）需要请求头 `Authorization: Bearer <SANDBOX_TOKEN>`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| POST | `/sandboxes` | 创建沙盒，返回 `sandbox_id` |
| POST | `/sandboxes/{id}/exec` | 在沙盒里执行命令，body: `{"command": "...", "timeout": 30}` |
| POST | `/sandboxes/{id}/files/write` | 写工作区文件，body: `{"path": "...", "content": "..."}` |
| POST | `/sandboxes/{id}/files/read` | 读工作区文件，body: `{"path": "..."}` |
| GET | `/sandboxes/{id}/files` | 列工作区文件 |
| DELETE | `/sandboxes/{id}` | 销毁沙盒 |

部署见 `sandbox/deploy/`。
