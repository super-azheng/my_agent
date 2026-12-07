# 单 Agent 系统

目标：亲手写 Agent 循环，而不是套框架。核心四件事：

1. **Provider**：模型抽象层，`chat(messages, tools) -> {text, tool_calls, usage}`，
   上层不关心是哪家模型。
2. **Tool**：每个工具 = 名字 + JSON Schema 参数 + 执行函数 + 结果截断规则。
   第一批工具：`run_code` / `read_file` / `write_file` / `list_files`，
   全部走沙盒后端接口执行。
3. **Loop**：思考 → 工具调用 → 结果回填 → 再思考，
   直到模型给出最终回答或触发步数 / token / 超时上限。
4. **Trace**：每一步结构化记录（耗时、token、结果），调试、评估、界面展示都靠它。

当前聊天 GUI 与模型调用已跑通；工具循环是下一块最小可控单元。
