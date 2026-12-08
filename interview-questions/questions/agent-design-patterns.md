---
id: 1
slug: agent-design-patterns
category: Agent 基础
tags: [设计模式, ReAct, 多智能体]
difficulty: 3
source: 自拟
mastery: 未学
created_at: 2026-12-08
---

# 问题

Agent 还有哪些设计模式？

# 解答

按四个层面分：

## 推理与规划层
- **ReAct**：思考、行动、观察循环。
- **Plan-and-Execute**：先出完整计划再逐步执行。
- **Reflexion**：做完后自我反思，把教训存进记忆。
- **Tree of Thoughts**：同时探索多条推理路径，评估后选最优。
- **Self-Consistency**：多次采样投票，用成本换可靠性。

## 工具与执行层
- **Tool Use / Function Calling**：结构化调用外部工具。
- **CodeAct**：模型写代码一次性完成多步操作，沙盒执行。
- **Computer Use**：直接操作浏览器或桌面界面。
- **Evaluator-Optimizer**：生成与评估循环到达标。

## 多智能体协作层
- **Supervisor-Worker**：主管分发，工人执行汇报。
- **Handoff / Swarm**：智能体间直接交接控制权。
- **Debate**：互相质疑辩论后收敛。
- **Blackboard**：共享状态板，各自读写。
- **Hierarchical**：分层规划、协调、执行。

## 系统工程层
- **Router**：先判断意图再分发路径。
- **Memory + RAG**：短期上下文加长期记忆检索。
- **Human-in-the-Loop**：关键步骤等人类确认。
- **Guardrail**：审查、权限隔离、沙盒限制。
- **Event-Driven**：事件驱动异步执行与流式推送。
