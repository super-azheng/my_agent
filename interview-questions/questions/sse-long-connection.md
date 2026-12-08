---
id: 4
slug: sse-long-connection
category: 计算机网络
tags: [字节, SSE, WebSocket, QUIC]
difficulty: 4
source: 小红书字节全栈一面面经整理
mastery: 未学
created_at: 2026-12-08
---

# 问题

LLM 流式输出为什么用 SSE 而不是 WebSocket？断线重连怎么做？HTTP 各版本、TCP/UDP、QUIC 有什么区别？

# 解答

- **SSE**：单向服务器推送，基于普通 HTTP，格式为 text/event-stream 文本块，天然适合 LLM 单向 token 流；基础设施兼容好、成本低；
- **WebSocket**：全双工长连接，适合语音打断、实时协作等双向场景，状态维护更重；
- **断线重连**：事件带递增 id，客户端重连时带 Last-Event-ID，服务器从日志补发错过的事件，心跳保活防代理掐连接；
- **HTTP 版本**：1.1 长连接但队头阻塞；2 多路复用二进制分帧；3 基于 QUIC；
- **TCP vs UDP**：TCP 可靠有序有拥塞控制，UDP 无连接低延迟；
- **QUIC**：基于 UDP 实现可靠传输、多路复用无队头阻塞、连接迁移、TLS 内置。
