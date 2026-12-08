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

## 为什么 SSE 而不是 WebSocket

核心原因：**LLM 回复是单向的**。用户发一句话，模型持续吐 token，中间用户不需要再往连接里发东西，WebSocket 的双向能力用不上。

- **协议匹配**：一次 LLM 调用本质是 HTTP 请求加持续返回的响应，SSE 就是在这个响应上分块写数据，不改变请求模型；WebSocket 要升级协议、维护长连接状态；
- **基础设施兼容**：SSE 走普通 HTTP，CDN、负载均衡、反向代理、防火墙都认识，鉴权、限流、日志、计费体系直接能用；WebSocket 是有状态长连接，负载均衡要粘性会话，扩容和故障转移更麻烦；
- **规模成本**：SSE 连接就是一个普通 HTTP 响应，写完就关；WebSocket 每条连接要维护帧协议、心跳、状态机，同等资源 SSE 并发更高；
- **客户端简单**：SSE 是纯文本行，几十行代码可解析，断线重发请求即可。

什么时候才用 WebSocket：需要真正双向实时交互时，如语音对话随时打断模型（OpenAI Realtime API）、实时协作编辑、多人游戏。

## SSE 格式与实现要点

响应头声明 `Content-Type: text/event-stream`，服务器保持连接打开持续写文本块，事件间空行分隔：

```text
event: plan
id: 42
data: {"plan_id": 1, "steps": [...]}

: 注释行，通常做心跳保活

event: done
id: 44
data: {"summary": "任务完成"}
```

- `data` 是内容（唯一必填），`event` 是类型，`id` 是序号，`retry` 告诉客户端重连间隔；
- 浏览器原生 EventSource 自带自动重连，但只能 GET、不能带自定义请求头（令牌放不进 Authorization），实际项目常用 fetch 手动读流，自己写解析和重连；
- 服务器逐块写出并立即刷新，响应头加 `Cache-Control: no-cache` 和 `X-Accel-Buffering: no`，防止代理攒批把流式变成假流式。

## 断线重连

断线是常态：手机切后台、网络抖动、代理超时都会断。事件带递增 id 并先落盘再推送，客户端重连带上 Last-Event-ID，服务器从事件日志补发错过的事件，客户端按 id 去重；服务器定期发注释行心跳，防止连接被中间代理当空闲掐掉。

## HTTP 版本、TCP/UDP、QUIC

- **HTTP/1.1**：长连接，但同一连接上请求串行，队头阻塞；
- **HTTP/2**：二进制分帧、多路复用，一个连接并行多个流，但底层 TCP 丢包仍会阻塞所有流；
- **HTTP/3**：基于 QUIC；
- **TCP vs UDP**：TCP 可靠有序、有拥塞控制；UDP 无连接、低延迟、不保证到达；
- **QUIC**：基于 UDP 实现可靠传输，多路复用无队头阻塞，支持连接迁移，TLS 内置。

**结合我的项目讲**：我的 Agent 事件流可直接对应 intent、plan、progress、tool、done、error 事件类型，每事件带递增 id 先写日志再推送，断线按 id 补齐，流式层和日志溯源是同一套东西。
