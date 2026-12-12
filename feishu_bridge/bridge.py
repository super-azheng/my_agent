#!/usr/bin/env python3
"""Feishu (Lark) bridge for the Sandbox Agent.

Essence: a protocol translator + state mapper. It owns no intelligence:
Feishu message events -> agent backend POST /chat (async task), then it
polls GET /tasks/{id}/events and aggregates the event stream into one
Feishu card that it edits in place (thinking -> progress -> result).

Layout:
- Core logic in this file is pure stdlib and unit-testable with mocks
  (mapping, dedup, @-filter, card aggregation, polling loop).
- The lark-oapi SDK is only touched in FeishuClient / main(), imported
  lazily, so tests and credential-less startup never need it.
- Long-connection (WebSocket) mode: outbound only, no public port.
  Messages sent while the bridge is offline are lost (Feishu does not
  redeliver in long-connection mode) -- accepted trade-off.

Env:
  FEISHU_APP_ID / FEISHU_APP_SECRET   bot app credentials (placeholder
                                      until az provides them; service
                                      waits gracefully without them)
  AGENT_BACKEND_URL                   default http://127.0.0.1:8767
  AGENT_TOKEN                         bearer token for agent backend
  MODEL_ENDPOINT / MODEL_NAME / MODEL_API_KEY
                                      passed through to /chat per task
                                      (backend requires model config in
                                      the request body, stores nothing)
  BRIDGE_STATE_DIR                    mapping/dedup state, default ./state
  FEISHU_BOT_OPEN_ID                  optional; group @-filter fallback
                                      when mentions carry no app id
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid

# ---------------------------------------------------------------- state


class JsonState:
    """Tiny persistent JSON dict (atomic replace), thread-safe."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self.data = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    self.data = json.load(fh) or {}
            except (ValueError, OSError):
                self.data = {}

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, ensure_ascii=False)
        os.replace(tmp, self.path)

    def get(self, key, default=None):
        with self._lock:
            return self.data.get(key, default)

    def set(self, key, value):
        with self._lock:
            self.data[key] = value
            self._save()


class ConversationMap:
    """Feishu chat_id -> agent conversation_id, persisted.

    One Feishu chat (group or p2p) is one agent conversation, so
    sessions stay isolated exactly like separate web conversations.
    """

    def __init__(self, state_dir):
        self._state = JsonState(os.path.join(state_dir, "conversations.json"))

    def conversation_id(self, chat_id):
        existing = self._state.get(chat_id)
        if existing:
            return existing
        conv = "feishu-" + uuid.uuid4().hex[:16]
        self._state.set(chat_id, conv)
        return conv


class HistoryStore:
    """Per-chat completed turns, persisted.

    The agent backend is stateless about history: POST /chat takes a
    client-sent `history` array of prior turns (the web UI sends it).
    The bridge must do the same, or every Feishu message is turn one.
    """

    def __init__(self, state_dir, limit=20, max_chars=4000):
        self._state = JsonState(os.path.join(state_dir, "history.json"))
        self.limit = limit
        self.max_chars = max_chars
        self._lock = threading.Lock()

    def get(self, chat_id):
        return list(self._state.get(chat_id) or [])

    def append_turn(self, chat_id, user_text, assistant_text):
        if not assistant_text:
            return
        with self._lock:
            turns = list(self._state.get(chat_id) or [])
            turns.append({"role": "user",
                          "content": user_text[:self.max_chars]})
            turns.append({"role": "assistant",
                          "content": assistant_text[:self.max_chars]})
            self._state.set(chat_id, turns[-self.limit:])


class Dedup:
    """Processed message_ids, persisted with a bounded size.

    Feishu may redeliver an event; the same message must never start
    two agent tasks.
    """

    def __init__(self, state_dir, limit=2000):
        self._state = JsonState(os.path.join(state_dir, "seen_messages.json"))
        self.limit = limit

    def seen(self, message_id):
        return bool(message_id) and message_id in (self._state.get("ids") or [])

    def mark(self, message_id):
        if not message_id:
            return
        ids = list(self._state.get("ids") or [])
        if message_id in ids:
            return
        ids.append(message_id)
        self._state.set("ids", ids[-self.limit:])


# ------------------------------------------------------- inbound parsing

_MENTION_PLACEHOLDER = re.compile(r"@_user_\d+\s*")


def parse_message_event(event, bot_open_id=""):
    """Normalize a Feishu im.message.receive_v1 event payload.

    Accepts the raw event dict (the `event` field of the callback, or
    the SDK-decoded equivalent). Returns None for anything that should
    not reach the agent: non-text messages, empty text, group messages
    that do not @ the bot. p2p messages always pass.
    """
    message = (event or {}).get("message") or {}
    chat_id = message.get("chat_id") or ""
    message_id = message.get("message_id") or ""
    chat_type = message.get("chat_type") or ""
    if not chat_id or message.get("message_type") != "text":
        return None
    mentions = message.get("mentions") or []
    if chat_type == "group":
        # In groups only respond when @-ed. A mention counts as the bot
        # when its id matches the configured bot open_id, or (SDK long
        # connection usually strips other bots) when any mention exists
        # and no bot_open_id is configured to check against.
        if bot_open_id:
            hit = any(
                ((m.get("id") or {}).get("open_id") == bot_open_id)
                for m in mentions)
        else:
            hit = bool(mentions)
        if not hit:
            return None
    try:
        content = json.loads(message.get("content") or "{}")
    except ValueError:
        return None
    text = _MENTION_PLACEHOLDER.sub("", content.get("text") or "").strip()
    if not text:
        return None
    sender = ((event.get("sender") or {}).get("sender_id") or {})
    return {
        "chat_id": chat_id,
        "message_id": message_id,
        "chat_type": chat_type,
        "text": text,
        "sender_open_id": sender.get("open_id") or "",
    }


# ------------------------------------------------------------ agent side


class AgentClient:
    """Thin client for the agent backend async-task API."""

    def __init__(self, base_url, token, model, timeout=30):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.model = model  # {endpoint, model, api_key}
        self.timeout = timeout

    def _call(self, method, path, body=None):
        req = urllib.request.Request(
            self.base_url + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.token})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def start_chat(self, conversation_id, message, history=None):
        result = self._call("POST", "/chat", {
            "conversation_id": conversation_id,
            "message": message,
            "history": history or [],
            "model": self.model,
        })
        return result["task_id"]

    def poll_events(self, task_id, after=0):
        return self._call(
            "GET", "/tasks/{}/events?after={}".format(task_id, after))


# --------------------------------------------------------- card building

_STATUS_ICON = {"done": "✅", "doing": "🔄", "pending": "⬜",
                "failed": "❌", "skipped": "⏭️"}


def _plan_lines(plan):
    lines = []
    for step in (plan or {}).get("steps") or []:
        icon = _STATUS_ICON.get(step.get("status"), "⬜")
        lines.append("{} {}".format(icon, step.get("content") or ""))
    return lines


class CardAggregator:
    """Fold the agent event stream into card state.

    Token deltas accumulate into the reply text; plan/tool events feed
    the collapsible detail section; terminate/error/stopped finalize.
    """

    def __init__(self, user_text=""):
        self.user_text = user_text
        self.reply = ""
        self.plan = None
        self.tools = []
        self.status = "running"  # running|done|error|stopped
        self.summary = ""
        self.files = []
        self.error = ""
        self.usage = None
        self.duration_ms = None

    def apply(self, event):
        kind = event.get("type")
        if kind == "token":
            # Only answer/react text is user-facing reply; intent-stage
            # tokens are internal JSON-ish judgment, never shown.
            if event.get("stage") in ("answer", "react"):
                self.reply += event.get("delta") or ""
        elif kind == "plan":
            self.plan = event.get("plan") or self.plan
        elif kind == "tool":
            self.tools.append({
                "tool": event.get("tool") or "?",
                "ok": bool(event.get("ok", True)),
            })
        elif kind == "usage":
            self.usage = event.get("usage") or self.usage
        elif kind in ("terminate", "stopped"):
            result = event.get("result") or {}
            self.status = "done" if kind == "terminate" else "stopped"
            self.summary = result.get("summary") or ""
            self.files = result.get("files") or []
            self.plan = result.get("plan") or self.plan
            self.usage = result.get("usage") or self.usage
            self.duration_ms = event.get("duration_ms")
        elif kind == "error":
            self.status = "error"
            self.error = event.get("detail") or event.get("error") or "未知错误"
            self.usage = event.get("usage") or self.usage
            self.duration_ms = event.get("duration_ms")

    def apply_all(self, events):
        for event in events:
            self.apply(event)

    # -- rendering -------------------------------------------------
    def _detail_text(self):
        parts = []
        plan_lines = _plan_lines(self.plan)
        if plan_lines:
            parts.append("**Plan**\n" + "\n".join(plan_lines))
        if self.tools:
            tool_lines = [
                "{} {}".format("✅" if t["ok"] else "❌", t["tool"])
                for t in self.tools]
            parts.append("**工具调用 ×{}**\n{}".format(
                len(self.tools), "\n".join(tool_lines)))
        return "\n\n".join(parts)

    def _footer(self):
        bits = []
        if self.duration_ms is not None:
            bits.append("用时 {:.0f}s".format(self.duration_ms / 1000.0))
        usage = self.usage or {}
        total = usage.get("total_tokens") or usage.get("total")
        if total:
            bits.append("Token {}".format(total))
        return " · ".join(bits)

    def render(self):
        """Return a Feishu interactive-card dict (schema 2.0-ish v1)."""
        if self.status == "running":
            title, template = "🤔 思考中…", "blue"
            body = self.reply.strip() or "已收到，正在处理。"
        elif self.status == "error":
            title, template = "❌ 执行失败", "red"
            body = "任务失败了：{}\n\n可以换个说法再发一次。".format(self.error)
        elif self.status == "stopped":
            title, template = "⏹️ 已停止", "grey"
            body = (self.summary or self.reply).strip() or "任务已停止。"
        else:
            title, template = "✅ 完成", "green"
            body = (self.summary or self.reply).strip() or "（无回复内容）"
        elements = [{"tag": "markdown", "content": body}]
        if self.files:
            elements.append({"tag": "markdown", "content":
                             "**生成文件**\n" + "\n".join(
                                 "- `{}`".format(f) for f in self.files)})
        detail = self._detail_text()
        if detail:
            elements.append({
                "tag": "collapsible_panel",
                "expanded": False,
                "header": {"title": {"tag": "plain_text",
                                     "content": "执行细节（Plan / 工具调用）"}},
                "elements": [{"tag": "markdown", "content": detail}],
            })
        footer = self._footer()
        if footer:
            elements.append({"tag": "markdown",
                             "content": "<font color='grey'>{}</font>".format(footer)})
        return {
            "schema": "2.0",
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": title},
                       "template": template},
            "body": {"elements": elements},
        }


# ------------------------------------------------------------- bridge core


class Bridge:
    """Wires Feishu events to agent tasks.

    feishu: object with send_card(chat_id, card) -> message_id and
            update_card(message_id, card).
    agent:  AgentClient-like (start_chat / poll_events).
    """

    def __init__(self, feishu, agent, state_dir, bot_open_id="",
                 poll_interval=1.5, edit_interval=3.0, max_wait=1800,
                 sleep=time.sleep, clock=time.time):
        self.feishu = feishu
        self.agent = agent
        self.conversations = ConversationMap(state_dir)
        self.history = HistoryStore(state_dir)
        self.dedup = Dedup(state_dir)
        self.bot_open_id = bot_open_id
        self.poll_interval = poll_interval
        self.edit_interval = edit_interval
        self.max_wait = max_wait
        self.sleep = sleep
        self.clock = clock

    def handle_event(self, event):
        """Entry point for one Feishu message event.

        Acks fast (thinking card) and runs the task in a thread, so the
        long-connection handler returns immediately. Returns True when
        a task was started.
        """
        parsed = parse_message_event(event, self.bot_open_id)
        if parsed is None:
            return False
        if self.dedup.seen(parsed["message_id"]):
            return False
        self.dedup.mark(parsed["message_id"])
        thread = threading.Thread(
            target=self._run_task, args=(parsed,), daemon=True)
        thread.start()
        return True

    def _run_task(self, parsed):
        agg = CardAggregator(parsed["text"])
        card_message_id = None
        try:
            # Immediate ack card, before the (slow) agent task starts.
            card_message_id = self.feishu.send_card(
                parsed["chat_id"], agg.render())
            conversation_id = self.conversations.conversation_id(
                parsed["chat_id"])
            task_id = self.agent.start_chat(
                conversation_id, parsed["text"],
                history=self.history.get(parsed["chat_id"]))
            self._poll_until_done(task_id, agg, card_message_id)
            if agg.status in ("done", "stopped"):
                self.history.append_turn(
                    parsed["chat_id"], parsed["text"],
                    (agg.summary or agg.reply).strip())
        except Exception as exc:  # never die silently in the thread
            agg.status = "error"
            agg.error = "{}: {}".format(type(exc).__name__, exc)[:300]
            if card_message_id:
                self._safe_update(card_message_id, agg)
            else:
                try:
                    self.feishu.send_card(parsed["chat_id"], agg.render())
                except Exception:
                    pass

    def _poll_until_done(self, task_id, agg, card_message_id):
        after = 0
        deadline = self.clock() + self.max_wait
        last_edit = 0.0
        while True:
            result = self.agent.poll_events(task_id, after)
            events = result.get("events") or []
            if events:
                after = max(after, max(e.get("seq", 0) for e in events))
                agg.apply_all(events)
            status = result.get("status")
            if status in ("done", "error", "stopped"):
                if agg.status == "running":  # terminal event not parsed
                    agg.status = status
                self._safe_update(card_message_id, agg)
                return
            now = self.clock()
            if now >= deadline:
                agg.status = "error"
                agg.error = "任务超时（超过 {} 分钟未完成）".format(
                    int(self.max_wait // 60))
                self._safe_update(card_message_id, agg)
                return
            # Throttle card edits: Feishu rate-limits message updates.
            if events and now - last_edit >= self.edit_interval:
                self._safe_update(card_message_id, agg)
                last_edit = now
            self.sleep(self.poll_interval)

    def _safe_update(self, message_id, agg):
        if not message_id:
            return
        try:
            self.feishu.update_card(message_id, agg.render())
        except Exception:
            pass  # a failed edit must not kill polling; final edit retries


# ---------------------------------------------------------- Feishu client


class FeishuClient:
    """lark-oapi backed card sender; SDK handles tenant token refresh."""

    def __init__(self, app_id, app_secret):
        import lark_oapi as lark
        self._lark = lark
        self.client = lark.Client.builder() \
            .app_id(app_id).app_secret(app_secret).build()

    def send_card(self, chat_id, card):
        from lark_oapi.api.im.v1 import (CreateMessageRequest,
                                          CreateMessageRequestBody)
        request = CreateMessageRequest.builder() \
            .receive_id_type("chat_id") \
            .request_body(CreateMessageRequestBody.builder()
                          .receive_id(chat_id)
                          .msg_type("interactive")
                          .content(json.dumps(card, ensure_ascii=False))
                          .build()) \
            .build()
        response = self.client.im.v1.message.create(request)
        if not response.success():
            raise RuntimeError("feishu send failed: {} {}".format(
                response.code, response.msg))
        return response.data.message_id

    def update_card(self, message_id, card):
        from lark_oapi.api.im.v1 import (PatchMessageRequest,
                                          PatchMessageRequestBody)
        request = PatchMessageRequest.builder() \
            .message_id(message_id) \
            .request_body(PatchMessageRequestBody.builder()
                          .content(json.dumps(card, ensure_ascii=False))
                          .build()) \
            .build()
        response = self.client.im.v1.message.patch(request)
        if not response.success():
            raise RuntimeError("feishu patch failed: {} {}".format(
                response.code, response.msg))


def _event_to_dict(data):
    """SDK event object -> plain dict matching parse_message_event."""
    event = data.event
    message = event.message
    mentions = []
    for m in (message.mentions or []):
        mentions.append({
            "key": m.key, "name": m.name,
            "id": {"open_id": m.id.open_id if m.id else ""},
        })
    sender_id = event.sender.sender_id if event.sender else None
    return {
        "message": {
            "chat_id": message.chat_id,
            "message_id": message.message_id,
            "chat_type": message.chat_type,
            "message_type": message.message_type,
            "content": message.content,
            "mentions": mentions,
        },
        "sender": {"sender_id": {
            "open_id": sender_id.open_id if sender_id else ""}},
    }


def main():
    app_id = os.environ.get("FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("FEISHU_APP_SECRET", "").strip()
    if not app_id or not app_secret or app_id.startswith("PLACEHOLDER"):
        # Credential-less deployment must wait gracefully, not crash-loop.
        print("feishu bridge: FEISHU_APP_ID/FEISHU_APP_SECRET not set; "
              "waiting. Fill /etc/my-agent-feishu.env and restart.",
              flush=True)
        while True:
            time.sleep(3600)

    agent = AgentClient(
        os.environ.get("AGENT_BACKEND_URL", "http://127.0.0.1:8767"),
        os.environ.get("AGENT_TOKEN", ""),
        model={
            "endpoint": os.environ.get("MODEL_ENDPOINT",
                                       "https://api.deepseek.com"),
            "model": os.environ.get("MODEL_NAME", "deepseek-flash"),
            "api_key": os.environ.get("MODEL_API_KEY", ""),
        })
    bridge = Bridge(
        FeishuClient(app_id, app_secret), agent,
        os.environ.get("BRIDGE_STATE_DIR", "./state"),
        bot_open_id=os.environ.get("FEISHU_BOT_OPEN_ID", ""))

    import lark_oapi as lark

    def on_message(data):
        try:
            bridge.handle_event(_event_to_dict(data))
        except Exception as exc:
            print("feishu bridge: event error: {}".format(exc), flush=True)

    handler = lark.EventDispatcherHandler.builder("", "") \
        .register_p2_im_message_receive_v1(on_message).build()
    ws_client = lark.ws.Client(app_id, app_secret,
                               event_handler=handler,
                               log_level=lark.LogLevel.INFO)
    print("feishu bridge: long connection starting", flush=True)
    ws_client.start()  # blocks; SDK auto-reconnects


if __name__ == "__main__":
    main()
