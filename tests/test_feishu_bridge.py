"""Feishu bridge unit tests: mock Feishu + mock agent backend.

Covers conversation mapping persistence, message dedup, group @-filter,
card aggregation (token/plan/tool/terminate/error), and the full
handle_event -> ack card -> poll -> final card edit flow.
"""
import json
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feishu_bridge"))

from bridge import (Bridge, CardAggregator, ConversationMap, Dedup,
                    parse_message_event)


def make_event(chat_type="p2p", text="你好", mentions=None,
               message_id="om_1", chat_id="oc_1", message_type="text"):
    return {
        "message": {
            "chat_id": chat_id,
            "message_id": message_id,
            "chat_type": chat_type,
            "message_type": message_type,
            "content": json.dumps({"text": text}),
            "mentions": mentions or [],
        },
        "sender": {"sender_id": {"open_id": "ou_user"}},
    }


# ---------------------------------------------------------- mapping/dedup

def test_conversation_map_stable_and_persisted(tmp_path):
    m1 = ConversationMap(str(tmp_path))
    conv = m1.conversation_id("oc_a")
    assert conv.startswith("feishu-")
    assert m1.conversation_id("oc_a") == conv
    assert m1.conversation_id("oc_b") != conv
    # Reloaded from disk: same mapping survives a restart.
    assert ConversationMap(str(tmp_path)).conversation_id("oc_a") == conv


def test_dedup_persisted_and_bounded(tmp_path):
    d = Dedup(str(tmp_path), limit=3)
    assert not d.seen("om_1")
    d.mark("om_1")
    assert d.seen("om_1")
    assert Dedup(str(tmp_path), limit=3).seen("om_1")
    for i in range(2, 6):
        d.mark("om_{}".format(i))
    assert not d.seen("om_1")  # evicted beyond limit
    assert d.seen("om_5")


# ------------------------------------------------------------- @-filter

def test_p2p_always_passes_and_strips_mention_placeholder():
    parsed = parse_message_event(make_event(text="@_user_1 帮我查一下"))
    assert parsed["text"] == "帮我查一下"
    assert parsed["chat_id"] == "oc_1"


def test_group_without_mention_ignored():
    assert parse_message_event(
        make_event(chat_type="group", text="大家好")) is None


def test_group_with_mention_passes():
    mentions = [{"key": "@_user_1", "id": {"open_id": "ou_bot"}}]
    parsed = parse_message_event(make_event(
        chat_type="group", text="@_user_1 干活", mentions=mentions))
    assert parsed["text"] == "干活"


def test_group_mention_of_someone_else_ignored_when_bot_known():
    mentions = [{"key": "@_user_1", "id": {"open_id": "ou_other"}}]
    assert parse_message_event(
        make_event(chat_type="group", mentions=mentions),
        bot_open_id="ou_bot") is None
    mentions[0]["id"]["open_id"] = "ou_bot"
    assert parse_message_event(
        make_event(chat_type="group", mentions=mentions),
        bot_open_id="ou_bot") is not None


def test_non_text_and_empty_ignored():
    assert parse_message_event(make_event(message_type="image")) is None
    assert parse_message_event(make_event(text="  ")) is None
    assert parse_message_event({}) is None
    assert parse_message_event(None) is None


# --------------------------------------------------------- card aggregate

def card_text(card):
    return json.dumps(card, ensure_ascii=False)


def test_aggregator_reply_plan_tools_and_final():
    agg = CardAggregator("做个报表")
    agg.apply_all([
        {"type": "token", "stage": "intent", "delta": "内部判断不展示"},
        {"type": "token", "stage": "answer", "delta": "你"},
        {"type": "token", "stage": "answer", "delta": "好"},
        {"type": "plan", "plan": {"steps": [
            {"content": "收集数据", "status": "done"},
            {"content": "画图", "status": "doing"}]}},
        {"type": "tool", "tool": "exec_command", "ok": True},
        {"type": "tool", "tool": "web_search", "ok": False},
    ])
    running = card_text(agg.render())
    assert "思考中" in running and "你好" in running
    assert "内部判断不展示" not in running
    assert "收集数据" in running and "工具调用 ×2" in running

    agg.apply({"type": "terminate", "duration_ms": 12000, "result": {
        "summary": "报表做好了", "files": ["shared/report.md"],
        "usage": {"total_tokens": 1234}}})
    done = agg.render()
    text = card_text(done)
    assert done["header"]["template"] == "green"
    assert "报表做好了" in text and "shared/report.md" in text
    assert "用时 12s" in text and "Token 1234" in text
    # Detail section is a collapsed panel.
    panels = [e for e in done["body"]["elements"]
              if e["tag"] == "collapsible_panel"]
    assert panels and panels[0]["expanded"] is False


def test_aggregator_error_card():
    agg = CardAggregator()
    agg.apply({"type": "error", "detail": "model timeout"})
    card = agg.render()
    assert card["header"]["template"] == "red"
    assert "model timeout" in card_text(card)


# ------------------------------------------------------------ full flow

class FakeFeishu:
    def __init__(self):
        self.sent = []     # (chat_id, card)
        self.updated = []  # (message_id, card)
        self._lock = threading.Lock()

    def send_card(self, chat_id, card):
        with self._lock:
            self.sent.append((chat_id, card))
        return "om_card_1"

    def update_card(self, message_id, card):
        with self._lock:
            self.updated.append((message_id, card))


class FakeAgent:
    def __init__(self, pages):
        self.pages = pages  # list of poll responses
        self.started = []

    def start_chat(self, conversation_id, message):
        self.started.append((conversation_id, message))
        return "task-1"

    def poll_events(self, task_id, after=0):
        if self.pages:
            return self.pages.pop(0)
        return {"status": "done", "events": []}


def run_bridge(tmp_path, agent, event):
    feishu = FakeFeishu()
    bridge = Bridge(feishu, agent, str(tmp_path),
                    poll_interval=0, edit_interval=0,
                    sleep=lambda s: None)
    # Run synchronously instead of in the handler thread.
    bridge.handle_event = lambda e: _sync_handle(bridge, e)
    started = bridge.handle_event(event)
    return feishu, bridge, started


def _sync_handle(bridge, event):
    from bridge import parse_message_event as parse
    parsed = parse(event, bridge.bot_open_id)
    if parsed is None or bridge.dedup.seen(parsed["message_id"]):
        return False
    bridge.dedup.mark(parsed["message_id"])
    bridge._run_task(parsed)
    return True


def test_full_flow_ack_poll_final_edit(tmp_path):
    agent = FakeAgent([
        {"status": "running", "events": [
            {"seq": 1, "type": "token", "stage": "answer", "delta": "处理中"}]},
        {"status": "done", "events": [
            {"seq": 2, "type": "terminate", "duration_ms": 3000,
             "result": {"summary": "搞定了", "files": []}}]},
    ])
    feishu, bridge, started = run_bridge(tmp_path, agent, make_event())
    assert started
    # Ack card sent first, then edits; final edit is the result card.
    assert len(feishu.sent) == 1
    assert "思考中" in card_text(feishu.sent[0][1])
    assert feishu.updated
    assert "搞定了" in card_text(feishu.updated[-1][1])
    # chat_id mapped to a stable conversation id.
    conv, message = agent.started[0]
    assert conv.startswith("feishu-") and message == "你好"


def test_duplicate_event_starts_one_task(tmp_path):
    agent = FakeAgent([{"status": "done", "events": [
        {"seq": 1, "type": "terminate", "result": {"summary": "ok"}}]}])
    feishu, bridge, started = run_bridge(tmp_path, agent, make_event())
    assert started and len(agent.started) == 1
    # Same message_id redelivered: ignored.
    assert bridge.handle_event(make_event()) is False
    assert len(agent.started) == 1


def test_agent_failure_becomes_error_card(tmp_path):
    class BoomAgent(FakeAgent):
        def start_chat(self, conversation_id, message):
            raise ConnectionError("backend down")

    feishu, bridge, started = run_bridge(
        tmp_path, BoomAgent([]), make_event())
    assert started
    assert "backend down" in card_text(feishu.updated[-1][1])
    assert feishu.updated[-1][1]["header"]["template"] == "red"


def test_poll_timeout_becomes_error_card(tmp_path):
    agent = FakeAgent([])  # replaced below: never finishes
    agent.poll_events = lambda task_id, after=0: {
        "status": "running", "events": []}
    feishu = FakeFeishu()
    now = [0.0]
    bridge = Bridge(feishu, agent, str(tmp_path), poll_interval=0,
                    edit_interval=0, max_wait=10,
                    sleep=lambda s: now.__setitem__(0, now[0] + 5),
                    clock=lambda: now[0])
    bridge.handle_event = lambda e: _sync_handle(bridge, e)
    assert bridge.handle_event(make_event())
    assert "超时" in card_text(feishu.updated[-1][1])
