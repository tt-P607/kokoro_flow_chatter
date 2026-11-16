"""KFC 初始化历史与日记整理所需的聊天记录渲染。"""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

from src.app.plugin_system.types import LLMPayload, ROLE, Text

if TYPE_CHECKING:
    from src.app.plugin_system.types import ChatStream, Message

_BOT_ACTION_MESSAGE_PREFIX = "action_kfc_reply"
"""KFC 自身发出的消息 ID 前缀，用于在 ``sender_id`` 缺失时识别 bot 消息。"""

_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _resolve_partner_name(chat_stream: ChatStream) -> str:
    """解析当前私聊对象的展示名。

    ``ChatStream.stream_name`` 在私聊场景下即为对方昵称；未设置时回退
    为中性称呼，避免提示词里出现空字符串。
    """
    return chat_stream.stream_name or "对方"


def _format_timestamp(timestamp: float) -> str | None:
    """格式化时间戳；越界或非法时返回 ``None``。"""
    try:
        return datetime.datetime.fromtimestamp(timestamp).strftime(_TIME_FORMAT)
    except (OSError, ValueError, OverflowError):
        return None


def build_history_summary_payload(
    chat_stream: ChatStream,
    history_summary: str,
) -> LLMPayload | None:
    """把近期记忆摘要渲染为 payload；摘要为空时返回 ``None``。"""
    summary = history_summary.strip()
    if not summary:
        return None
    return LLMPayload(
        ROLE.SYSTEM,
        Text(f"【你对{_resolve_partner_name(chat_stream)}的近期记忆】\n{summary}"),
    )


def build_current_time_payload(
    now: datetime.datetime | None = None,
) -> LLMPayload:
    """渲染当前时间 payload，作为无历史时的兜底上下文。"""
    current = now or datetime.datetime.now()
    return LLMPayload(
        ROLE.USER,
        Text(f"当前时间：{current.strftime('%Y-%m-%d %H:%M')}"),
    )


def _is_bot_message(message: Message, bot_id: str) -> bool:
    """判断消息是否由 bot 自己发出。"""
    if bot_id and message.sender_id == bot_id:
        return True
    return bool(
        message.message_id
        and message.message_id.startswith(_BOT_ACTION_MESSAGE_PREFIX)
    )


def _collect_message_timeline(
    chat_stream: ChatStream,
    before_ts: float | None,
    since_ts: float | None = None,
) -> list[tuple[float, str]]:
    """把聊天记录收集为 ``(时间戳, 渲染行)`` 序列。"""
    bot_id = chat_stream.bot_id or ""
    timeline: list[tuple[float, str]] = []

    for message in chat_stream.context.history_messages:
        raw_time = message.time
        if not isinstance(raw_time, (int, float)):
            continue
        timestamp = float(raw_time)
        if before_ts is not None and timestamp >= before_ts:
            continue
        if since_ts is not None and timestamp < since_ts:
            continue

        text = (message.processed_plain_text or "").strip()
        if not text:
            continue

        time_str = _format_timestamp(timestamp)
        if time_str is None:
            continue

        if _is_bot_message(message, bot_id):
            timeline.append((timestamp, f"[{time_str}] 你回复：{text}"))
            continue

        sender = message.sender_name or "未知"
        message_id = message.message_id or ""
        id_part = f" [消息id:{message_id}]" if message_id else ""
        timeline.append((timestamp, f"[{time_str}] {sender}{id_part}说：{text}"))

    return timeline


def build_recent_chat_history(
    chat_stream: ChatStream, since_ts: float, before_ts: float
) -> str:
    """以时间顺序渲染框架历史中指定时间窗口内的聊天消息。"""
    timeline = _collect_message_timeline(chat_stream, before_ts, since_ts)
    timeline.sort(key=lambda item: item[0])
    return "\n".join(line for _, line in timeline)
