"""KFC 上下文快照。

快照源是主链持久 payload——即 ``RequestView`` 回写的 LLM 原始返回（推理
``ReasoningText`` + 正文 ``Text`` + 工具调用
``ToolCall`` + 工具回执 ``ToolResult`` + 媒体），逐 part 一对一转存，
不做二次格式化，恢复后即模型当时的真实输出。

捕获只在**回合闭合点**（主循环走 ``Wait``/``Stop`` 收口、无待消化工具
结果）进行，此刻主链必然闭合——所有 ``tool_calls`` 都有配对
``TOOL_RESULT``，链尾不可能悬挂，因此恢复后的链在结构上不会触发
框架的 ``LLMContextError``。反序列化后仍显式自检，失败返回 ``None``，
由调用方按“无历史、新会话”处理，绝不注入非法链。
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.types import (
    LLMPayload,
    LLMUsable,
    ROLE,
    Text,
    ToolCall,
    ToolResult,
)
from src.kernel.llm.context_structure import validate_payload_sequence
from src.kernel.llm.payload import File, ReasoningText

logger = get_logger("kfc_snapshot")

#: 完整快照可包含的稳定前缀角色。
_PREFIX_ROLES = {ROLE.SYSTEM, ROLE.TOOL}

#: 媒体类型的类名集合；这些类型的 value 为 base64 字符串，应完整入快照。
_MEDIA_TYPES = {"Image", "Audio", "Video", "File"}

DYNAMIC_BACKGROUND_MARKER = "【动态背景】"
"""旧版本背景标题，仅用于兼容恢复。"""

_LEGACY_NARRATIVE_HEADER = "以下为融合了聊天记录与你内心活动的时间线：\n"


@dataclass
class _SnapshotTool:
    """以快照中的声明实现公开的工具 schema 协议。"""

    schema: dict[str, Any]

    def to_schema(self) -> dict[str, Any]:
        """返回捕获时工具声明的独立副本。"""
        return deepcopy(self.schema)


def serialize_payloads(payloads: list[Any]) -> list[dict[str, Any]]:
    """把主链 payload 列表序列化为快照条目。

    包含 SYSTEM / TOOL 稳定前缀，普通文本与提醒逐 part 原样转存；
    ``Text.transient`` 仅服务本轮发送，不进入快照，保持其余角色与顺序。

    Args:
        payloads: 主链 ``response.payloads``。

    Returns:
        list[dict]: 序列化后的快照条目，形如
        ``{"role": "user|assistant|tool_result", "content": [...]}``。
    """
    entries: list[dict[str, Any]] = []
    for payload in payloads or []:
        role = getattr(payload, "role", None)
        content = getattr(payload, "content", None)
        if not isinstance(content, list):
            content = [content] if content is not None else []

        parts: list[dict[str, Any]] = []
        for part in content:
            serialized = _serialize_part(part)
            if serialized is not None:
                parts.append(serialized)
        if not parts:
            continue
        entries.append(
            {
                "role": getattr(role, "value", str(role or "")),
                "content": parts,
            }
        )
    return entries


def deserialize_snapshot(
    entries: list[dict[str, Any]] | None,
) -> list[LLMPayload] | None:
    """把快照条目反序列化为 LLM payload 列表。

    先丢弃头部非 USER 与尾部悬挂工具段，再按框架同规则自检；校验
    失败或结果为空时返回 ``None``，由调用方按无历史处理。

    Args:
        entries: 快照条目。

    Returns:
        list[LLMPayload] | None: 合法 payload 列表；不可用返回 ``None``。
    """
    if not entries:
        return None

    entries = _deduplicate_legacy_background(entries)
    while entries and entries[0].get("role") not in {
        ROLE.USER.value, *(role.value for role in _PREFIX_ROLES),
    }:
        entries.pop(0)
    entries = _drop_unpaired_tail(entries)
    if not entries:
        return None

    payloads: list[LLMPayload] = []
    for entry in entries:
        payload = _deserialize_entry(entry)
        if payload is not None:
            payloads.append(payload)
    if not payloads:
        return None

    try:
        validate_payload_sequence(payloads, allow_incomplete_tail=True)
    except Exception as error:  # noqa: BLE001 - 统一按不可用处理并回退
        logger.warning(f"快照反序列化后校验失败，回退历史链: {error}")
        return None
    return payloads


def capture_snapshot(payloads: list[Any]) -> list[dict[str, Any]] | None:
    """从主链无损捕获快照；无有效对话内容时返回 ``None``。

    Args:
        payloads: 主链 ``response.payloads``。

    Returns:
        list[dict] | None: 快照条目；无可捕获内容返回 ``None``。
    """
    entries = serialize_payloads(payloads)
    if not entries:
        return None
    return entries


# ── 内部实现 ──────────────────────────────────────────────


def _serialize_part(part: Any) -> dict[str, Any] | None:
    """把单个 content part 序列化为字典；不可识别时返回 ``None``。"""
    type_name = type(part).__name__
    if isinstance(part, Text):
        if part.transient:
            return None
        return {"type": "text", "text": part.text}
    if isinstance(part, ReasoningText):
        item: dict[str, Any] = {"type": "reasoning", "text": part.text}
        if part.signature:
            item["signature"] = part.signature
        if part.redacted_data:
            item["redacted_data"] = part.redacted_data
        return item
    if isinstance(part, ToolCall):
        return {
            "type": "tool_call",
            "id": part.id,
            "name": part.name,
            "args": deepcopy(part.args),
        }
    if isinstance(part, ToolResult):
        return {
            "type": "tool_result",
            "value": deepcopy(part.value),
            "call_id": part.call_id,
            "name": part.name,
            "attachments": [_serialize_part(item) for item in part.attachments],
        }
    if type_name in _MEDIA_TYPES:
        item: dict[str, Any] = {
            "type": type_name.lower(),
            "data": _safe_text(getattr(part, "value", "") or ""),
        }
        mime_type = getattr(part, "mime_type", None)
        if mime_type:
            item["mime_type"] = str(mime_type)
        audio_format = getattr(part, "format", None)
        if type_name == "Audio" and audio_format:
            item["format"] = str(audio_format)
        return item
    if isinstance(part, LLMUsable):
        return {"type": "tool_schema", "schema": deepcopy(part.to_schema())}
    rendered = _render_unknown_part(part)
    if rendered:
        return {"type": "text", "text": rendered}
    return None


def _deserialize_entry(entry: dict[str, Any]) -> LLMPayload | None:
    """把单条快照条目还原为 LLMPayload。"""
    role_name = str(entry.get("role", "") or "")
    try:
        role = ROLE(role_name)
    except ValueError:
        return None
    content: list[Any] = []
    for part in entry.get("content", []) or []:
        if not isinstance(part, dict):
            continue
        part_type = str(part.get("type", "") or "")
        if part_type == "text":
            text = str(part.get("text", "") or "")
            content.append(Text(text))
        elif part_type == "reasoning":
            text = str(part.get("text", "") or "")
            if text or part.get("redacted_data"):
                content.append(
                    ReasoningText(
                        text,
                        signature=part.get("signature") or None,
                        redacted_data=part.get("redacted_data") or None,
                    )
                )
        elif part_type == "tool_call":
            content.append(
                ToolCall(
                    id=str(part.get("id", "") or ""),
                    name=str(part.get("name", "") or ""),
                    args=part.get("args", {})
                    if isinstance(part.get("args"), dict)
                    else str(part.get("args", "") or ""),
                )
            )
        elif part_type == "tool_result":
            attachments = _deserialize_entry({
                "role": ROLE.USER.value, "content": part.get("attachments", []),
            })
            content.append(
                ToolResult(
                    value=deepcopy(part.get("value", "")),
                    call_id=str(part.get("call_id", "") or "") or None,
                    name=str(part.get("name", "") or "") or None,
                    attachments=cast(tuple[File, ...], tuple(attachments.content)) if attachments else (),
                )
            )
        elif part_type == "tool_schema":
            content.append(_SnapshotTool(deepcopy(part["schema"])))
        elif part_type in ("image", "audio", "video", "file"):
            media = _deserialize_media(part_type, part)
            if media is not None:
                content.append(media)

    if not content:
        return None
    return LLMPayload(role, content)


def _drop_unpaired_tail(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从尾部丢弃未闭合的 assistant(tool_calls) 段及其后内容。

    维护一个"安全点"：每当所有已声明的 tool_call 都被配对 tool_result
    闭合时，记录当前已处理长度；若结尾仍存在未配对 tool_call，回退到
    最近安全点，丢弃整个未闭合段。
    """
    pending_ids: set[str] = set()
    safe_len = 0
    cleaned: list[dict[str, Any]] = []
    for entry in entries:
        role = str(entry.get("role", "") or "")
        content = entry.get("content", []) or []

        if role == ROLE.USER.value:
            # 新 user 到来时若仍有未配对 tool_call，回退到最近安全点
            if pending_ids:
                del cleaned[safe_len:]
                pending_ids.clear()
            cleaned.append(entry)
            if not pending_ids:
                safe_len = len(cleaned)
        elif role == ROLE.ASSISTANT.value:
            for part in content:
                if isinstance(part, dict) and part.get("type") == "tool_call":
                    call_id = str(part.get("id", "") or "")
                    if call_id:
                        pending_ids.add(call_id)
            cleaned.append(entry)
        elif role == ROLE.TOOL_RESULT.value:
            for part in content:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    call_id = str(part.get("call_id", "") or "")
                    if call_id in pending_ids:
                        pending_ids.discard(call_id)
            cleaned.append(entry)
            if not pending_ids:
                safe_len = len(cleaned)
        else:
            cleaned.append(entry)
            if not pending_ids:
                safe_len = len(cleaned)

    if pending_ids:
        del cleaned[safe_len:]
    return cleaned


def _deduplicate_legacy_background(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """仅移除旧生成器产生的相同背景段，保留其余内容和原始顺序。"""
    seen: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    heading = f"{DYNAMIC_BACKGROUND_MARKER}\n\n"
    for entry in entries:
        if entry.get("role") != ROLE.USER.value:
            cleaned.append(entry)
            continue
        parts: list[dict[str, Any]] = []
        for part in entry.get("content", []):
            text = part.get("text", "") if isinstance(part, dict) else ""
            generated = False
            if isinstance(text, str) and text.startswith(heading):
                body = text[len(heading):].rsplit("\n\n---\n\n", 1)[-1]
                if body.startswith(_LEGACY_NARRATIVE_HEADER):
                    lines = body[len(_LEGACY_NARRATIVE_HEADER):].splitlines()
                    generated = bool(lines) and all(
                        re.match(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] .+", line)
                        for line in lines
                    )
                else:
                    generated = re.fullmatch(r"当前时间：\d{4}-\d{2}-\d{2} \d{2}:\d{2}", body) is not None
            if generated:
                if text in seen:
                    continue
                seen.add(text)
            parts.append(part)
        if parts:
            cleaned.append({**entry, "content": parts})
    return cleaned


def _deserialize_media(part_type: str, part: dict[str, Any]) -> Any | None:
    """把快照媒体条目还原为框架媒体对象。"""
    from src.kernel.llm import Audio, Image, Video
    from src.kernel.llm.payload.content import File

    data = str(part.get("data", "") or "")
    if not data:
        return None
    mime_type = part.get("mime_type")
    try:
        if part_type == "image":
            return Image(data)
        if part_type == "audio":
            return Audio(data, format=str(part.get("format") or "wav"))
        if part_type == "video":
            return Video(data, mime_type=str(mime_type or "video/mp4"))
        return File(data)
    except Exception:  # noqa: BLE001
        return None


def _render_unknown_part(part: Any) -> str:
    """渲染无法识别的 content 类型。"""
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        try:
            return json.dumps(part, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            return _safe_text(part)
    return _safe_text(part)


def _safe_text(value: Any) -> str:
    """把任意值安全转换为字符串。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception:  # noqa: BLE001
        return ""
