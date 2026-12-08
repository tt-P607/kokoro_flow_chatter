"""使用主对话模型把上下文快照整理为第一人称接续日记。"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.app.plugin_system.api.llm_api import create_llm_request
from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.types import LLMPayload, ROLE, Text

from .context.renderer import build_diary_system_prompt
from .context_budget import KFCContextManager, context_budget, payload_tokens
from .framework_compat import is_llm_configuration_error

if TYPE_CHECKING:
    from src.app.plugin_system.types import ChatStream

logger = get_logger("kfc_diary_compressor")
_MAX_ATTEMPTS = 3
DIARY_CONTEXT_MARKER = "[KFC 接续日记]"


class SummaryConfigurationError(RuntimeError):
    """新消息不能恢复的认证或配置错误。"""


@dataclass(slots=True)
class SnapshotSummary:
    """生成的接续日记与未纳入本次整理的原始记录。"""

    diary: str
    retained_segments: list[list[dict[str, Any]]]


def _render_segment(entries: list[dict[str, Any]]) -> str:
    """按角色和内容顺序呈现记录，保留思考、工具参数及执行结果。"""
    lines: list[str] = []
    for entry in entries:
        if entry["role"] in {ROLE.SYSTEM.value, ROLE.TOOL.value}:
            continue
        parts: list[str] = []
        for part in entry["content"]:
            kind = part["type"]
            if kind == "text":
                if not part["text"].startswith(DIARY_CONTEXT_MARKER):
                    parts.append(part["text"])
            elif kind == "reasoning":
                parts.append(f"[当时的思考] {part['text']}")
            elif kind == "tool_call":
                parts.append(f"调用 {part['name']} ({part['id']})：{json.dumps(part['args'], ensure_ascii=False)}")
            elif kind == "tool_result":
                parts.append(f"工具结果 ({part['call_id']})：{json.dumps(part['value'], ensure_ascii=False)}")
                parts.extend(f"[{item['type']} 附件]" for item in part.get("attachments", []))
            else:
                parts.append(f"[{kind} 媒体]")
        if parts:
            lines.append(f"{entry['role']}：{' '.join(parts)}")
    return "\n".join(lines)


async def summarize_snapshot(
    chat_stream: ChatStream,
    model_set: Any,
    previous_diary: str,
    entries: list[dict[str, Any]],
    cutoff: int,
    sealed_segments: list[list[dict[str, Any]]],
) -> SnapshotSummary | None:
    """按预算整理最新的已完成记录，对同一批材料最多尝试三次。"""
    system_prompt = await build_diary_system_prompt(chat_stream)
    segments = [segment for segment in [*sealed_segments, entries[:cutoff]] if segment]
    rendered_segments = [_render_segment(segment) for segment in segments]
    source = "\n\n".join(filter(None, rendered_segments))
    recent = _render_segment(entries[cutoff:])
    timestamp = datetime.datetime.now()
    instruction = (
        "现在开始压缩上下文。请以第一人称‘我’，把已有日记与将移出的记录"
        "续接整理成一份更短的完整日记，仅输出正文，不调用工具、不向聊天对象发言。"
        "近期语境只用于理解前文，不将尚未完成的事情写成已经发生。"
        "保留重要事件、明确日期、关键原话、关系变化、约定和待完成事项；"
        "较早的次要细节可以自然淡化。区分对方原话、自己的思考和推测，"
        "工具计划不等于执行成功，以实际回执为准，不编造未读取的图片或音频内容。"
    )
    def build_payloads(source_text: str) -> list[LLMPayload]:
        """只改变待整理记录，固定日记、近期语境和提示词。"""
        material = (
            f"当前时间：{timestamp:%Y-%m-%d %H:%M}\n\n"
            f"已有日记：\n{previous_diary or '（暂无）'}\n\n"
            f"将移出上下文的已完成记录：\n{source_text}\n\n"
            f"保留在上下文中的近期语境：\n{recent}"
        )
        return [
            LLMPayload(ROLE.SYSTEM, Text(system_prompt)),
            LLMPayload(ROLE.USER, Text(material)),
            LLMPayload(ROLE.USER, Text(instruction)),
        ]

    if not source:
        return None
    payloads = build_payloads(source)
    budget = context_budget(model_set)
    retained_segments: list[list[dict[str, Any]]] = []
    if payload_tokens(payloads, model_set) > budget:
        boundaries = [
            (segment_index, entry_index)
            for segment_index, segment in enumerate(segments)
            for entry_index, entry in enumerate(segment)
            if entry_index == 0 or entry["role"] == ROLE.USER.value
        ]
        lower, upper = 1, len(boundaries)
        while lower < upper:
            middle = (lower + upper) // 2
            segment_index, entry_index = boundaries[middle]
            candidate_source = "\n\n".join(filter(None, [
                _render_segment(segments[segment_index][entry_index:]),
                *rendered_segments[segment_index + 1:],
            ]))
            candidate = build_payloads(candidate_source)
            if payload_tokens(candidate, model_set) > budget:
                lower = middle + 1
            else:
                upper = middle
                source, payloads = candidate_source, candidate
        if lower == len(boundaries) or not source:
            logger.warning("主模型预算内无法容纳待整理的完整回合，保留原始记录")
            return None
        segment_index, entry_index = boundaries[lower]
        retained_segments = segments[:segment_index]
        if entry_index:
            retained_segments.append(segments[segment_index][:entry_index])
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            request = create_llm_request(
                model_set, "kfc_context_summary", context_manager=KFCContextManager(),
            )
            request.payloads = list(payloads)
            result = await request.send(stream=False)
            diary = (await result or "").strip()
            if not diary or len(diary) >= len(previous_diary) + len(source):
                raise ValueError("日记为空或没有压缩待移出的记录")
            return SnapshotSummary(diary, retained_segments)
        except Exception as error:
            if is_llm_configuration_error(error):
                raise SummaryConfigurationError(type(error).__name__) from error
            logger.warning(f"快照整理失败 ({attempt}/{_MAX_ATTEMPTS})：{type(error).__name__}")
    return None