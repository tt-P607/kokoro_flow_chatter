"""KFC 调试日志格式化。

把 LLM 请求的 payload 列表渲染成可读面板，以及输出 KFC 心流决策面板。
仅用于排查问题与运行观测，不参与任何业务判定。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.markup import escape as escape_markup

from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.types import Image, ROLE, Text, ToolCall

from ..execution.decision_executor import parse_content_segments
from ..models import (
    DO_NOTHING,
    KFC_REPLY,
    KFC_VOICE_REPLY,
    PASS_AND_WAIT,
    ToolCallResult,
)
from ..protocol.tool_call_adapter import extract_call_args, normalize_call_name

if TYPE_CHECKING:
    from ..config import KFCConfig

_COLOR_BORDER = "#D988A6"
_COLOR_TITLE = "bold #F5C2E7"
_COLOR_HEART = "bold #F5C2E7"
_COLOR_HEART_VAL = "#F5C2E7"
_COLOR_THINK = "bold #7DCFFF"
_COLOR_THINK_VAL = "#7DCFFF"
_COLOR_HEADER = "bold #C0CAF5"
_COLOR_REPLY = "bold #9ECE6A"
_COLOR_WAIT = "bold #E0AF68"
_COLOR_TOOL = "bold #7AA2F7"
_COLOR_MUTED = "#7F849C"
_COLOR_ARGS = "#9399B2"
_COLOR_WARN = "#E0AF68"

logger = get_logger("kfc_debug", display="KFC·心流", color="#F5C2E7")

_EMPTY_PROMPT_TEXT = "（无 payload）"
_EMPTY_PAYLOAD_TEXT = "（空）"
_EMPTY_FIELD_TEXT = "（无）"

_PANEL_BORDER_STYLE = _COLOR_BORDER
_PANEL_TITLE_PREFIX = "KFC 心流决策"

_IMAGE_PREVIEW_LIMIT = 40
_TOOL_ARGS_PREVIEW_LIMIT = 200
_TOOL_ARG_VALUE_LIMIT = 120
_RAW_ITEM_PREVIEW_LIMIT = 300
_DEBUG_TEXT_PREVIEW_LIMIT = 120

_SCHEDULE_PROACTIVE_NAME = "schedule_proactive"
_MEMO_ACTION_NAMES: frozenset[str] = frozenset({"kfc_memo", "kfc_memo_delete"})
_KFC_CONTROL_NAMES: frozenset[str] = frozenset(
    {KFC_REPLY, KFC_VOICE_REPLY, DO_NOTHING, PASS_AND_WAIT}
)
_KFC_METADATA_FIELDS: frozenset[str] = frozenset(
    {"thought", "expected_reaction", "max_wait_seconds", "mood"}
)


@dataclass(slots=True, frozen=True)
class _NormalizedCallView:
    """供决策面板只读渲染的归一化调用视图。"""

    raw_name: str
    normalized_name: str
    args: dict[str, Any]

    @property
    def is_kfc_control(self) -> bool:
        """是否为 KFC 自有控制动作。"""
        return self.normalized_name in _KFC_CONTROL_NAMES


@dataclass(slots=True, frozen=True)
class _ControlMetadata:
    """从控制动作提取的心理活动与等待元数据。"""

    has_control: bool = False
    thought: str = ""
    mood: str = ""
    expected_reaction: str = ""
    max_wait_seconds: float = 0.0


def _dump_args(args: Any, limit: int) -> str:
    """把工具参数序列化为受限长度的字符串。"""
    try:
        text = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(args)
    return text if len(text) <= limit else text[:limit] + "..."


def _extract_payload_parts(payload: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """从单个 payload 提取展示文本与工具 schema。

    Returns:
        tuple: ``(文本片段列表, 工具 schema 列表)``。
    """
    content = payload.content
    if not isinstance(content, list):
        content = [content]

    text_parts: list[str] = []
    tool_schemas: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, Text):
            text_parts.append(item.text)
        elif isinstance(item, Image):
            text_parts.append(f"[图片: {str(item.value)[:_IMAGE_PREVIEW_LIMIT]}...]")
        elif isinstance(item, ToolCall):
            args_text = _dump_args(item.args, _TOOL_ARGS_PREVIEW_LIMIT)
            text_parts.append(f"ToolCall(name={item.name!r}, args={args_text})")
        elif hasattr(item, "to_schema"):
            tool_schemas.append(item.to_schema())
        elif hasattr(item, "to_text"):
            text_parts.append(item.to_text())
        else:
            raw = str(item)
            if len(raw) > _RAW_ITEM_PREVIEW_LIMIT:
                raw = raw[:_RAW_ITEM_PREVIEW_LIMIT] + "..."
            text_parts.append(raw)
    return text_parts, tool_schemas


def _format_tools_section(tool_schemas: list[dict[str, Any]]) -> str:
    """渲染工具列表段落。"""
    lines = [
        "── TOOLS (API 参数，不进入消息流) ──",
        f"[共 {len(tool_schemas)} 个工具]",
        "",
    ]
    for index, schema in enumerate(tool_schemas, start=1):
        func_info = schema.get("function", schema)
        lines.append(f"{index}. {func_info.get('name', 'unknown')}")
        lines.append(f"   描述: {func_info.get('description', '（无描述）')}")

        parameters = func_info.get("parameters", {})
        properties = (
            parameters.get("properties", {}) if isinstance(parameters, dict) else {}
        )
        if properties:
            required = parameters.get("required", [])
            lines.append("   参数:")
            for param_name, param_info in properties.items():
                requirement = "必需" if param_name in required else "可选"
                lines.append(
                    f"     - {param_name} ({param_info.get('type', 'unknown')}) "
                    f"[{requirement}]: {param_info.get('description', '')}"
                )
        lines.append("")
    return "\n".join(lines).rstrip()


def format_prompt_for_log(response: Any) -> str:
    """把请求 payload 渲染成可读的提示词面板。

    Args:
        response: LLM 请求或响应对象。

    Returns:
        str: 渲染后的提示词文本。
    """
    payloads = response.payloads
    if not payloads:
        return _EMPTY_PROMPT_TEXT

    system_parts: list[str] = []
    convo_parts: list[str] = []
    all_tool_schemas: list[dict[str, Any]] = []

    for payload in payloads:
        role = payload.role
        text_parts, tool_schemas = _extract_payload_parts(payload)

        # TOOL role 对应 API 的 tools 参数，不进入消息流
        if role == ROLE.TOOL:
            all_tool_schemas.extend(tool_schemas)
            continue

        role_name = str(role.value).upper()
        text = "\n".join(text_parts) if text_parts else _EMPTY_PAYLOAD_TEXT
        line = f"── {role_name} ──\n{text}"
        if role == ROLE.SYSTEM:
            system_parts.append(line)
        else:
            convo_parts.append(line)

    sections: list[str] = list(system_parts)
    if all_tool_schemas:
        sections.append(_format_tools_section(all_tool_schemas))
    sections.extend(convo_parts)
    return "\n\n".join(sections) if sections else _EMPTY_PROMPT_TEXT


def _resolve_stream_name(chat_stream: Any) -> str:
    """解析用于决策面板展示的聊天流名称。

    Args:
        chat_stream: 当前聊天流对象或测试替身。

    Returns:
        str: 聊天流可读名称；缺失时回退到短 stream_id 或默认占位文案。
    """
    if chat_stream is None:
        return "未知聊天流"
    # chat_stream 为动态对象，测试替身可能未定义 stream_name
    stream_name = str(getattr(chat_stream, "stream_name", "") or "").strip()
    if stream_name:
        return stream_name
    # 同上，测试替身可能省略或置空 stream_id
    stream_id = str(getattr(chat_stream, "stream_id", "") or "").strip()
    if stream_id:
        return stream_id[:8]
    return "未知聊天流"


def _normalize_call_views(call_list: list[Any]) -> list[_NormalizedCallView]:
    """把原始 tool call 列表转为无副作用的只读视图列表。"""
    views: list[_NormalizedCallView] = []
    for call in call_list:
        # 调用对象可能是框架 ToolCall 或轻量测试替身
        raw_name = str(getattr(call, "name", "") or "")
        raw_args = getattr(call, "args", None)
        views.append(
            _NormalizedCallView(
                raw_name=raw_name,
                normalized_name=normalize_call_name(raw_name),
                args=extract_call_args(raw_args),
            )
        )
    return views


def _extract_control_metadata(calls: list[_NormalizedCallView]) -> _ControlMetadata:
    """从首个 KFC 控制动作提取内心想法、心情、预期反应与等待时长。"""
    for call in calls:
        if not call.is_kfc_control:
            continue
        args = call.args
        raw_wait = args.get("max_wait_seconds", 0.0)
        try:
            wait_seconds = float(raw_wait)
        except (TypeError, ValueError):
            wait_seconds = 0.0
        return _ControlMetadata(
            has_control=True,
            thought=str(args.get("thought", "") or "").strip(),
            mood=str(args.get("mood", "") or "").strip(),
            expected_reaction=str(args.get("expected_reaction", "") or "").strip(),
            max_wait_seconds=max(0.0, wait_seconds),
        )
    return _ControlMetadata()


def _format_wait_text(wait_seconds: float) -> str:
    """把等待秒数格式化为简洁展示文本。"""
    if wait_seconds <= 0:
        return "不等待"
    if wait_seconds.is_integer():
        return f"{int(wait_seconds)}s"
    return f"{wait_seconds:.1f}s"


def _format_arg_value(value: Any, limit: int = _TOOL_ARG_VALUE_LIMIT) -> str:
    """把单个工具参数值规整为单行受限长度文本。"""
    if isinstance(value, str):
        text = " ".join(value.split())
    else:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def _format_tool_args(
    args: dict[str, Any],
    *,
    exclude: frozenset[str] = frozenset({"reason"}),
) -> str:
    """把工具参数字典格式化为简洁的 ``key: value`` 串。"""
    items: list[str] = []
    for key, value in args.items():
        if key in exclude:
            continue
        items.append(f"{key}: {_format_arg_value(value)}")
    return ", ".join(items)


def _format_indented_lines(text: str, indent: str = "     ") -> list[str]:
    """把可能包含换行的正文转义并统一缩进。"""
    lines = text.splitlines() or [""]
    return [f"{indent}{escape_markup(line)}" for line in lines]


def _format_reply_lines(raw_name: str, args: dict[str, Any]) -> list[str]:
    """渲染文本回复动作（``kfc_reply``）。"""
    detail_parts = [raw_name]
    reply_to = str(args.get("reply_to", "") or "").strip()
    if reply_to:
        detail_parts.append(f"引用 {reply_to}")

    detail = escape_markup(" | ".join(detail_parts))
    lines = [
        f"  [{_COLOR_REPLY}]▸ 回复消息[/{_COLOR_REPLY}] [{_COLOR_MUTED}]({detail})[/{_COLOR_MUTED}]"
    ]

    segments = parse_content_segments(args.get("content", ""))
    if not segments:
        lines.append(f"     [{_COLOR_WARN}]（内容为空）[/{_COLOR_WARN}]")
        return lines

    total = len(segments)
    if total == 1:
        lines.extend(_format_indented_lines(segments[0]))
        return lines

    for index, segment in enumerate(segments, start=1):
        prefix = escape_markup(f"[{index}/{total}]")
        seg_lines = segment.splitlines() or [""]
        lines.append(
            f"     [{_COLOR_MUTED}]{prefix}[/{_COLOR_MUTED}] {escape_markup(seg_lines[0])}"
        )
        for extra_line in seg_lines[1:]:
            lines.append(f"           {escape_markup(extra_line)}")
    return lines


def _format_voice_reply_lines(raw_name: str, args: dict[str, Any]) -> list[str]:
    """渲染通话语音回复动作（``kfc_voice_reply``）。"""
    detail_parts = [raw_name]
    voice_style = str(args.get("voice_style", "") or "").strip()
    if voice_style:
        detail_parts.append(f"风格: {voice_style}")
    for key, value in args.items():
        if key in {"content", "voice_style", "reason"} or key in _KFC_METADATA_FIELDS:
            continue
        detail_parts.append(f"{key}: {_format_arg_value(value, 60)}")

    detail = escape_markup(" | ".join(detail_parts))
    lines = [
        f"  [{_COLOR_REPLY}]▸ 语音回复[/{_COLOR_REPLY}] [{_COLOR_MUTED}]({detail})[/{_COLOR_MUTED}]"
    ]

    segments = parse_content_segments(args.get("content", ""))
    content_text = "\n".join(segments)
    if not content_text:
        lines.append(f"     [{_COLOR_WARN}]（内容为空）[/{_COLOR_WARN}]")
        return lines
    lines.extend(_format_indented_lines(content_text))
    return lines


def _format_schedule_proactive_lines(raw_name: str, args: dict[str, Any]) -> list[str]:
    """渲染主动发起预约动作（``schedule_proactive``）。"""
    safe_name = escape_markup(raw_name)
    raw_delay = args.get("delay_minutes")
    reason = str(args.get("reason", "") or "").strip()

    try:
        delay_minutes = float(raw_delay) if raw_delay is not None else None
    except (TypeError, ValueError):
        delay_minutes = None

    if delay_minutes == 0:
        return [
            f"  [{_COLOR_HEART}]▸ 取消主动预约[/{_COLOR_HEART}] "
            f"[{_COLOR_MUTED}]({safe_name})[/{_COLOR_MUTED}]"
        ]

    if delay_minutes is not None:
        delay_text = f"{delay_minutes:g} 分钟后"
    else:
        formatted = _format_tool_args(args)
        delay_text = formatted or "待定"

    suffix = f"：{escape_markup(reason)}" if reason else ""
    return [
        f"  [{_COLOR_HEART}]▸ 预约主动发起[/{_COLOR_HEART}] "
        f"[{_COLOR_MUTED}]({safe_name})[/{_COLOR_MUTED}] "
        f"{escape_markup(delay_text)}{suffix}"
    ]


def _format_action_lines(call: _NormalizedCallView) -> list[str]:
    """按语义把单个工具调用渲染为决策面板行列表。"""
    normalized = call.normalized_name
    safe_name = escape_markup(call.raw_name or normalized or "unknown")

    if normalized == KFC_REPLY:
        return _format_reply_lines(call.raw_name or KFC_REPLY, call.args)
    if normalized == KFC_VOICE_REPLY:
        return _format_voice_reply_lines(call.raw_name or KFC_VOICE_REPLY, call.args)
    if normalized == DO_NOTHING:
        return [
            f"  [{_COLOR_WAIT}]▸ 选择不回复[/{_COLOR_WAIT}] "
            f"[{_COLOR_MUTED}]({safe_name})[/{_COLOR_MUTED}]"
        ]
    if normalized == PASS_AND_WAIT:
        return [
            f"  [{_COLOR_WAIT}]▸ 登记等待[/{_COLOR_WAIT}] "
            f"[{_COLOR_MUTED}]({safe_name})[/{_COLOR_MUTED}]"
        ]
    if normalized == _SCHEDULE_PROACTIVE_NAME:
        return _format_schedule_proactive_lines(
            call.raw_name or _SCHEDULE_PROACTIVE_NAME,
            call.args,
        )
    if normalized in _MEMO_ACTION_NAMES:
        formatted_args = _format_tool_args(call.args)
        arg_part = (
            f" [{_COLOR_ARGS}]({escape_markup(formatted_args)})[/{_COLOR_ARGS}]"
            if formatted_args
            else ""
        )
        return [f"  [{_COLOR_TOOL}]▸ {safe_name}[/{_COLOR_TOOL}]{arg_part}"]

    formatted_args = _format_tool_args(call.args)
    arg_part = (
        f" [{_COLOR_ARGS}]({escape_markup(formatted_args)})[/{_COLOR_ARGS}]"
        if formatted_args
        else ""
    )
    return [f"  [{_COLOR_TOOL}]▸ {safe_name}[/{_COLOR_TOOL}]{arg_part}"]


def build_kfc_decision_panel(chat_stream: Any, response: Any) -> tuple[str, str]:
    """构造 KFC 心流决策面板的标题与正文。

    对齐 NDFC 决策面板结构（聊天流、模型思考、独白、工具调用），
    同时呈现 KFC 独有的心情、等待节奏、内心想法、预期反应与分段动作视图。

    Args:
        chat_stream: 当前聊天流对象。
        response: 模型响应对象。

    Returns:
        tuple[str, str]: ``(面板标题, Rich 标记正文)``。
    """
    stream_name = _resolve_stream_name(chat_stream)
    safe_stream_name = escape_markup(stream_name)
    title = f"[{_COLOR_TITLE}]{_PANEL_TITLE_PREFIX} · {safe_stream_name}[/{_COLOR_TITLE}]"

    # response 为动态对象，测试替身可能省略 call_list / reasoning_content / message
    raw_calls = getattr(response, "call_list", None) or []
    calls = _normalize_call_views(raw_calls)
    meta = _extract_control_metadata(calls)

    header_parts = [f"[{_COLOR_HEADER}]聊天流：[/{_COLOR_HEADER}]{safe_stream_name}"]
    if meta.mood:
        header_parts.append(
            f"[{_COLOR_HEART}]心情：[/{_COLOR_HEART}]"
            f"[{_COLOR_HEART_VAL}]{escape_markup(meta.mood)}[/{_COLOR_HEART_VAL}]"
        )
    if meta.has_control:
        header_parts.append(
            f"[{_COLOR_THINK}]等待：[/{_COLOR_THINK}]"
            f"[{_COLOR_THINK_VAL}]{escape_markup(_format_wait_text(meta.max_wait_seconds))}[/{_COLOR_THINK_VAL}]"
        )

    sections: list[str] = [f"  [{_COLOR_MUTED}]·[/{_COLOR_MUTED}]  ".join(header_parts)]

    raw_reasoning = getattr(response, "reasoning_content", None)
    reasoning_text = str(raw_reasoning).strip() if raw_reasoning else ""
    if reasoning_text:
        sections.append(
            f"[{_COLOR_THINK}]思考：[/{_COLOR_THINK}]\n{escape_markup(reasoning_text)}"
        )
    else:
        sections.append(
            f"[{_COLOR_THINK}]思考：[/{_COLOR_THINK}]"
            f"[{_COLOR_MUTED}]{_EMPTY_FIELD_TEXT}[/{_COLOR_MUTED}]"
        )

    raw_message = getattr(response, "message", None)
    monologue_text = str(raw_message).strip() if raw_message else ""
    if monologue_text:
        sections.append(
            f"[{_COLOR_THINK}]独白：[/{_COLOR_THINK}]\n{escape_markup(monologue_text)}"
        )

    if meta.thought:
        sections.append(
            f"[{_COLOR_HEART}]内心想法：[/{_COLOR_HEART}]\n{escape_markup(meta.thought)}"
        )
    if meta.expected_reaction:
        sections.append(
            f"[{_COLOR_HEART}]预期反应：[/{_COLOR_HEART}]{escape_markup(meta.expected_reaction)}"
        )

    action_lines: list[str] = []
    for call in calls:
        action_lines.extend(_format_action_lines(call))
    actions_body = (
        "\n".join(action_lines)
        if action_lines
        else f"  [{_COLOR_MUTED}]{_EMPTY_FIELD_TEXT}[/{_COLOR_MUTED}]"
    )
    sections.append(f"[{_COLOR_REPLY}]调用动作：[/{_COLOR_REPLY}]\n{actions_body}")

    return title, "\n\n".join(sections)


def _build_debug_summary_line(chat_stream: Any, response: Any) -> str:
    """构造单行纯文本摘要供日志文件留档（经 markup 转义）。"""
    stream_name = _resolve_stream_name(chat_stream)
    # response 为动态对象，安全读取可选字段
    raw_calls = getattr(response, "call_list", None) or []
    calls = _normalize_call_views(raw_calls)
    meta = _extract_control_metadata(calls)

    action_names = [call.raw_name or call.normalized_name for call in calls]
    parts = [
        f"stream={stream_name}",
        f"actions={action_names}",
    ]
    if meta.mood:
        parts.append(f"mood={meta.mood}")
    if meta.has_control:
        parts.append(f"wait={_format_wait_text(meta.max_wait_seconds)}")
    if meta.thought:
        parts.append(f"thought={_format_arg_value(meta.thought, _DEBUG_TEXT_PREVIEW_LIMIT)}")
    raw_reasoning = getattr(response, "reasoning_content", None)
    if raw_reasoning:
        parts.append(
            f"reasoning={_format_arg_value(str(raw_reasoning), _DEBUG_TEXT_PREVIEW_LIMIT)}"
        )
    return escape_markup(" | ".join(parts))


def print_kfc_decision_panel(
    chat_stream: Any,
    response: Any,
    config: KFCConfig,
) -> None:
    """在控制台渲染 KFC 心流决策面板并写入 DEBUG 摘要。

    无工具调用或 ``config.debug.show_response`` 关闭时跳过。

    Args:
        chat_stream: 当前聊天流对象。
        response: 模型响应对象。
        config: KFC 配置，据此决定是否输出。
    """
    if not config.debug.show_response:
        return
    # response 为动态对象，安全读取 call_list
    call_list = getattr(response, "call_list", None) or []
    if not call_list:
        return

    title, body = build_kfc_decision_panel(chat_stream, response)
    logger.print_panel(
        body,
        title=title,
        border_style=_PANEL_BORDER_STYLE,
    )
    logger.debug(_build_debug_summary_line(chat_stream, response))


def log_kfc_result(result: ToolCallResult, config: KFCConfig) -> None:
    """基于执行结果快照输出 KFC 心流决策面板。

    Args:
        result: 执行层产出的工具执行结果。
        config: KFC 配置，据此决定是否输出。
    """
    if not config.debug.show_response:
        return

    header_parts: list[str] = []
    if result.mood:
        header_parts.append(
            f"[{_COLOR_HEART}]心情：[/{_COLOR_HEART}]"
            f"[{_COLOR_HEART_VAL}]{escape_markup(result.mood)}[/{_COLOR_HEART_VAL}]"
        )
    if result.max_wait_seconds > 0:
        header_parts.append(
            f"[{_COLOR_THINK}]等待：[/{_COLOR_THINK}]"
            f"[{_COLOR_THINK_VAL}]{escape_markup(_format_wait_text(result.max_wait_seconds))}[/{_COLOR_THINK_VAL}]"
        )

    sections: list[str] = []
    if header_parts:
        sections.append(f"  [{_COLOR_MUTED}]·[/{_COLOR_MUTED}]  ".join(header_parts))
    if result.thought:
        sections.append(
            f"[{_COLOR_HEART}]内心想法：[/{_COLOR_HEART}]\n{escape_markup(result.thought)}"
        )
    if result.expected_reaction:
        sections.append(
            f"[{_COLOR_HEART}]预期反应：[/{_COLOR_HEART}]{escape_markup(result.expected_reaction)}"
        )

    action_lines: list[str] = []
    for action in result.actions:
        action_type = str(action.get("type", "") or "")
        if not action_type:
            continue
        action_args = {k: v for k, v in action.items() if k != "type"}
        action_lines.extend(
            _format_action_lines(
                _NormalizedCallView(
                    raw_name=action_type,
                    normalized_name=normalize_call_name(action_type),
                    args=action_args,
                )
            )
        )
    if action_lines:
        sections.append(f"[{_COLOR_REPLY}]调用动作：[/{_COLOR_REPLY}]\n" + "\n".join(action_lines))

    if not sections:
        return
    logger.print_panel(
        "\n\n".join(sections),
        title=f"[{_COLOR_TITLE}]{_PANEL_TITLE_PREFIX}[/{_COLOR_TITLE}]",
        border_style=_PANEL_BORDER_STYLE,
    )
