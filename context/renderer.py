"""KFC 上下文渲染。

把规划阶段产出的纯数据组装成 LLM payload。核心约束是**保护前缀缓存**：
SYSTEM payload 只放稳定的人设与行为规范；每轮变化内容只作为当前请求上下文。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from src.app.plugin_system.api.prompt_api import get_template
from src.app.plugin_system.types import (
    Content,
    LLMPayload,
    ROLE,
    Text,
)

from ..snapshot import deserialize_snapshot
from .sources.history_source import (
    build_history_summary_payload,
    build_recent_chat_history,
)
from .types import ContextContribution, ContextOwner, ContextPlan, InitialContextPlan

if TYPE_CHECKING:
    from src.app.plugin_system.types import ChatStream

    from ..mental_log import MentalLog

SECTION_SEPARATOR = "\n\n---\n\n"
"""动态 USER payload 内各段落的分隔符。"""

_SYSTEM_TEMPLATE_NAME = "kfc_system_prompt"

_OWNER_RENDER_ORDER: tuple[ContextOwner, ...] = (
    "policy",
    "self_state",
    "user_state",
    "relationship_state",
    "notice",
)
"""上下文贡献的渲染顺序：约束在前、状态居中、通知在后。"""

_OWNER_SECTION_TITLES: dict[str, str] = {
    "policy": "[策略约束]",
    "self_state": "[你的状态]",
    "user_state": "[对方状态]",
    "relationship_state": "[关系状态]",
}
"""各分区的标题；``notice`` 无标题，直接平铺。"""

_LEGACY_EXTRA_SOURCE = "legacy.on_prompt_build.extra"
_LEGACY_EXTRA_PREFIX = "[SYSTEM REMINDER]"


def _collect_payload_text(payload: LLMPayload) -> str:
    """把 payload 内所有文本片段拼接为单个字符串。"""
    content = payload.content
    if not isinstance(content, list):
        content = [content]
    return "".join(item.text for item in content if isinstance(item, Text))


async def build_system_prompt(
    chat_stream: ChatStream,
    extra_vars: dict[str, str] | None = None,
    *,
    template_name: str = _SYSTEM_TEMPLATE_NAME,
) -> str:
    """构建稳定的系统提示词。

    KFC 的系统提示词是前缀缓存的锚点，因此**不发布** ``on_prompt_build``
    事件——第三方动态注入统一走 ``kfc_user_prompt`` 的上下文贡献通道。

    Args:
        chat_stream: 当前聊天流。
        extra_vars: 额外模板变量，如工具说明、预约状态。
        template_name: 注册的系统提示词模板名，缺省为主对话模板。

    Returns:
        str: 渲染后的系统提示词；模板缺失时返回空串。
    """
    from ..prompts.modules import build_mental_log_hint

    template_base = get_template(template_name)
    if not template_base:
        return ""

    template = template_base.clone()
    template.set("platform", chat_stream.platform or "unknown")
    template.set("chat_type", str(chat_stream.chat_type or "unknown"))
    template.set("bot_id", chat_stream.bot_id or "")
    template.set("stream_id", chat_stream.stream_id or "")
    if template_name == _SYSTEM_TEMPLATE_NAME:
        template.set("stream_name", chat_stream.stream_name or "未知")
        template.set("platform_name", chat_stream.bot_nickname or "未知")
    template.set("mental_log_hint", build_mental_log_hint())
    for key, value in (extra_vars or {}).items():
        template.set(key, value)

    # 直接调用内部渲染以跳过 on_prompt_build 事件，保证系统前缀稳定。
    return template._render(  # noqa: SLF001
        template.template,
        dict(template.values),
        dict(template.policies),
        strict=False,
    )


async def build_diary_system_prompt(chat_stream: ChatStream) -> str:
    """使用同一套人格配置渲染不包含对话工具协议的日记系统提示词。"""
    from ..prompts.modules import DIARY_SYSTEM_PROMPT_NAME

    prompt = await build_system_prompt(
        chat_stream, template_name=DIARY_SYSTEM_PROMPT_NAME
    )
    if not prompt.strip():
        raise ValueError("日记系统提示词未注册或为空")
    return prompt


async def render_initial_context(
    *,
    chat_stream: ChatStream,
    plan: InitialContextPlan,
    mental_log: MentalLog | None,
    serialized_context_snapshot: list[dict[str, Any]] | None,
    build_system_prompt_fn: Callable[
        [ChatStream, dict[str, str] | None], Awaitable[str]
    ]
    | None = None,
) -> tuple[list[LLMPayload], list[LLMPayload], list[LLMPayload], bool]:
    """优先恢复完整快照，无快照时仅在初始化补充一次历史。

    Args:
        chat_stream: 当前聊天流。
        plan: 初始上下文规划结果。
        mental_log: 会话心理活动流，由会话及日记流程独立维护。
        serialized_context_snapshot: 唯一持久 transcript 快照。
        build_system_prompt_fn: 系统提示词构建器，默认用本模块实现。

    Returns:
        tuple: ``(system_payloads, empty_background, history_payloads, has_history)``。
    """
    restored_payloads = deserialize_snapshot(serialized_context_snapshot)
    if restored_payloads:
        if any(payload.role == ROLE.SYSTEM for payload in restored_payloads):
            return [], [], restored_payloads, True
        system_prompt_builder = build_system_prompt_fn or build_system_prompt
        system_prompt = await system_prompt_builder(chat_stream, plan.system_extra_vars)
        return [LLMPayload(ROLE.SYSTEM, Text(system_prompt))], [], restored_payloads, True

    system_prompt_builder = build_system_prompt_fn or build_system_prompt
    system_prompt = await system_prompt_builder(chat_stream, plan.system_extra_vars)
    system_payloads = [LLMPayload(ROLE.SYSTEM, Text(system_prompt))]

    history_parts: list[str] = []

    summary_payload = build_history_summary_payload(chat_stream, plan.history_summary)
    if summary_payload is not None:
        history_parts.append(_collect_payload_text(summary_payload))

    history_text = build_recent_chat_history(chat_stream, 0.0, float("inf"))
    if history_text:
        history_parts.append(f"[历史消息]\n{history_text}")
    history_payloads = (
        [LLMPayload(ROLE.USER, Text(SECTION_SEPARATOR.join(history_parts)))]
        if history_parts else []
    )
    return (
        system_payloads, [], history_payloads, False,
    )


def render_user_payload(
    plan: ContextPlan,
    media_items: list[dict[str, Any]] | None = None,
) -> tuple[LLMPayload, LLMPayload | None]:
    """把用户回合规划渲染为 payload。

    Args:
        plan: 用户回合规划结果。
        media_items: 原生多模态图片列表；非空时打包为图文混合内容。

    Returns:
        tuple: ``(user_payload, extra_payload | None)``。
        ``extra_payload`` 为本轮临时注入，发送后不进入持久 transcript。
    """
    content: Content | list[Content]
    if media_items:
        from ..multimodal import build_multimodal_content

        content = build_multimodal_content(plan.user_text, media_items)
    else:
        content = Text(plan.user_text)

    user_payload = LLMPayload(ROLE.USER, content)  # type: ignore[arg-type]
    for contribution in plan.contributions:
        if contribution.persist_with_user:
            parts = (
                [Text(contribution.content)]
                if isinstance(contribution.content, str) else contribution.content
            )
            user_payload.content.extend(parts)
    extra_payload = render_turn_contributions([
        contribution for contribution in plan.contributions
        if not contribution.persist_with_user
    ])
    return user_payload, extra_payload


def render_turn_contributions(
    contributions: list[ContextContribution],
) -> LLMPayload | None:
    """把 turn 级上下文贡献渲染为临时 USER payload。

    Args:
        contributions: 待渲染的贡献列表。

    Returns:
        LLMPayload | None: 渲染结果；无有效内容时返回 ``None``。
    """
    valid_contributions = [
        contribution for contribution in contributions
        if not contribution.persist_with_user and _has_content(contribution.content)
    ]
    if not valid_contributions:
        return None

    multimodal_contributions = [
        contribution
        for contribution in valid_contributions
        if isinstance(contribution.content, list)
    ]
    if not multimodal_contributions:
        return LLMPayload(ROLE.USER, _render_text_blocks(valid_contributions))

    return LLMPayload(
        ROLE.USER,
        _render_mixed_content(valid_contributions),
    )


def _render_owner_block(
    owner: ContextOwner,
    contributions: list[ContextContribution],
) -> str:
    """渲染单个 owner 分区；无内容时返回空串。"""
    owner_contributions = sorted(
        (
            contribution
            for contribution in contributions
            if contribution.owner == owner
        ),
        key=_contribution_sort_key,
    )
    rendered = [
        _render_contribution_text(contribution) for contribution in owner_contributions
    ]
    if not rendered:
        return ""

    body = "\n\n".join(rendered)
    section_title = _OWNER_SECTION_TITLES.get(owner, "")
    return f"{section_title}\n{body}" if section_title else body


def _render_text_blocks(
    contributions: list[ContextContribution],
) -> Text:
    """渲染纯文本贡献为原有单段 USER 文本。"""
    blocks = [
        block
        for block in (
            _render_owner_block(owner, contributions)
            for owner in _OWNER_RENDER_ORDER
        )
        if block
    ]
    return Text("[附加上下文]\n" + "\n\n".join(blocks))


def _render_mixed_content(
    contributions: list[ContextContribution],
) -> list[Content]:
    """把文本与标准多模态贡献渲染为当前请求 USER 内容列表。"""
    parts: list[Content] = [Text("[附加上下文]")]

    for owner in _OWNER_RENDER_ORDER:
        owner_contributions = [
            contribution
            for contribution in contributions
            if contribution.owner == owner
        ]
        text_contributions = [
            contribution
            for contribution in owner_contributions
            if isinstance(contribution.content, str)
        ]
        text_block = _render_owner_block(owner, text_contributions)
        if text_block:
            parts.extend((Text(""), Text(text_block)))

        for contribution in sorted(
            (
                item
                for item in owner_contributions
                if isinstance(item.content, list)
            ),
            key=_contribution_sort_key,
        ):
            contribution_parts = contribution.content
            if len(parts) > 1:
                parts.append(Text(""))
            parts.append(Text(f"[{contribution.source}]"))
            if contribution.source == _LEGACY_EXTRA_SOURCE:
                parts.append(Text(_LEGACY_EXTRA_PREFIX))
            parts.extend(contribution_parts)

    if len(parts) == 1:
        parts.append(Text("（空贡献）"))
    return parts


def _contribution_sort_key(contribution: ContextContribution) -> tuple[int, str, str]:
    """提供跨文本和多模态贡献的稳定排序键。"""
    content = contribution.content
    preview = (
        content.strip()
        if isinstance(content, str)
        else "\n".join(
            part.text
            for part in content
            if isinstance(part, Text)
        )
    )
    return (-contribution.priority, contribution.source, preview.strip())


def _has_content(content: str | list[Content]) -> bool:
    """判断贡献是否含有可渲染内容。"""
    if isinstance(content, str):
        return bool(content.strip())
    return bool(content)


def _render_contribution_text(contribution: ContextContribution) -> str:
    """渲染单条贡献；legacy 文本补上系统提醒前缀以区分来源。"""
    content = contribution.content.strip()
    if contribution.source != _LEGACY_EXTRA_SOURCE:
        return content
    if content.startswith(_LEGACY_EXTRA_PREFIX):
        return content
    return f"{_LEGACY_EXTRA_PREFIX}\n{content}"
