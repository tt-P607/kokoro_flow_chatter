"""KFC 第三方上下文接入点。

通过 ``on_prompt_build`` 事件收集其他插件为本轮提供的上下文，
并统一归一化为 ``ContextContribution``，使主流程无需关心 legacy
的裸文本拼接形态。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast, get_args

from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.types import Content, Text

from ..types import ContextContribution, ContextOwner

if TYPE_CHECKING:
    from src.app.plugin_system.base import WaitResumeEvent

logger = get_logger("kfc_context_source")

_VALID_OWNERS = frozenset(get_args(ContextOwner))
_DEFAULT_OWNER: ContextOwner = "notice"
_LEGACY_SOURCE = "legacy.on_prompt_build.extra"
_EVENT_TEMPLATE = "{content}\n{extra}"


def _normalize_content(raw_content: Any) -> str | list[Content] | None:
    """归一化贡献内容，保留 kernel 标准多模态 parts。"""
    if isinstance(raw_content, str):
        content = raw_content.strip()
        return content or None

    if not isinstance(raw_content, list) or not raw_content:
        return None
    if not all(isinstance(part, Content) for part in raw_content):
        return None
    if not any(
        isinstance(part, Text) and bool(part.text.strip()) for part in raw_content
    ) and not any(not isinstance(part, Text) for part in raw_content):
        return None
    return list(raw_content)


def _normalize_contribution(raw: Any) -> ContextContribution | None:
    """把第三方返回值归一化为 ``ContextContribution``。

    Args:
        raw: 订阅者提供的贡献，可为实例或字典。

    Returns:
        ContextContribution | None: 归一化结果；内容为空或结构非法时返回 ``None``。
    """
    if isinstance(raw, ContextContribution):
        return raw
    if not isinstance(raw, dict):
        return None

    content = _normalize_content(raw.get("content"))
    if not content:
        return None

    owner = str(raw.get("owner", _DEFAULT_OWNER) or _DEFAULT_OWNER)
    try:
        priority = int(raw.get("priority", 0) or 0)
    except (TypeError, ValueError):
        priority = 0

    return ContextContribution(
        source=str(raw.get("source", "plugin.on_prompt_build") or "plugin.on_prompt_build"),
        owner=cast(ContextOwner, owner if owner in _VALID_OWNERS else _DEFAULT_OWNER),
        priority=priority,
        content=content,
        persist_with_user=raw.get("persist_with_user") is True,
    )


async def collect_plugin_turn_contributions(
    *,
    prompt_name: str,
    content: str,
    stream_id: str = "",
    external_resume: WaitResumeEvent | None = None,
    request_marker: str = "",
) -> list[ContextContribution]:
    """收集第三方为本轮提交的上下文贡献。

    Args:
        prompt_name: 提示词模板名，供订阅者区分注入目标。
        content: 当前用户提示词正文，供订阅者参考。
        stream_id: 当前聊天流 ID。
        external_resume: 当前待处理的通用恢复事件；普通回合为 ``None``。
        request_marker: 本次 external resume 请求的稳定标记。

    Returns:
        list[ContextContribution]: 归一化后的贡献列表；事件失败时返回空列表。
    """
    try:
        from src.app.plugin_system.api.event_api import publish_event

        values: dict[str, Any] = {
            "content": content,
            "extra": "",
            "stream_id": stream_id,
            "external_resume": external_resume,
            "request_marker": request_marker,
        }
        result = await publish_event(
            "on_prompt_build",
            {
                "name": prompt_name,
                "template": _EVENT_TEMPLATE,
                "values": values,
                "policies": {},
                "strict": False,
                # EventBus 协议要求订阅者返回的 params key 集合与发布时完全一致，
                # 贡献键必须在此预置，订阅者才能原地追加（否则其修改会被丢弃）。
                "context_contributions": [],
            },
        )
        final_params: dict[str, Any] = result.get("params", {})

        contributions: list[ContextContribution] = []
        for raw in final_params.get("context_contributions", []) or []:
            normalized = _normalize_contribution(raw)
            if normalized is not None:
                contributions.append(normalized)

        rendered_values = dict(final_params.get("values", values))
        legacy_extra = str(rendered_values.get("extra", "") or "").strip()
        if legacy_extra:
            contributions.append(
                ContextContribution(
                    source=_LEGACY_SOURCE,
                    owner=_DEFAULT_OWNER,
                    priority=0,
                    content=legacy_extra,
                )
            )
        return contributions
    except Exception as error:
        logger.warning(f"on_prompt_build 注入失败，忽略额外上下文: {error}")
        return []
