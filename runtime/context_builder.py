"""KFC 初始上下文构建。

组装稳定 SYSTEM 与工具声明，或原样接回完整快照。
历史补充仅发生在没有可恢复快照的初始化阶段。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.app.plugin_system.api.llm_api import ReminderSourceSpec, create_llm_request
from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.types import ROLE

from ..context import plan_initial_context, render_initial_context
from ..context.planner import build_last_mile_payload
from ..context_budget import KFCContextManager
from ..snapshot import deserialize_snapshot, serialize_payloads

logger = get_logger("kfc_context_builder")

if TYPE_CHECKING:
    from src.app.plugin_system.api.llm_api import ToolRegistry
    from src.app.plugin_system.types import ChatStream

    from ..chatter import KokoroFlowChatter
    from ..config import KFCConfig
    from ..session import KFCSession

REQUEST_NAME = "kokoro_flow_chatter"
"""LLM 请求名，用于统计与日志归类。"""

_ACTOR_BUCKET = "actor"
"""全局 actor reminder bucket。"""


def _build_reminder_sources(stream_id: str) -> list[ReminderSourceSpec]:
    """构建 reminder 订阅列表。

    同时订阅全局 actor bucket 与当前流的私有 bucket，与框架
    ``BaseChatter.create_request`` 的 ``with_reminder`` 行为保持一致。
    """
    sources = [ReminderSourceSpec(bucket=_ACTOR_BUCKET, wrap_with_system_tag=True)]
    if stream_id:
        sources.append(
            ReminderSourceSpec(
                bucket=f"stream:{stream_id}:{_ACTOR_BUCKET}",
                wrap_with_system_tag=True,
            )
        )
    return sources


async def build_initial_request(
    chatter: KokoroFlowChatter,
    chat_stream: ChatStream,
    config: KFCConfig,
    session: KFCSession,
    model_set: Any,
    *,
    persist_snapshot: bool = True,
) -> tuple[Any, ToolRegistry]:
    """构建初始 LLM 请求并注册可用工具。

    Args:
        chatter: 当前 chatter 实例，提供工具注入能力。
        chat_stream: 当前聊天流。
        config: KFC 配置。
        session: 当前会话。
        model_set: 已解析的模型集。
        persist_snapshot: 是否立即保存快照变更；轮换候选由调用方验证后统一提交。

    Returns:
        tuple: ``(request, usable_map)``。
    """
    context_manager = KFCContextManager(
        reminder_sources=_build_reminder_sources(chatter.stream_id),
    )
    request = create_llm_request(
        model_set,
        REQUEST_NAME,
        stream_id=chatter.stream_id,
        context_manager=context_manager,
    )

    plan = plan_initial_context(
        chat_stream=chat_stream,
        config=config,
        session=session,
    )
    system_payloads, _, history_payloads, has_history = await render_initial_context(
        chat_stream=chat_stream,
        plan=plan,
        mental_log=session.mental_log,
        serialized_context_snapshot=session.context_snapshot,
    )

    if session.context_snapshot and not has_history:
        session.context_snapshot = None
        session.completed_context_length = 0
        if persist_snapshot:
            await chatter.save_session(session)
    elif session.context_snapshot:
        logger.info(
            f"已从上下文快照恢复 {len(session.context_snapshot)} 条 transcript "
            f"(stream={chatter.stream_id[:8]})"
        )

    if system_payloads:
        system_payloads.append(build_last_mile_payload())
    request.payloads = [*system_payloads, *history_payloads]
    if any(payload.role == ROLE.TOOL for payload in request.payloads):
        declaration_request = create_llm_request(
            model_set, REQUEST_NAME, stream_id=chatter.stream_id,
            context_manager=context_manager,
        )
        usable_map = await chatter.inject_usables(declaration_request)
    else:
        initial_payloads = list(request.payloads)
        request.payloads = [payload for payload in initial_payloads if payload.role == ROLE.SYSTEM]
        usable_map = await chatter.inject_usables(request)
        request.payloads.extend(payload for payload in initial_payloads if payload.role != ROLE.SYSTEM)
    if session.context_snapshot:
        snapshot = serialize_payloads(request.payloads)
        if snapshot != session.context_snapshot:
            boundary = session.completed_context_length
            if boundary:
                completed = deserialize_snapshot(session.context_snapshot[:boundary]) or []
                added_prefix = len(request.payloads) - len(history_payloads)
                session.completed_context_length = len(completed) + added_prefix
            session.context_snapshot = snapshot
            if persist_snapshot:
                await chatter.save_session(session)
    return request, usable_map
