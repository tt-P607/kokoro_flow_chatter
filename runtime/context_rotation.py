"""在对话接近窗口上限时封存旧回合并重建活动请求。"""

from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.types import ROLE, Text

from ..context_budget import context_budget, payload_tokens, should_rotate
from ..diary_compressor import DIARY_CONTEXT_MARKER
from ..services.summary_service import SummaryService
from ..snapshot import deserialize_snapshot, serialize_payloads
from .context_builder import build_initial_request
from .request_view import build_request_view

if TYPE_CHECKING:
    from src.app.plugin_system.types import ChatStream, LLMPayload

    from ..chatter import KokoroFlowChatter
    from ..config import KFCConfig
    from ..session import KFCSession


logger = get_logger("kfc_context_rotation")


async def rotate_if_needed(
    chatter: KokoroFlowChatter,
    response: Any,
    chat_stream: ChatStream,
    config: KFCConfig,
    session: KFCSession,
    model_set: Any,
    transient_payloads: list[LLMPayload],
    *,
    new_user_input: bool = False,
) -> tuple[Any, Any, bool]:
    """窗口预警时后台准备，下一请求前交接；硬预算才等待或降级。"""
    full_payloads = build_request_view(response, transient_payloads).payloads
    state = SummaryService.get(session)
    if not should_rotate(full_payloads, model_set) and not (state and state.summary):
        return response, None, False
    entries = serialize_payloads(response.payloads)
    retained_user = _last_user_payload(response.payloads)
    boundary = session.completed_context_length
    if boundary > len(entries):
        raise ValueError("KFC 已完成回合边界超出活动链")
    cutoff = _completed_cutoff(entries, boundary)
    SummaryService.maybe_schedule_compression(
        session, config, chat_stream, entries, cutoff, model_set,
        new_user_input=new_user_input,
    )
    state = SummaryService.get(session)
    hard_limit = payload_tokens(full_payloads, model_set) > context_budget(model_set)
    if hard_limit and state is not None and state.running:
        source_snapshot = deepcopy(session.context_snapshot)
        await SummaryService.wait(session.stream_id)
        if session.context_snapshot != source_snapshot:
            raise ValueError("等待整理期间上下文已变化，保留最新记录并延后交接")
    if state is not None and (summary := state.summary) is not None:
        if (
            session.history_summary != state.history_summary
            or session.sealed_segments != state.sealed_segments
            or entries[:state.cutoff] != state.snapshot[:state.cutoff]
        ):
            state.summary = None
            state.failed = True
        else:
            try:
                result = await _commit_rotation(
                    chatter, chat_stream, config, session, model_set, transient_payloads,
                    entries, state.cutoff, summary.diary, summary.retained_segments, boundary,
                    retained_user=retained_user,
                )
            except ValueError:
                state.summary = None
                state.failed = True
                logger.warning("整理结果无法安全交接，保留原上下文并等待新输入")
            else:
                SummaryService.discard(session.stream_id)
                return result
    if not hard_limit:
        return response, None, False
    starts = [
        index for index, entry in enumerate(entries[:boundary])
        if entry["role"] == ROLE.USER.value
    ]
    for fallback_cutoff in sorted({cutoff, boundary, *starts} - {0}):
        try:
            result = await _commit_rotation(
                chatter, chat_stream, config, session, model_set, transient_payloads,
                entries, fallback_cutoff, session.history_summary,
                [*session.sealed_segments, deepcopy(entries[:fallback_cutoff])], boundary,
                retained_user=retained_user,
            )
        except ValueError:
            continue
        logger.warning("整理尚未成功，保留旧日记与近期对话续聊，旧原文已封存")
        return result
    _check_request_budget(response, transient_payloads, model_set)
    return response, None, False


def _completed_cutoff(entries: list[dict[str, Any]], boundary: int) -> int:
    """保留最近两个完整 User 回合及未完成工具链，选择可整理的旧前缀。"""
    starts = [
        index for index, entry in enumerate(entries[:boundary])
        if entry["role"] == ROLE.USER.value
    ]
    if len(starts) < 2:
        return 0
    return starts[max(1, len(starts) - 2)]


def _last_user_payload(payloads: list[LLMPayload]) -> LLMPayload | None:
    """返回主链中本轮实际保留的最后一个 USER。"""
    return next(
        (payload for payload in reversed(payloads) if payload.role == ROLE.USER),
        None,
    )


def _restore_retained_user(
    payloads: list[LLMPayload], retained_user: LLMPayload | None,
    entries: list[dict[str, Any]], cutoff: int,
) -> None:
    """仅在活动快照仍含原 USER 时恢复本轮临时 Text。"""
    if retained_user is None or not any(
        isinstance(part, Text) and part.transient for part in retained_user.content
    ):
        return
    retained_entries = serialize_payloads([retained_user])
    if not retained_entries or retained_entries[0] not in entries[cutoff:]:
        return
    for index in range(len(payloads) - 1, -1, -1):
        if payloads[index].role == ROLE.USER:
            if serialize_payloads([payloads[index]]) == retained_entries:
                payloads[index] = retained_user
            return


async def _commit_rotation(
    chatter: KokoroFlowChatter, chat_stream: ChatStream, config: KFCConfig,
    session: KFCSession, model_set: Any, transient_payloads: list[LLMPayload],
    entries: list[dict[str, Any]], cutoff: int, diary: str,
    sealed_segments: list[list[dict[str, Any]]], boundary: int,
    *, retained_user: LLMPayload | None = None,
) -> tuple[Any, Any, bool]:
    """先构建并检查候选，再短暂持锁提交；模型生成不进入此锁。"""
    from src.app.plugin_system.types import LLMPayload

    fields = ("context_snapshot", "completed_context_length", "sealed_segments", "history_summary", "last_compress_at")
    source = {name: deepcopy(getattr(session, name)) for name in fields}
    for segment in (entries[:cutoff], entries[cutoff:]):
        if segment:
            restored = deserialize_snapshot(segment)
            if restored is None or len(restored) != len(segment):
                raise ValueError("KFC 对话链存在未闭合工具段，无法无损封存")
    prefix = [deepcopy(entry) for entry in entries if entry["role"] in {ROLE.SYSTEM.value, ROLE.TOOL.value}]
    if diary:
        prefix.extend(serialize_payloads([LLMPayload(ROLE.USER, Text(f"{DIARY_CONTEXT_MARKER}\n{diary}"))]))
    active = deepcopy(entries[cutoff:])
    candidate = replace(
        session, context_snapshot=[*prefix, *active],
        completed_context_length=len(prefix) + max(0, boundary - cutoff),
        sealed_segments=sealed_segments, history_summary=diary,
        last_compress_at=time.time() if diary != session.history_summary else session.last_compress_at,
    )
    new_request, usable_map = await build_initial_request(
        chatter, chat_stream, config, candidate, model_set, persist_snapshot=False,
    )
    _restore_retained_user(new_request.payloads, retained_user, entries, cutoff)
    _check_request_budget(new_request, transient_payloads, model_set)
    store = chatter.session_store
    async with store.lock(session.stream_id):
        if any(getattr(session, name) != value for name, value in source.items()):
            raise ValueError("构建期间上下文已变化，保留最新记录并延后交接")
        previous = {name: getattr(session, name) for name in fields}
        for name in fields:
            setattr(session, name, getattr(candidate, name))
        try:
            await store.save_context(session)
        except BaseException as error:
            for name, value in previous.items():
                setattr(session, name, value)
            if isinstance(error, asyncio.CancelledError):
                await store.save_context(session)
            raise
    return new_request, usable_map, True


def _check_request_budget(
    response: Any, transient_payloads: list[LLMPayload], model_set: Any,
) -> None:
    """检查完整发送视图；真正超限时报告各类内容的估算占用。"""
    full_payloads = build_request_view(response, transient_payloads).payloads
    tokens = payload_tokens(full_payloads, model_set)
    budget = context_budget(model_set)
    if tokens <= budget:
        return
    pinned = [
        payload for payload in response.payloads
        if payload.role in {ROLE.SYSTEM, ROLE.TOOL}
    ]
    dialogue = [
        payload for payload in response.payloads
        if payload.role not in {ROLE.SYSTEM, ROLE.TOOL}
    ]
    raise ValueError(
        f"KFC 请求超出模型预算：{tokens} > {budget}"
        f"（系统与工具={payload_tokens(pinned, model_set)}，"
        f"当前对话={payload_tokens(dialogue, model_set)}，"
        f"临时注入={payload_tokens(transient_payloads, model_set)}）"
    )
