"""KFC 对话主循环编排。

本模块只负责"按什么顺序做什么"，具体工作全部委托给同层的专职模块：

- ``model_setup``：解析模型集
- ``context_builder``：构建初始请求
- ``turn_controller``：准备回合输入、提交回合决策
- ``payload_hygiene``：发送前清理上下文链
- ``input_status``：上报「正在输入」
- ``interrupt_controller``：可打断的 LLM 调用

一次 ``execute()`` 内的循环会持续到模型收口（Stop）或需要等待新消息
（Wait），期间维持同一条 ``response`` 链以累积上下文。
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

from src.app.plugin_system.api.chat_api import restore_stream_to_default
from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.api.stream_api import activate_stream
from src.app.plugin_system.base import Failure, Stop, Success, Wait
from src.app.plugin_system.types import ROLE, LLMPayload, Text
from src.kernel.concurrency import get_watchdog

from ..debug.log_formatter import print_kfc_decision_panel
from ..execution import run_decision
from ..protocol.response_normalizer import normalize_response
from ..services import ProactiveService, TimeoutService
from ..snapshot import capture_snapshot
from .context_builder import REQUEST_NAME, build_initial_request
from .context_rotation import rotate_if_needed
from .guard_hook import check_response_guard
from .input_status import InputStatusReporter
from .model_setup import resolve_model_set
from .payload_hygiene import heal_orphan_tool_results
from .request_view import build_request_view
from .turn_controller import (
    _with_voice_call_context,
    commit_turn_decision,
    prepare_turn_input,
)
from .voice_input import PendingVoiceInput

if TYPE_CHECKING:
    from ..chatter import KokoroFlowChatter

logger = get_logger("kfc_orchestrator")

_PLAIN_TEXT_RETRY_REMINDERS = (
    "（系统提示：这轮你还没有回复。请用 action-kfc_reply 说要说的话；"
    "不想说话就用 action-do_nothing。）",
    "（系统提示：还差最后一步，这轮回复还没发出去。"
    "用 action-kfc_reply 提交就行；若这轮不需要开口，用 action-do_nothing。）",
    "（系统提示：上述文字没有走工具，所以这轮还没形成回复。"
    "请用 action-kfc_reply 提交，content 传消息段落列表；"
    "无话可说时用 action-do_nothing。）",
    "（系统提示：这轮还差一次回复。沿用当前的角色状态、语气和话题，"
    "用 action-kfc_reply 把想说的话提交，不用重新规划；"
    "确实不想说话就用 action-do_nothing。）",
    "（系统提示：这轮你还没有发出任何消息。按眼下的角色状态和情绪，"
    "用 action-kfc_reply 说你想说的，content 传消息段落列表；"
    "若此时不想开口，用 action-do_nothing。）",
)
"""模型未取得有效工具调用时注入的纠正提示变体。

五条只表达一件事：这轮还没有回复，需要用 ``action-kfc_reply`` 提交；
不想说话时用 ``action-do_nothing``。措辞各自不同，但不提作废、不解释
原因、不描述失败过程，避免把模型引向谈论这次情况本身。
"""

_INTERRUPT_COOLDOWN_GROWTH = 0.5
"""连续打断时冷却窗口的递增系数：第 N 次冷却为基准值的 ``1 + (N-1) * 0.5`` 倍。"""

_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


async def execute_orchestrator(
    chatter: KokoroFlowChatter,
) -> AsyncGenerator[Wait | Success | Failure | Stop, None]:
    """执行 KFC 对话主循环。

    Args:
        chatter: 当前 chatter 实例。

    Yields:
        Wait | Success | Failure | Stop: 交还给框架的循环控制信号。
    """
    chat_stream = await activate_stream(chatter.stream_id)
    if chat_stream is None:
        logger.error(f"无法激活聊天流: {chatter.stream_id}")
        yield Failure("聊天流激活失败")
        return

    config = chatter.get_config()
    if not config.general.enabled:
        logger.info("KFC 插件已禁用，解除 chatter 绑定以允许框架重新选择")
        restore_stream_to_default(chatter.stream_id)
        yield Success("KFC 插件已禁用")
        return

    model_set = resolve_model_set(config)
    if not model_set:
        logger.error("未找到有效的模型配置")
        yield Failure("模型配置错误：未找到有效的模型配置")
        return

    session = await chatter.load_session()
    timeout_service = TimeoutService(config)

    if config.general.native_multimodal:
        chatter.register_vlm_skip()

    try:
        response, usable_map = await build_initial_request(
            chatter, chat_stream, config, session, model_set
        )
        state = _LoopState()
        while True:
            heal_orphan_tool_results(response, where="loop-top")

            turn_input = await prepare_turn_input(
                chatter,
                response,
                chat_stream,
                config,
                session,
                timeout_service,
                state.has_pending_tool_results,
            )
            response = turn_input.response
            # 新消息到来意味着上一串工具续轮已结束，重置失败计数
            if state.has_pending_tool_results and not turn_input.has_pending_tool_results:
                state.follow_up_count = 0
            state.has_pending_tool_results = turn_input.has_pending_tool_results
            state.is_final_timeout = turn_input.is_final_timeout

            if turn_input.next_signal is not None:
                yield turn_input.next_signal
            if turn_input.continue_loop:
                continue

            turn_input.request_only_payload = await _with_voice_call_context(
                turn_input.request_only_payload, chatter.stream_id
            )

            if turn_input.persistent_user_payload is not None:
                # 新一轮真实输入重新拥有完整的纠正预算
                state.plain_text_retry_count = 0
                state.plain_text_reminders.clear()
                state.pending_voice.merge(
                    response, turn_input.persistent_user_payload, turn_input.unread_msgs
                )
                snapshot = capture_snapshot(response.payloads)
                changed = snapshot != session.context_snapshot
                session.context_snapshot = snapshot
                if changed:
                    await chatter.save_session(session)

            unread_msgs = turn_input.unread_msgs
            transient_payloads: list[LLMPayload] = []
            if turn_input.request_only_payload is not None:
                transient_payloads.append(turn_input.request_only_payload)
            if turn_input.extra_payload is not None:
                transient_payloads.append(turn_input.extra_payload)
            transient_payloads.extend(state.plain_text_reminders)
            try:
                response, rebuilt_usables, rotated = await rotate_if_needed(
                    chatter,
                    response,
                    chat_stream,
                    config,
                    session,
                    model_set,
                    transient_payloads,
                    new_user_input=bool(turn_input.unread_msgs),
                )
            except (ValueError, RuntimeError, OSError) as error:
                logger.error(f"KFC 上下文轮换失败: {error}", exc_info=True)
                yield Failure("KFC 上下文轮换失败", error)
                return
            if rotated:
                usable_map = rebuilt_usables
            _set_external_resume_metadata(
                response,
                request_marker=turn_input.external_resume_request_marker,
                source=turn_input.external_resume_source,
            )
            # 发送期间可能裁剪旧回合；失败时按发送前的主链快照恢复，
            # 不能用发送前长度索引裁剪后的响应链。
            payloads_before_send = list(response.payloads)
            send_target = build_request_view(response, transient_payloads)
            if config.debug.show_prompt:
                chatter.log_prompt(send_target)

            known_ids = await _resolve_known_message_ids(chatter, unread_msgs)
            reporter = InputStatusReporter(chatter.stream_id, session.user_id)
            should_report = config.general.enable_input_status

            try:
                if should_report:
                    await reporter.start()

                sent_response, interrupt_msgs = await _send_llm_request(
                    chatter, send_target, config, known_ids, state
                )
                if interrupt_msgs:
                    await chatter.flush_unreads(unread_msgs)
                    session.add_interrupt_event(interrupt_msgs)
                    await chatter.save_session(session)
                    await _wait_interrupt_cooldown(config, state)
                    continue

                response = sent_response
                await chatter.flush_unreads(unread_msgs)
            except Exception as error:
                logger.error(f"LLM 请求失败: {error}", exc_info=True)
                # 失败路径必须与成功路径保持相同的 unread 消费契约：框架 LLM
                # 层已跑完重试与多模型 fallback，异常穿透至此说明这批消息当下
                # 确实无法处理。不消费就会在下一 Tick 拿到同一批未读重新拉起
                # execute()，叠加"先持久化后发送"的时序，同一条消息会被反复
                # 写入活动流与对话链。
                await chatter.flush_unreads(unread_msgs)
                await chatter.save_session(session)
                yield Failure("LLM 请求失败", error)
                return
            finally:
                _clear_external_resume_metadata(response)
                if should_report:
                    await reporter.stop()

            heal_orphan_tool_results(response, where="post-send")

            # 守卫只负责判定：命中后与"未取得有效工具调用"一样回滚本轮输出，
            # 两者共用同一条纠正与重试流程，不再维护独立的恢复分支。
            if config.general.guard_enabled:
                guard = await check_response_guard(
                    response,
                    request_name=REQUEST_NAME,
                    retry_index=state.plain_text_retry_count,
                )
                if guard.blocked:
                    logger.warning(
                        "Response Guard 判定本轮响应为模型层安全拒答，"
                        "回滚后按无有效工具调用处理；"
                        f"evidence={','.join(guard.evidence) or '-'}"
                    )
                    _rollback_failed_assistant(response, payloads_before_send)

            if not response.call_list:
                if _handle_plain_text_violation(
                    response, payloads_before_send, state, config, model_set
                ):
                    continue
                # 纠正预算已耗尽，本轮没有任何有效输出：回滚后显式结束，
                # 不能让空响应进入决策层并提交一条空的 bot planning。
                yield Stop(0)
                return
            else:
                state.plain_text_reminders.clear()
                state.plain_text_retry_count = 0
                print_kfc_decision_panel(chat_stream, response, config)
                logger.info(f"本轮调用列表：{[call.name for call in response.call_list]}")

            trigger_msg = unread_msgs[-1] if unread_msgs else None
            if trigger_msg is None:
                trigger_msg = await chatter.build_virtual_trigger_message()

            decision = await run_decision(
                response,
                usable_map,
                trigger_msg,
                config,
                execute_reply_fn=chatter.send_reply,
                execute_voice_reply_fn=lambda content, voice_style, tts_params, trigger_msg=trigger_msg: chatter.send_voice_reply(
                    content, voice_style, trigger_msg, **tts_params
                ),
                run_tool_call_fn=chatter.run_tool_call,
            )
            state.pending_voice.clear()
            if decision.proactive_schedule is not None:
                ProactiveService.apply_schedule(session, decision.proactive_schedule)

            turn_control = await commit_turn_decision(
                chatter,
                decision,
                response,
                session,
                config,
                chat_stream,
                is_final_timeout=state.is_final_timeout,
            )
            state.is_final_timeout = turn_control.is_final_timeout

            if turn_control.has_pending_tool_results:
                state.has_pending_tool_results = True

            snapshot = capture_snapshot(response.payloads)
            if snapshot is not None:
                previous_snapshot = session.context_snapshot
                previous_completed_length = session.completed_context_length
                previous_round_count = session.compress_round_count
                session.context_snapshot = snapshot
                if not turn_control.has_pending_tool_results:
                    session.completed_context_length = len(snapshot)
                    if decision.has_meaningful_action:
                        session.compress_round_count += 1
                try:
                    await chatter.save_session(session)
                except BaseException:
                    session.context_snapshot = previous_snapshot
                    session.completed_context_length = previous_completed_length
                    session.compress_round_count = previous_round_count
                    raise

            if (
                turn_control.has_pending_tool_results
                and decision.has_failed_tool
                and _exceeded_retry_limit(config, state)
            ):
                yield Stop(0)
                return

            if turn_control.next_signal is not None:
                yield turn_control.next_signal
            if turn_control.return_after_yield:
                return
    finally:
        if config.general.native_multimodal:
            chatter.unregister_vlm_skip()


class _LoopState:
    """主循环的可变状态。

    集中承载跨轮次传递的计数与暂存文本，避免在循环体内散落大量
    同生命周期的局部变量。
    """

    __slots__ = (
        "consecutive_interrupt_count",
        "follow_up_count",
        "has_pending_tool_results",
        "is_final_timeout",
        "pending_voice",
        "plain_text_reminders",
        "plain_text_retry_count",
    )

    def __init__(self) -> None:
        """初始化循环状态。"""
        self.has_pending_tool_results = False
        self.is_final_timeout = False
        self.plain_text_retry_count = 0
        self.plain_text_reminders: list[LLMPayload] = []
        self.follow_up_count = 0
        self.consecutive_interrupt_count = 0
        self.pending_voice = PendingVoiceInput()


_EXTERNAL_RESUME_MARKER_KEY = "kfc_external_resume_request_marker"
_EXTERNAL_RESUME_SOURCE_KEY = "kfc_external_resume_source"


def _request_metadata(response: Any) -> dict[str, Any] | None:
    """取得 response / request 背后的可变 request metadata。"""
    upper = response._upper if hasattr(response, "_upper") else response
    metadata = getattr(upper, "meta_data", None)
    return metadata if isinstance(metadata, dict) else None


def _set_external_resume_metadata(
    response: Any,
    *,
    request_marker: str,
    source: str,
) -> None:
    """仅为本次 external resume 请求设置通用元数据。"""
    metadata = _request_metadata(response)
    if metadata is None:
        return
    metadata.pop(_EXTERNAL_RESUME_MARKER_KEY, None)
    metadata.pop(_EXTERNAL_RESUME_SOURCE_KEY, None)
    if not request_marker:
        return
    metadata[_EXTERNAL_RESUME_MARKER_KEY] = request_marker
    metadata[_EXTERNAL_RESUME_SOURCE_KEY] = source


def _clear_external_resume_metadata(response: Any) -> None:
    """请求结束后清理 transient external resume 元数据。"""
    metadata = _request_metadata(response)
    if metadata is None:
        return
    metadata.pop(_EXTERNAL_RESUME_MARKER_KEY, None)
    metadata.pop(_EXTERNAL_RESUME_SOURCE_KEY, None)




async def _resolve_known_message_ids(
    chatter: KokoroFlowChatter,
    unread_msgs: list[Any],
) -> frozenset[str]:
    """确定打断检测的基线消息 ID 集合。

    本轮已纳入上下文的消息不应触发打断；无未读时需要重新快照当前
    未读队列，否则打断检测会把既有消息误判为新消息。
    """
    if unread_msgs:
        return frozenset(
            message.message_id for message in unread_msgs if message.message_id
        )
    _, snapshot = await chatter.fetch_unreads(time_format=_TIME_FORMAT)
    return frozenset(message.message_id for message in snapshot if message.message_id)


async def _send_llm_request(
    chatter: KokoroFlowChatter,
    send_target: Any,
    config: Any,
    known_ids: frozenset[str],
    state: _LoopState,
) -> tuple[Any, list[Any]]:
    """发送 LLM 请求，按配置决定是否允许打断。

    Returns:
        tuple: ``(响应, 打断消息列表)``；被打断时响应为 ``None``。
    """
    max_interrupts = config.buffer.max_consecutive_interrupts
    interrupt_allowed = (
        config.buffer.interrupt_enabled
        and state.consecutive_interrupt_count < max_interrupts
    )

    if interrupt_allowed:
        response, interrupt_msgs = await chatter.send_interruptable(
            send_target, config, known_ids
        )
        if interrupt_msgs:
            state.consecutive_interrupt_count += 1
            return None, interrupt_msgs
        state.consecutive_interrupt_count = 0
        return response, []

    if state.consecutive_interrupt_count >= max_interrupts:
        logger.warning(
            f"连续打断已达上限 {max_interrupts}，本次不再打断，"
            "等待 LLM 正常完成后统一处理"
        )

    watchdog = get_watchdog()
    watchdog.feed_dog(chatter.stream_id)
    response = await send_target.send(auto_append_response=True, stream=False)
    watchdog.feed_dog(chatter.stream_id)
    normalize_response(response)
    state.consecutive_interrupt_count = 0
    return response, []


async def _wait_interrupt_cooldown(config: Any, state: _LoopState) -> None:
    """打断后等待冷却窗口，收集可能连发的后续消息。

    连续打断时冷却时间递增，避免高频消息把 LLM 调用拖入无限重启。
    """
    base_cooldown = config.buffer.interrupt_cooldown
    growth = 1.0 + (state.consecutive_interrupt_count - 1) * _INTERRUPT_COOLDOWN_GROWTH
    cooldown = base_cooldown * growth
    if cooldown <= 0:
        return
    logger.debug(
        f"打断后冷却 {cooldown:.1f}s"
        f"（连续打断 {state.consecutive_interrupt_count}/"
        f"{config.buffer.max_consecutive_interrupts}）"
    )
    await asyncio.sleep(cooldown)


def _log_missing_tool_call(response: Any, state: _LoopState) -> None:
    """记录模型未返回工具调用的情形。"""
    attempt = state.plain_text_retry_count + 1
    raw_message = (response.message or "").strip()
    if raw_message:
        logger.info(f"LLM 返回纯文本（第 {attempt} 次），注入提醒后重试: {raw_message[:80]}")
    else:
        logger.warning(f"LLM 返回空响应（第 {attempt} 次），注入提醒后重试")


def _rollback_failed_assistant(
    response: Any, payloads_before_send: list[LLMPayload]
) -> None:
    """恢复发送前主链并清空无效响应字段。

    模型未返回工具调用时，本次正文不会被执行也不会真正发出，持久化
    会让后续轮次读到"说过却无下文"的残缺历史。发送时允许裁剪上下文，
    因此必须恢复发送前快照，而非按发送前长度删掉响应链的尾部。
    """
    response.payloads = list(payloads_before_send)
    response.message = ""
    response.reasoning_content = ""
    response.reasoning_parts = []
    response.call_list = []


def _pick_retry_reminder(state: _LoopState) -> str:
    """为本轮纠正从尚未使用过的变体中随机取一条。

    已注入的提醒会随重试累积在同一条请求里，如果再次抽到同一段文字，
    模型看到的只是重复强调；因此优先排除本轮已经用过的变体，只有全部
    用尽时才退回全量随机。

    Args:
        state: 主循环可变状态，提供本轮已注入的提醒。

    Returns:
        str: 本次应注入的提醒文本。
    """
    used = {text for payload in state.plain_text_reminders for text in _texts_of(payload)}
    remaining = [text for text in _PLAIN_TEXT_RETRY_REMINDERS if text not in used]
    return random.choice(remaining or _PLAIN_TEXT_RETRY_REMINDERS)


def _texts_of(payload: LLMPayload) -> list[str]:
    """取出单个 payload 中的纯文本片段。"""
    content = payload.content
    items = content if isinstance(content, list) else [content]
    return [item.text for item in items if isinstance(item, Text)]


def _handle_plain_text_violation(
    response: Any,
    payloads_before_send: list[LLMPayload],
    state: _LoopState,
    config: Any,
    model_set: Any,
) -> bool:
    """处理没有有效工具调用的本轮输出。

    模型层拒答在进入本函数前已被守卫回滚，因此这里的判断条件只需看
    是否取得工具调用；两条失败形态共用同一套纠正提示与重试额度。
    每次纠正重试都会重新走完整的多模型 fallback，因此上限按
    "每个模型各 max_follow_up_retries 次"放大，避免多个模型共享同一份
    总重试额度而提前收口。

    Args:
        response: 本轮 LLM 响应链。
        payloads_before_send: 发送前主链的快照。
        state: 主循环可变状态。
        config: KFC 配置。
        model_set: 已解析的模型集，用于放大重试上限。

    Returns:
        bool: True 表示主循环应重试一次，False 表示预算已耗尽、本轮收口。
    """
    model_count = len(model_set) if isinstance(model_set, list) else 1
    max_retries = config.general.max_follow_up_retries * model_count

    if state.plain_text_retry_count < max_retries:
        _log_missing_tool_call(response, state)
        state.plain_text_retry_count += 1
        _rollback_failed_assistant(response, payloads_before_send)
        # 纠正提醒逐条累积为多重强调信号，随每次请求临时注入；
        # 取得有效工具调用或本轮收口时一并清除。每次从本轮尚未用过的
        # 变体中随机取一条，保证连续重试看到的是不同措辞。
        state.plain_text_reminders.append(
            LLMPayload(ROLE.USER, Text(_pick_retry_reminder(state)))
        )
        state.has_pending_tool_results = True
        return True

    logger.warning(
        f"经过 {state.plain_text_retry_count} 次重试仍未取得有效工具调用，"
        "本轮强制收口"
    )
    # 强制收口时同样丢弃本次失败的纯文本输出：没有工具调用的
    # 正文不可能被执行成功，持久化只会让下一轮读到自相矛盾的
    # "我说过 xxx 却毫无反应"的残缺历史。
    _rollback_failed_assistant(response, payloads_before_send)
    state.plain_text_reminders.clear()
    return False


def _exceeded_retry_limit(config: Any, state: _LoopState) -> bool:
    """累计工具失败次数并判断是否超出续轮上限。

    只有工具执行失败才计数——正常的多轮工具链不应受此限制。
    """
    state.follow_up_count += 1
    max_retries = config.general.max_follow_up_retries
    if max_retries <= 0 or state.follow_up_count <= max_retries:
        return False

    logger.warning(
        f"工具失败重试次数已达上限 {max_retries}，强制停止续轮"
        "（防止工具调用格式错误导致无限重试）"
    )
    state.follow_up_count = 0
    state.has_pending_tool_results = False
    return True
