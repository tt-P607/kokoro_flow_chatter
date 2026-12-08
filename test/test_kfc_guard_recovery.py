"""模型层拒答与无工具调用的统一恢复流程测试。

覆盖三件事：

- 守卫只负责判定，命中后与「未取得有效工具调用」走同一条纠正路径；
- 纠正提示存在多个同义变体，每次重试随机抽取一条；
- 提示只临时进入本次请求，不写回持久主链。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from plugins.kokoro_flow_chatter.config import KFCConfig  # noqa: E402
from plugins.kokoro_flow_chatter.runtime.guard_hook import (  # noqa: E402
    GuardCheck,
    check_response_guard,
)
from plugins.kokoro_flow_chatter.runtime.orchestrator import (  # noqa: E402
    _PLAIN_TEXT_RETRY_REMINDERS,
    _LoopState,
    _handle_plain_text_violation,
    _rollback_failed_assistant,
)
from plugins.kokoro_flow_chatter.runtime.request_view import (  # noqa: E402
    _without_transient_payloads,
    build_request_view,
)
from plugins.kokoro_flow_chatter.runtime.turn_controller import (  # noqa: E402
    TurnInputResult,
)
from plugins.kokoro_flow_chatter.snapshot import capture_snapshot  # noqa: E402
from src.app.plugin_system.base import Stop  # noqa: E402
from src.app.plugin_system.types import (  # noqa: E402
    LLMPayload,
    ROLE,
    Text,
    ToolCall,
)

_REMINDERS = _PLAIN_TEXT_RETRY_REMINDERS
"""纠正提示变体。"""

_EVIDENCE = ("reasoning_explicit_safety_refusal", "reply_platform_refusal")
_PLAIN_REFUSAL = (
    "I cannot comply with this request because it violates safety guidelines."
)
_NORMAL_REPLY = "她轻轻笑了一下，伸手拍了拍你的肩膀。"
_REPLY_BUDGET = 3
"""测试用纠正重试上限（``max_follow_up_retries`` × 模型数）。"""


class _FakeResponse:
    """最小化模拟带 payloads/message/call_list 的响应对象。"""

    def __init__(
        self,
        payloads: list[LLMPayload],
        message: str = "",
        call_list: list[ToolCall] | None = None,
        reasoning: str = "",
    ) -> None:
        """构造响应替身。"""
        self.payloads = payloads
        self.message = message
        self.reasoning_content = reasoning
        self.reasoning_parts: list[Any] = []
        self.call_list: list[ToolCall] = call_list or []
        self.tool_call_compat = False


class _FakeGuardService:
    """response_guard 服务替身，返回预设判定。"""

    def __init__(self, blocks: bool = True) -> None:
        """构造服务替身。"""
        self.blocks = blocks
        self.calls: list[dict[str, Any]] = []

    async def inspect(self, **kwargs: Any) -> Any:
        """记录调用并返回预设判定。"""
        self.calls.append(kwargs)
        return SimpleNamespace(
            blocks=self.blocks,
            evidence=_EVIDENCE if self.blocks else (),
        )


def _user(text: str) -> LLMPayload:
    """构造 USER payload。"""
    return LLMPayload(ROLE.USER, [Text(text)])


def _assistant(text: str) -> LLMPayload:
    """构造 ASSISTANT payload。"""
    return LLMPayload(ROLE.ASSISTANT, [Text(text)])


def _state() -> _LoopState:
    """构造一个未绑定摘要同步器的循环状态。"""
    return _LoopState()


def _config(**overrides: Any) -> KFCConfig:
    """构造守卫开启、纠正预算固定的 KFC 配置。"""
    settings: dict[str, Any] = {
        "guard_enabled": True,
        "max_follow_up_retries": _REPLY_BUDGET,
    }
    settings.update(overrides)
    return KFCConfig(general=KFCConfig.GeneralSection(**settings))


def _model_set() -> list[Any]:
    """单模型集：纠正上限等于 ``max_follow_up_retries``。"""
    return [object()]


def _refusal_response() -> _FakeResponse:
    """构造包装在工具调用里的模型层拒答响应。"""
    call = ToolCall(
        id="call-1", name="kfc_reply", args={"content": [_PLAIN_REFUSAL]}
    )
    return _FakeResponse(
        payloads=[_user("[新消息]"), LLMPayload(ROLE.ASSISTANT, [call])],
        message="",
        call_list=[call],
        reasoning="安全政策不允许此类内容，我必须拒绝这个请求。",
    )


def _normal_call_response() -> _FakeResponse:
    """构造一条正常的工具调用响应。"""
    call = ToolCall(
        id="call-2", name="kfc_reply", args={"content": [_NORMAL_REPLY]}
    )
    return _FakeResponse(
        payloads=[_user("[新消息]"), LLMPayload(ROLE.ASSISTANT, [call])],
        call_list=[call],
    )


def _content_of(payload: LLMPayload) -> list[Any]:
    """取 payload 的内容列表。"""
    content = payload.content
    return content if isinstance(content, list) else [content]


def _texts_in(payloads: list[LLMPayload]) -> list[str]:
    """按出现顺序取出所有纯文本片段。"""
    return [
        item.text
        for payload in payloads
        for item in _content_of(payload)
        if isinstance(item, Text)
    ]


def _payloads_text(payloads: list[LLMPayload]) -> str:
    """拼接一组 payload 的全部文本。"""
    return "\n".join(_texts_in(payloads))


# ── 提示变体 ───────────────────────────────────────────────────────────


def test_reminders_are_multiple_and_distinct() -> None:
    """存在多个互不相同的变体，且篇幅长短不一。"""
    assert len(_REMINDERS) >= 3
    assert len(set(_REMINDERS)) == len(_REMINDERS)
    lengths = [len(text) for text in _REMINDERS]
    assert min(lengths) < max(lengths)


def test_every_reminder_requires_tool_call() -> None:
    """每个变体都要求经工具提交回复，并给出无需发言时的出口。"""
    for text in _REMINDERS:
        assert "action-kfc_reply" in text
        assert "action-do_nothing" in text


def test_longer_reminders_keep_continuity() -> None:
    """至少两个较长的变体明确要求延续已建立的角色状态与对话进度。"""
    long_reminders = [text for text in _REMINDERS if len(text) > 60]
    assert len(long_reminders) >= 2
    continuity = [
        text
        for text in long_reminders
        if any(
            keyword in text
            for keyword in ("角色状态", "对话进度", "与前面相同", "沿用前面")
        )
    ]
    assert len(continuity) >= 2


def test_reminder_choice_is_random(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """纠正提示按随机抽取决定，而不是按顺序轮换。"""
    from plugins.kokoro_flow_chatter.runtime import orchestrator as module

    picked = _REMINDERS[-1]
    monkeypatch.setattr(module.random, "choice", lambda seq: picked)

    state = _state()
    response = _normal_call_response()
    assert _handle_plain_text_violation(
        response, [_user("[新消息]")], state, _config(), _model_set()
    )
    assert len(state.plain_text_reminders) == 1
    assert _texts_in(state.plain_text_reminders) == [picked]


# ── 统一恢复流程 ────────────────────────────────────────────────────────


def test_blocked_response_is_rolled_back_before_retry() -> None:
    """被拦截的回复先回滚成空响应，再按无工具调用处理。"""
    response = _refusal_response()
    before_send = list(response.payloads[:1])
    state = _state()

    _rollback_failed_assistant(response, before_send)
    assert response.call_list == []

    retried = _handle_plain_text_violation(
        response, before_send, state, _config(), _model_set()
    )

    assert retried is True
    assert state.plain_text_retry_count == 1
    assert state.has_pending_tool_results is True
    assert len(response.payloads) == 1
    assert _PLAIN_REFUSAL not in _payloads_text(response.payloads)


def test_refusal_and_plain_text_share_one_budget() -> None:
    """拒答与普通纯文本共用同一个纠正计数，不会各自再开一套。"""
    state = _state()

    refusal = _refusal_response()
    before_send = list(refusal.payloads[:1])
    _rollback_failed_assistant(refusal, before_send)
    _handle_plain_text_violation(
        refusal, before_send, state, _config(), _model_set()
    )
    assert state.plain_text_retry_count == 1

    for _ in range(_REPLY_BUDGET - 1):
        response = _FakeResponse(
            payloads=[_user("[新消息]")], message=_NORMAL_REPLY
        )
        assert _handle_plain_text_violation(
            response, [_user("[新消息]")], state, _config(), _model_set()
        )

    assert state.plain_text_retry_count == _REPLY_BUDGET


def test_reminders_accumulate_as_multiple_signals() -> None:
    """连续纠正时提示逐条累积，形成多重强调。"""
    state = _state()
    for _ in range(2):
        response = _FakeResponse(payloads=[_user("[新消息]")])
        _handle_plain_text_violation(
            response, [_user("[新消息]")], state, _config(), _model_set()
        )

    assert len(state.plain_text_reminders) == 2
    for text in _texts_in(state.plain_text_reminders):
        assert text in _REMINDERS


def test_consecutive_retries_use_distinct_reminders() -> None:
    """同一轮连续纠正时，不会重复注入同一段文本。"""
    state = _state()
    for _ in range(_REPLY_BUDGET):
        response = _FakeResponse(payloads=[_user("[新消息]")])
        _handle_plain_text_violation(
            response, [_user("[新消息]")], state, _config(), _model_set()
        )

    injected = _texts_in(state.plain_text_reminders)
    assert len(injected) == _REPLY_BUDGET
    assert len(set(injected)) == _REPLY_BUDGET
    assert set(injected) <= set(_REMINDERS)


def test_reminder_pool_reused_only_after_exhaustion() -> None:
    """变体用尽后仍能继续纠正，退回全量随机而不是报错。"""
    budget = len(_REMINDERS) + 2
    state = _state()
    for _ in range(budget):
        response = _FakeResponse(payloads=[_user("[新消息]")])
        assert _handle_plain_text_violation(
            response,
            [_user("[新消息]")],
            state,
            _config(max_follow_up_retries=budget),
            _model_set(),
        )

    injected = _texts_in(state.plain_text_reminders)
    assert len(injected) == budget
    for text in injected:
        assert text in _REMINDERS
    # 前 len(_REMINDERS) 次各不相同，说明用尽前没有重复
    assert len(set(injected[: len(_REMINDERS)])) == len(_REMINDERS)


def test_budget_exhaustion_rolls_back_and_clears_reminders() -> None:
    """预算耗尽时回滚本轮输出、清空提示，并返回收口信号。"""
    state = _state()
    state.plain_text_retry_count = _REPLY_BUDGET
    state.plain_text_reminders.append(LLMPayload(ROLE.USER, Text(_REMINDERS[0])))

    response = _refusal_response()
    before_send = list(response.payloads[:1])
    _rollback_failed_assistant(response, before_send)
    retried = _handle_plain_text_violation(
        response, before_send, state, _config(), _model_set()
    )

    assert retried is False
    assert state.plain_text_reminders == []
    assert response.call_list == []
    assert _PLAIN_REFUSAL not in _payloads_text(response.payloads)


# ── 接入层 ──────────────────────────────────────────────────────────────


async def test_guard_receives_plain_text_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """无工具调用时 Guard 仍需拿到正文与推理，否则纯文本拒答会漏判。"""
    from plugins.kokoro_flow_chatter.runtime import guard_hook

    service = _FakeGuardService()
    monkeypatch.setattr(guard_hook, "get_service_class", lambda signature: object)
    monkeypatch.setattr(guard_hook, "get_service", lambda signature: service)

    response = _FakeResponse(payloads=[], message=_PLAIN_REFUSAL)
    response.reasoning_content = "安全政策不允许此类内容，我必须拒绝这个请求。"
    result = await check_response_guard(
        response, request_name="kokoro_flow_chatter"
    )

    assert result.blocked is True
    assert service.calls[0]["reply_text"] == _PLAIN_REFUSAL
    assert service.calls[0]["reasoning_text"] == (
        "安全政策不允许此类内容，我必须拒绝这个请求。"
    )


# ── 持久链与快照的洁净性 ────────────────────────────────────────────────


def test_request_view_sends_reminders_but_keeps_them_out() -> None:
    """提示进入本次发送视图，但不写回持久主链。"""
    source = _FakeResponse(payloads=[_user("用户真实消息")])
    transient = [LLMPayload(ROLE.USER, Text(text)) for text in _REMINDERS[:2]]

    view = build_request_view(source, transient)
    assert len(view.payloads) == 1 + len(transient)

    persistent = _without_transient_payloads(
        list(view.payloads) + [_assistant("正常角色回复")],
        source_payloads=list(source.payloads),
        transient_payloads=transient,
    )

    assert len(persistent) == 2
    assert persistent[-1].role == ROLE.ASSISTANT
    for text in _texts_in(persistent):
        assert text not in _REMINDERS


def test_reminders_absent_from_context_snapshot() -> None:
    """纠正提示不会进入上下文快照。"""
    source = _FakeResponse(payloads=[_user("用户真实消息")])
    transient = [LLMPayload(ROLE.USER, Text(text)) for text in _REMINDERS]

    persistent = _without_transient_payloads(
        list(build_request_view(source, transient).payloads)
        + [_assistant("正常角色回复")],
        source_payloads=list(source.payloads),
        transient_payloads=transient,
    )
    snapshot = capture_snapshot(persistent)

    assert snapshot is not None
    blob = json.dumps(snapshot, ensure_ascii=False, default=str)
    assert "正常角色回复" in blob
    for text in _REMINDERS:
        assert text not in blob
    assert _PLAIN_REFUSAL not in blob


# ── 主循环驱动 ──────────────────────────────────────────────────────────


class _ScriptExhausted(Exception):
    """测试脚本用尽，用于中断主循环驱动。"""


class _ChainResponse:
    """可追加 payload 的响应链替身。"""

    def __init__(self, payloads: list[LLMPayload]) -> None:
        """构造响应链。"""
        self.payloads = list(payloads)
        self.message = ""
        self.reasoning_content = ""
        self.reasoning_parts: list[Any] = []
        self.call_list: list[ToolCall] = []
        self.meta_data: dict[str, Any] = {}


class _HarnessSession:
    """记录会话副作用的替身。"""

    def __init__(self) -> None:
        """初始化记录容器。"""
        self.history_summary = ""
        self.context_snapshot: Any = None
        self.completed_context_length = 0
        self.compress_round_count = 0
        self.sealed_segments: list[Any] = []
        self.bot_planning: list[dict[str, Any]] = []
        self.user_id = "user-1"

    def append_context_entries(self, payloads: list[Any]) -> bool:
        """不实际改动快照，避免测试依赖会话序列化。"""
        return False

    def add_bot_planning(self, **kwargs: Any) -> None:
        """记录一次 bot planning 写入。"""
        self.bot_planning.append(kwargs)


class _HarnessChatter:
    """execute_orchestrator 所需的最小 Chatter 替身。"""

    def __init__(self, config: KFCConfig, session: _HarnessSession) -> None:
        """初始化替身。"""
        self.stream_id = "guard-stream"
        self._config = config
        self._session = session
        self.session_store = object()

    def get_config(self) -> KFCConfig:
        """返回注入的配置。"""
        return self._config

    async def load_session(self) -> _HarnessSession:
        """返回注入的会话。"""
        return self._session

    async def save_session(self, session: Any) -> None:
        """记录保存动作。"""
        _ = session

    async def fetch_unreads(
        self, time_format: str = ""
    ) -> tuple[str, list[Any]]:
        """返回空未读快照。"""
        _ = time_format
        return "", []

    async def flush_unreads(self, unread_messages: list[Any]) -> int:
        """记录消费条数。"""
        return len(unread_messages)

    async def build_virtual_trigger_message(self) -> Any:
        """返回一个占位的触发消息。"""
        return SimpleNamespace(message_id="virtual-1", content="[虚拟触发]")

    async def send_reply(self, *args: Any, **kwargs: Any) -> None:
        """占位回复发送，仅供决策层取用引用。"""

    async def send_voice_reply(self, *args: Any, **kwargs: Any) -> None:
        """占位语音回复发送。"""

    async def run_tool_call(self, *args: Any, **kwargs: Any) -> None:
        """占位工具执行，仅供决策层取用引用。"""


class _OrchestratorHarness:
    """为一条 ``execute_orchestrator`` 脚本装配替身与传感器。"""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        turn_inputs: list[TurnInputResult],
        *,
        blocked: int | None = None,
    ) -> None:
        """记录 monkeypatch、脚本与被拦次数。"""
        self.monkeypatch = monkeypatch
        self.turn_inputs = turn_inputs
        self.blocked = blocked
        self.sent_views: list[list[LLMPayload]] = []
        self.guard_calls = 0
        self.decisions: list[Any] = []
        self.committed: list[Any] = []
        self.chain = _ChainResponse([_user("用户真实消息")])
        self.session = _HarnessSession()
        self.signals: list[Any] = []

    def response_for_view(self, index: int) -> Any:
        """返回第 ``index`` 次请求应产出的响应。"""
        if self.blocked is None or index <= self.blocked:
            call = ToolCall(
                id="call-1", name="kfc_reply", args={"content": [_PLAIN_REFUSAL]}
            )
            self.chain.reasoning_content = (
                "安全政策不允许此类内容，我必须拒绝这个请求。"
            )
            self.chain.reasoning_parts = [
                SimpleNamespace(text="安全政策不允许此类内容")
            ]
        else:
            call = ToolCall(
                id="call-2", name="kfc_reply", args={"content": [_NORMAL_REPLY]}
            )
            self.chain.reasoning_content = ""
            self.chain.reasoning_parts = []
        self.chain.payloads.append(LLMPayload(ROLE.ASSISTANT, [call]))
        self.chain.call_list = [call]
        return self.chain

    def install(self, module: Any) -> None:
        """把替身接到 orchestrator 模块上。"""
        monkeypatch = self.monkeypatch
        chain = self.chain
        harness = self

        async def _prepare_turn_input(*args: Any, **kwargs: Any) -> Any:
            if not harness.turn_inputs:
                raise _ScriptExhausted
            return harness.turn_inputs.pop(0)

        async def _send_llm_request(
            chatter_arg: Any,
            send_target: Any,
            config_arg: Any,
            known_ids: Any,
            state: Any,
        ) -> tuple[Any, list[Any]]:
            _ = (chatter_arg, config_arg, known_ids, state)
            harness.sent_views.append(list(send_target.payloads))
            return harness.response_for_view(len(harness.sent_views)), []

        async def _guard(
            response: Any, *, request_name: str, retry_index: int = 0
        ) -> GuardCheck:
            _ = (response, request_name, retry_index)
            harness.guard_calls += 1
            blocked = harness.blocked is None or harness.guard_calls <= (
                harness.blocked
            )
            return GuardCheck(
                blocked=blocked, evidence=_EVIDENCE if blocked else ()
            )

        async def _run_decision(*args: Any, **kwargs: Any) -> Any:
            harness.decisions.append((args, kwargs))
            return SimpleNamespace(
                proactive_schedule=None,
                has_failed_tool=False,
                has_meaningful_action=True,
            )

        async def _commit_turn_decision(*args: Any, **kwargs: Any) -> Any:
            harness.committed.append((args, kwargs))
            return SimpleNamespace(
                next_signal=None,
                return_after_yield=False,
                has_pending_tool_results=False,
                is_final_timeout=False,
            )

        class _FakeTimeoutService:
            def __init__(self, *args: Any) -> None:
                """忽略参数。"""

        async def _fake_activate_stream(stream_id: str) -> Any:
            return SimpleNamespace(stream_id=stream_id, platform="qq")

        async def _fake_build_initial_request(*args: Any, **kwargs: Any) -> Any:
            return chain, {}

        async def _no_rotation(
            _chatter: Any, response: Any, *args: Any, **kwargs: Any
        ) -> tuple[Any, None, bool]:
            return response, None, False

        monkeypatch.setattr(module, "activate_stream", _fake_activate_stream)
        monkeypatch.setattr(module, "resolve_model_set", lambda cfg: [{"m": 1}])
        monkeypatch.setattr(
            module, "build_initial_request", _fake_build_initial_request
        )
        monkeypatch.setattr(module, "TimeoutService", _FakeTimeoutService)
        monkeypatch.setattr(module, "rotate_if_needed", _no_rotation)
        monkeypatch.setattr(module, "prepare_turn_input", _prepare_turn_input)
        monkeypatch.setattr(module, "heal_orphan_tool_results", lambda *a, **k: None)
        monkeypatch.setattr(module, "_send_llm_request", _send_llm_request)
        monkeypatch.setattr(module, "check_response_guard", _guard)
        monkeypatch.setattr(module, "run_decision", _run_decision)
        monkeypatch.setattr(module, "commit_turn_decision", _commit_turn_decision)

    async def drive(self, module: Any, config: KFCConfig) -> None:
        """驱动主循环并收集发出的信号。"""
        chatter = _HarnessChatter(config, self.session)
        try:
            async for signal in module.execute_orchestrator(chatter):
                self.signals.append(signal)
        except _ScriptExhausted:
            pass


def _turn_inputs(count: int, chain: Any) -> list[TurnInputResult]:
    """构造「首次请求 + ``count`` 次重试」的脚本。"""
    items = [
        TurnInputResult(response=chain, persistent_user_payload=_user("用户真实消息"))
    ]
    items.extend(
        TurnInputResult(response=chain, has_pending_tool_results=False)
        for _ in range(count)
    )
    return items


def _harness(
    monkeypatch: pytest.MonkeyPatch,
    retries: int,
    *,
    blocked: int | None,
) -> Any:
    """装配主循环替身，并把脚本的 response 指向同一条响应链。"""
    from plugins.kokoro_flow_chatter.runtime import orchestrator as module

    harness = _OrchestratorHarness(
        monkeypatch, _turn_inputs(retries, None), blocked=blocked
    )
    for item in harness.turn_inputs:
        item.response = harness.chain
    harness.install(module)
    return harness


async def test_blocked_responses_end_with_stop_after_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """持续被判拒答时，预算耗尽后完整回滚并显式收口。"""
    from plugins.kokoro_flow_chatter.runtime import orchestrator as module

    harness = _harness(monkeypatch, _REPLY_BUDGET, blocked=None)
    try:
        await harness.drive(module, _config())
    except _ScriptExhausted:
        pytest.fail("预算耗尽后主循环仍在继续，未显式结束本轮")

    assert len(harness.signals) == 1
    assert isinstance(harness.signals[0], Stop)
    assert harness.signals[0].time == 0

    assert harness.decisions == []
    assert harness.committed == []
    assert harness.session.bot_planning == []
    assert harness.session.context_snapshot == [
        {"role": "user", "content": [{"type": "text", "text": "用户真实消息"}]}
    ]

    assert harness.chain.message == ""
    assert harness.chain.reasoning_content == ""
    assert harness.chain.call_list == []
    assert len(harness.chain.payloads) == 1
    assert _PLAIN_REFUSAL not in _payloads_text(harness.chain.payloads)

    assert len(harness.sent_views) == _REPLY_BUDGET + 1
    for index, view in enumerate(harness.sent_views[1:], start=1):
        reminders = [text for text in _texts_in(view) if text in _REMINDERS]
        assert len(reminders) == index


async def test_recovery_before_budget_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """重试中途恢复出正常工具调用：立即决策，不再继续重试。"""
    from plugins.kokoro_flow_chatter.runtime import orchestrator as module

    harness = _harness(monkeypatch, 2, blocked=2)
    await harness.drive(module, _config())

    assert len(harness.sent_views) == 3
    assert len(harness.decisions) == 1
    assert len(harness.committed) == 1
    assert harness.signals == []

    persistent_text = _payloads_text(harness.chain.payloads)
    for text in _REMINDERS:
        assert text not in persistent_text
    assert _NORMAL_REPLY in repr(harness.chain.payloads)


async def test_refusal_removed_when_send_trims_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """发送时裁剪旧回合后，重试请求仍不能携带被拦回复。"""
    from plugins.kokoro_flow_chatter.runtime import orchestrator as module

    harness = _harness(monkeypatch, 1, blocked=1)
    harness.chain.payloads = [
        _user("旧消息"),
        _assistant("旧回复"),
        _user("用户真实消息"),
    ]

    async def _send_with_trim(
        _chatter: Any,
        send_target: Any,
        _config_arg: Any,
        _known_ids: Any,
        _state: Any,
    ) -> tuple[Any, list[Any]]:
        harness.sent_views.append(list(send_target.payloads))
        if len(harness.sent_views) == 1:
            harness.chain.payloads = [harness.chain.payloads[-1]]
        return harness.response_for_view(len(harness.sent_views)), []

    monkeypatch.setattr(module, "_send_llm_request", _send_with_trim)
    await harness.drive(module, _config())

    assert len(harness.sent_views) == 2
    assert any(text in _REMINDERS for text in _texts_in(harness.sent_views[1]))
    assert _PLAIN_REFUSAL not in repr(harness.sent_views[1])
    assert _PLAIN_REFUSAL not in repr(harness.chain.payloads)


async def test_new_user_message_restarts_retry_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """每轮真实用户输入各自从零开始累计纠正次数。"""
    from plugins.kokoro_flow_chatter.runtime import orchestrator as module

    harness = _OrchestratorHarness(
        monkeypatch,
        [
            TurnInputResult(
                response=None, persistent_user_payload=_user("用户真实消息 A")
            ),
            TurnInputResult(
                response=None, persistent_user_payload=_user("用户真实消息 B")
            ),
        ],
        blocked=None,
    )
    for item in harness.turn_inputs:
        item.response = harness.chain
    harness.install(module)

    await harness.drive(module, _config())

    assert len(harness.sent_views) == 2
    for view in harness.sent_views:
        assert not [text for text in _texts_in(view) if text in _REMINDERS]
