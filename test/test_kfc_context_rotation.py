"""KFC 封存、重建和预算保护的定向测试。"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from plugins.kokoro_flow_chatter.config import KFCConfig  # noqa: E402
from plugins.kokoro_flow_chatter import context_budget  # noqa: E402
from plugins.kokoro_flow_chatter import diary_compressor  # noqa: E402
from plugins.kokoro_flow_chatter import session as session_module
from plugins.kokoro_flow_chatter.context import renderer  # noqa: E402
from plugins.kokoro_flow_chatter.context.sources.history_source import build_recent_chat_history  # noqa: E402
from plugins.kokoro_flow_chatter.prompts import modules as prompt_modules  # noqa: E402
from plugins.kokoro_flow_chatter.runtime import context_builder
from plugins.kokoro_flow_chatter.runtime import context_rotation  # noqa: E402
from plugins.kokoro_flow_chatter.runtime.request_view import build_request_view
from plugins.kokoro_flow_chatter.context.types import InitialContextPlan
from plugins.kokoro_flow_chatter.services import summary_service  # noqa: E402
from plugins.kokoro_flow_chatter.session import KFCSession, KFCSessionStore  # noqa: E402
from plugins.kokoro_flow_chatter.snapshot import deserialize_snapshot, serialize_payloads  # noqa: E402
from src.app.plugin_system.types import LLMPayload, ROLE, Text, ToolCall, ToolResult  # noqa: E402
from src.kernel.concurrency import get_task_manager  # noqa: E402
from src.kernel.llm.request import LLMRequest
from src.core.prompt.template import PromptTemplate  # noqa: E402


@pytest.mark.asyncio
async def test_snapshot_resume_keeps_prefix_without_rolling_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """恢复请求直接接回旧前缀，不重新生成背景或融合时间线。"""
    narrative = SimpleNamespace(calls=0)

    def build_narrative(*args: Any) -> str:
        """记录不应在快照恢复时发生的历史渲染。"""
        narrative.calls += 1
        return "rolling-background"

    async def build_system(*args: Any) -> str:
        """提供与已保存提示不同的当前系统提示。"""
        return "fresh-system"

    monkeypatch.setattr(renderer, "build_recent_chat_history", build_narrative)
    snapshot = [
        {"role": "system", "content": [{"type": "text", "text": "saved-system"}]},
        {"role": "user", "content": [{"type": "text", "text": "saved-input"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "saved-answer"}]},
    ]
    system, background, history, restored = await renderer.render_initial_context(
        chat_stream=cast(Any, SimpleNamespace(stream_name="example")),
        plan=InitialContextPlan(system_extra_vars={}, history_summary="existing-diary"),
        mental_log=None,
        serialized_context_snapshot=snapshot,
        build_system_prompt_fn=build_system,
    )
    assert restored
    assert background == []
    assert narrative.calls == 0
    assert [part.text for payload in [*system, *history] for part in payload.content] == [
        "saved-system", "saved-input", "saved-answer",
    ]


@pytest.mark.asyncio
async def test_request_view_appends_transients_without_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """实际请求追加与发送视图保留首条原话，但不保存背景和注入。"""
    manager = context_budget.KFCContextManager()
    request = LLMRequest(
        cast(Any, [{"model_identifier": "gpt-4", "max_context": 1000}]),
        request_name="test", context_manager=manager,
    )
    request.add_payload(LLMPayload(ROLE.SYSTEM, Text("policy")))
    request.add_payload(LLMPayload(ROLE.USER, Text("【动态背景】 real user text")))
    request.add_payload(LLMPayload(ROLE.USER, Text("second user text")))
    transient = LLMPayload(ROLE.USER, Text("request only"))
    outgoing: list[LLMPayload] = []

    async def send(actual: LLMRequest, **kwargs: Any) -> Any:
        """只替换模型返回，保留真实请求类的追加和校验。"""
        outgoing.extend(actual.payloads)
        actual.add_payload(LLMPayload(ROLE.ASSISTANT, Text("answer")))
        return SimpleNamespace(payloads=actual.payloads, _consumed=True)

    monkeypatch.setattr(LLMRequest, "send", send)
    result = await build_request_view(request, [transient]).send()
    assert [payload.role for payload in request.payloads] == [ROLE.SYSTEM, ROLE.USER, ROLE.USER]
    assert "background only" not in str(outgoing)
    assert "request only" in str(outgoing)
    snapshot = serialize_payloads(result.payloads)
    assert [entry["role"] for entry in snapshot] == ["system", "user", "user", "assistant"]
    assert "real user text" in str(snapshot)
    assert "second user text" in str(snapshot)
    assert "background only" not in str(snapshot)
    assert "request only" not in str(snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [79, 80, 100, 101])
async def test_rotation_threshold_without_completed_round(
    monkeypatch: pytest.MonkeyPatch, tokens: int,
) -> None:
    """80% 无旧回合时继续；预算包括当前输入与临时提示，真超限才拒绝。"""
    monkeypatch.setattr(
        context_budget, "count_payload_tokens",
        lambda payloads, **kwargs: sum(
            len(part.text) for payload in payloads for part in payload.content
            if isinstance(part, Text)
        ),
    )
    response = LLMRequest(
        cast(Any, [{"model_identifier": "gpt-4", "max_context": 100}]),
        context_manager=context_budget.KFCContextManager(),
    )
    response.add_payload(LLMPayload(ROLE.USER, Text("u" * (tokens - 25))))
    session = KFCSession(user_id="user", stream_id="stream")
    session.context_snapshot = serialize_payloads(response.payloads)
    before = copy.deepcopy(session.context_to_dict())
    store = _Store()
    operation = context_rotation.rotate_if_needed(
        cast(Any, SimpleNamespace(session_store=store)), response,
        cast(Any, SimpleNamespace()), KFCConfig(), session, response.model_set,
        [LLMPayload(ROLE.USER, Text("t" * 25))],
    )
    if tokens > 100:
        with pytest.raises(ValueError, match="当前对话=.*临时注入="):
            await operation
    else:
        actual, tools, rotated = await operation
        assert actual is response and tools is None and not rotated
    assert session.context_to_dict() == before
    assert store.saved == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["rebuild", "cancel", "budget"])
async def test_rotation_rebuild_failure_preserves_all_authority(
    monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """重建失败、取消或仍超预算时不提交任何新的权威状态。"""
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    payloads = [
        LLMPayload(ROLE.USER, Text("old")),
        LLMPayload(ROLE.ASSISTANT, Text("answer")),
        LLMPayload(ROLE.USER, Text("current")),
    ]
    session = KFCSession(user_id="user", stream_id="stream")
    session.context_snapshot = serialize_payloads(payloads)
    session.completed_context_length = 2
    session.sealed_segments = [serialize_payloads(payloads[:2])]
    before = copy.deepcopy(session.context_to_dict())
    store = _Store()

    async def rebuild(*args: Any, persist_snapshot: bool) -> Any:
        """分别模拟重建异常、取消与过大的重建背景。"""
        assert not persist_snapshot
        if failure == "rebuild":
            raise RuntimeError("rebuild failed")
        if failure == "cancel":
            raise asyncio.CancelledError
        monkeypatch.setattr(context_budget, "count_payload_tokens", lambda *a, **k: 1001)
        return SimpleNamespace(payloads=deserialize_snapshot(args[3].context_snapshot)), {}

    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    expected = {"rebuild": RuntimeError, "cancel": asyncio.CancelledError, "budget": ValueError}[failure]
    with pytest.raises(expected):
        await context_rotation._commit_rotation(
            cast(Any, SimpleNamespace(session_store=store)),
            cast(Any, SimpleNamespace()), KFCConfig(), session,
            [{"model_identifier": "gpt-4", "max_context": 1000}], [],
            serialize_payloads(payloads), 2, "", [serialize_payloads(payloads[:2])], 2,
        )
    assert session.context_to_dict() == before
    assert store.saved == []


@pytest.mark.asyncio
@pytest.mark.parametrize("over_budget", [False, True])
async def test_rotation_candidate_with_real_session_lock_commits_only_after_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, over_budget: bool,
) -> None:
    """真实流锁下重建候选不重复加锁，预算通过后才提交完整上下文。"""
    from plugins.kokoro_flow_chatter.chatter import KokoroFlowChatter

    directory = tmp_path / "sessions"
    monkeypatch.setattr(session_module, "_STORAGE_DIR", str(directory))
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    monkeypatch.setattr(
        context_budget, "count_payload_tokens",
        lambda *args, **kwargs: 1001 if over_budget else 1,
    )
    monkeypatch.setattr(
        context_builder, "plan_initial_context", lambda **kwargs: InitialContextPlan(),
    )
    monkeypatch.setattr(
        renderer, "build_system_prompt", AsyncMock(return_value="synthetic-system"),
    )
    monkeypatch.setattr(
        context_builder, "create_llm_request",
        lambda models, name, **kwargs: LLMRequest(
            models, request_name=name, context_manager=kwargs["context_manager"],
            enable_metrics=False,
        ),
    )
    payloads = [
        LLMPayload(ROLE.SYSTEM, Text("synthetic-system")),
        LLMPayload(ROLE.USER, Text("synthetic-old-input")),
        LLMPayload(ROLE.ASSISTANT, Text("synthetic-old-answer")),
        LLMPayload(ROLE.USER, Text("synthetic-current-input")),
        LLMPayload(ROLE.USER, Text("synthetic-current-input-two")),
    ]
    session = KFCSession(
        user_id="synthetic-user", stream_id="synthetic-stream", platform="example",
    )
    session.context_snapshot = serialize_payloads(payloads)
    session.completed_context_length = 3
    store = KFCSessionStore()
    await store.save(session)
    before = copy.deepcopy(session.context_to_dict())
    context_path = directory / "context" / "example" / "synthetic-user.json"
    before_disk = context_path.read_bytes()
    chatter = SimpleNamespace(
        stream_id=session.stream_id, session_store=store,
        inject_usables=AsyncMock(return_value={}),
    )

    async def save_session(candidate: KFCSession) -> None:
        """沿用真实 Chatter 保存入口，包含实际的非重入流锁。"""
        await KokoroFlowChatter.save_session(cast(Any, chatter), candidate)

    save_candidate = AsyncMock(wraps=save_session)
    chatter.save_session = save_candidate
    operation = context_rotation._commit_rotation(
        cast(Any, chatter), cast(Any, SimpleNamespace()), KFCConfig(), session,
        [{"model_identifier": "gpt-4", "max_context": 1000}], [],
        serialize_payloads(payloads), 3, "", [serialize_payloads(payloads[:3])], 3,
    )
    async with asyncio.timeout(3):
        if over_budget:
            with pytest.raises(ValueError, match="超出模型预算"):
                await operation
        else:
            request, _, rotated = await operation
            assert rotated
            assert session.context_snapshot == serialize_payloads(request.payloads)
            assert session.sealed_segments == [before["context_snapshot"][:3]]
            assert session.completed_context_length == 1
            assert [payload.role for payload in request.payloads] == [
                ROLE.SYSTEM, ROLE.USER, ROLE.USER,
            ]
    save_candidate.assert_not_awaited()
    if over_budget:
        assert session.context_to_dict() == before
        assert context_path.read_bytes() == before_disk
    loaded = await KFCSessionStore().get(session.stream_id)
    assert loaded is not None
    assert loaded.context_to_dict() == session.context_to_dict()
    async with asyncio.timeout(1), store.lock(session.stream_id):
        assert await store.get(session.stream_id) is session


class _Store:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.saved: list[dict[str, object]] = []

    @asynccontextmanager
    async def lock(self, stream_id: str):
        yield

    async def save_context(self, session: KFCSession) -> None:
        if self.fail:
            raise OSError("disk full")
        self.saved.append(copy.deepcopy(session.context_to_dict()))


@pytest.mark.asyncio
async def test_actual_rotation_retains_transient_text_for_send_not_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """实际轮换重建请求保留最后 User 的临时 Text，候选快照与预算各自正确。"""
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    token_inputs: list[list[LLMPayload]] = []

    def count_tokens(payloads: list[LLMPayload], **kwargs: Any) -> int:
        token_inputs.append(payloads)
        return 1001 if len(token_inputs) == 1 else 1

    monkeypatch.setattr(context_budget, "count_payload_tokens", count_tokens)
    retained_user = LLMPayload(
        ROLE.USER,
        [Text("当前正文"), Text("本轮临时提醒", transient=True)],
    )
    payloads = [
        LLMPayload(ROLE.USER, Text("旧正文")),
        LLMPayload(ROLE.ASSISTANT, Text("旧回复")),
        retained_user,
    ]
    session = KFCSession(user_id="user", stream_id="stream")
    session.context_snapshot = serialize_payloads(payloads)
    session.completed_context_length = 2
    store = _Store()
    response = SimpleNamespace(payloads=payloads)
    models = [{"model_identifier": "gpt-4", "max_context": 1000}]

    async def rebuild(*args: Any, persist_snapshot: bool) -> Any:
        """从不含临时 Text 的候选快照恢复请求。"""
        assert not persist_snapshot
        candidate = args[3]
        assert "本轮临时提醒" not in str(candidate.context_snapshot)
        return SimpleNamespace(payloads=deserialize_snapshot(candidate.context_snapshot)), {}

    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    actual, _, rotated = await context_rotation.rotate_if_needed(
        cast(Any, SimpleNamespace(session_store=store, stream_id="stream")),
        response,
        cast(Any, SimpleNamespace()),
        KFCConfig(),
        session,
        models,
        [],
        new_user_input=True,
    )

    assert rotated
    assert actual.payloads[-1] is retained_user
    assert any(
        isinstance(part, Text) and part.transient and part.text == "本轮临时提醒"
        for part in actual.payloads[-1].content
    )
    assert "本轮临时提醒" not in str(session.context_snapshot)
    assert serialize_payloads(actual.payloads) == session.context_snapshot
    assert token_inputs
    assert all(
        any(isinstance(part, Text) and part.transient for part in payload.content)
        for payloads_seen in token_inputs
        for payload in payloads_seen
        if payload.role == ROLE.USER and payload is retained_user
    )


def test_retained_user_restore_requires_transient_active_user() -> None:
    """仅活动快照中的混合 USER 恢复临时文本，普通或已封存 USER 不替换。"""
    transient_user = LLMPayload(
        ROLE.USER,
        [Text("当前正文"), Text("本轮临时提醒", transient=True)],
    )
    active_entries = serialize_payloads([transient_user])
    active_candidate = deserialize_snapshot(active_entries)
    assert active_candidate is not None
    context_rotation._restore_retained_user(
        active_candidate, transient_user, active_entries, 0,
    )
    assert active_candidate[-1] is transient_user

    ordinary_user = LLMPayload(ROLE.USER, Text("普通正文"))
    ordinary_entries = serialize_payloads([ordinary_user])
    ordinary_candidate = deserialize_snapshot(ordinary_entries)
    assert ordinary_candidate is not None
    context_rotation._restore_retained_user(
        ordinary_candidate, ordinary_user, ordinary_entries, 0,
    )
    assert ordinary_candidate[-1] is not ordinary_user

    diary_candidate = [LLMPayload(ROLE.USER, Text("日记正文"))]
    context_rotation._restore_retained_user(
        diary_candidate, transient_user, active_entries, len(active_entries),
    )
    assert diary_candidate[-1] is not transient_user
    assert diary_candidate[-1].content[0].text == "日记正文"


@pytest.mark.asyncio
async def test_pressure_summary_keeps_original_context_until_next_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """窗口预警仅后台准备日记，完成后由下一请求交接上下文。"""
    started = asyncio.Event()
    release = asyncio.Event()

    async def summarize(*args: Any, **kwargs: Any) -> diary_compressor.SnapshotSummary:
        """在测试释放前保留正在生成的整理任务。"""
        started.set()
        await release.wait()
        return diary_compressor.SnapshotSummary("synthetic-diary", [])

    monkeypatch.setattr(summary_service, "summarize_snapshot", summarize)
    monkeypatch.setattr(summary_service.SummaryService, "_states", {})
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    monkeypatch.setattr(context_budget, "count_payload_tokens", lambda *args, **kwargs: 1)
    payloads = [
        LLMPayload(ROLE.SYSTEM, Text("synthetic-system")),
        LLMPayload(ROLE.USER, Text("old-question")),
        LLMPayload(ROLE.ASSISTANT, Text("old-answer")),
        LLMPayload(ROLE.USER, Text("recent-question")),
        LLMPayload(ROLE.ASSISTANT, Text("recent-answer")),
        LLMPayload(ROLE.USER, Text("current-question")),
    ]
    session = KFCSession(user_id="synthetic-user", stream_id="synthetic-stream")
    session.context_snapshot = serialize_payloads(payloads)
    session.completed_context_length = 5
    before = copy.deepcopy(session.context_to_dict())
    store = _Store()
    chatter = SimpleNamespace(session_store=store, stream_id=session.stream_id)
    response = SimpleNamespace(payloads=payloads)
    models = [{"model_identifier": "synthetic-model", "max_context": 1000}]

    async def rebuild(*args: Any, **kwargs: Any) -> Any:
        """使用交接候选的完整快照，不触发模型或写盘。"""
        return SimpleNamespace(payloads=deserialize_snapshot(args[3].context_snapshot)), {}

    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    try:
        actual, _, rotated = await context_rotation.rotate_if_needed(
            cast(Any, chatter), response, cast(Any, SimpleNamespace()), KFCConfig(),
            session, models, [], new_user_input=True,
        )
        assert actual is response and not rotated
        async with asyncio.timeout(3):
            await started.wait()
        assert session.context_to_dict() == before
        assert store.saved == []
        release.set()
        await summary_service.SummaryService.wait(session.stream_id)
        assert session.context_to_dict() == before
        actual, _, rotated = await context_rotation.rotate_if_needed(
            cast(Any, chatter), response, cast(Any, SimpleNamespace()), KFCConfig(),
            session, models, [],
        )
        assert rotated
        assert session.history_summary == "synthetic-diary"
        assert "recent-question" in str(serialize_payloads(actual.payloads))
        assert "current-question" in str(serialize_payloads(actual.payloads))
        assert "old-question" not in str(serialize_payloads(actual.payloads))
        assert len(store.saved) == 1
    finally:
        release.set()
        summary_service.SummaryService.cancel_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("completed_length", [None, 0, 2, -1, 3, 5, True, "2"])
async def test_completed_prefix_restart_preserves_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, completed_length: Any,
) -> None:
    """重启恢复可信完成前缀；缺失或损坏的边界不得删除合法原话。"""
    directory = tmp_path / "sessions"
    monkeypatch.setattr(session_module, "_STORAGE_DIR", str(directory))
    session = KFCSession(user_id="user", stream_id="stream", platform="test")
    session.context_snapshot = serialize_payloads([
        LLMPayload(ROLE.USER, Text("first")),
        LLMPayload(ROLE.ASSISTANT, Text("answer")),
        LLMPayload(ROLE.USER, Text("current")),
        LLMPayload(ROLE.ASSISTANT, Text("current answer")),
    ])
    session.sealed_segments = [copy.deepcopy(session.context_snapshot[:2])]
    await KFCSessionStore().save(session)
    path = directory / "context" / "test" / "user.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if completed_length is None:
        data.pop("completed_context_length")
    else:
        data["completed_context_length"] = completed_length
    path.write_text(json.dumps(data), encoding="utf-8")

    loaded = await KFCSessionStore().get("stream")
    assert loaded is not None
    assert loaded.context_snapshot == session.context_snapshot
    assert loaded.sealed_segments == session.sealed_segments
    assert loaded.completed_context_length == (
        completed_length if type(completed_length) is int and completed_length in (0, 2)
        else 0
    )
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["context_snapshot"] == session.context_snapshot
    assert persisted["sealed_segments"] == session.sealed_segments


@pytest.mark.asyncio
async def test_rotation_cancellation_during_atomic_write_restores_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """写盘过程中重复取消后，原对话、封存段及边界均恢复到磁盘。"""
    directory = tmp_path / "sessions"
    monkeypatch.setattr(session_module, "_STORAGE_DIR", str(directory))
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    payloads = [
        LLMPayload(ROLE.USER, Text("old")),
        LLMPayload(ROLE.ASSISTANT, Text("answer")),
        LLMPayload(ROLE.USER, Text("current")),
    ]
    session = KFCSession(user_id="user", stream_id="stream", platform="test")
    session.context_snapshot = serialize_payloads(payloads)
    session.completed_context_length = 2
    store = KFCSessionStore()
    await store.save(session)
    path = directory / "context" / "test" / "user.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    started = threading.Event()
    release = threading.Event()
    replacements: list[str] = []
    original_replace = session_module.os.replace

    def blocking_replace(source: Any, destination: Any) -> None:
        """只在目标上下文的第一轮原子替换前等待测试释放。"""
        if Path(destination) == path:
            replacements.append(str(destination))
            if len(replacements) == 1:
                started.set()
                assert release.wait(5)
        original_replace(source, destination)

    async def rebuild(*args: Any, persist_snapshot: bool) -> Any:
        """从候选快照恢复实际 payload，不改权威会话。"""
        assert not persist_snapshot
        return SimpleNamespace(payloads=deserialize_snapshot(args[3].context_snapshot)), {}

    monkeypatch.setattr(session_module.os, "replace", blocking_replace)
    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    task = get_task_manager().create_task(context_rotation._commit_rotation(
        cast(Any, SimpleNamespace(session_store=store)),
        cast(Any, SimpleNamespace()), KFCConfig(), session,
        [{"model_identifier": "gpt-4", "max_context": 1000}], [],
        serialize_payloads(payloads), 2, "", [serialize_payloads(payloads[:2])], 2,
    )).task
    assert task is not None
    try:
        assert await asyncio.to_thread(started.wait, 3)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert session.context_to_dict() == before
    assert json.loads(path.read_text(encoding="utf-8")) == before
    assert len(replacements) == 2
    assert await store.get("stream") is session


def test_voice_entries_do_not_close_an_unfinished_round() -> None:
    """通话补写仅在现有前缀已完成时扩展完成边界。"""
    session = KFCSession(user_id="user", stream_id="stream")
    pair = [
        LLMPayload(ROLE.USER, Text("call")),
        LLMPayload(ROLE.ASSISTANT, Text("answer")),
    ]
    session.append_context_entries(pair, complete=True)
    assert session.completed_context_length == 2
    session.append_context_entries([LLMPayload(ROLE.USER, Text("pending"))])
    session.append_context_entries(pair, complete=True)
    assert session.completed_context_length == 2
    assert len(session.context_snapshot or []) == 5


@pytest.mark.asyncio
async def test_initial_request_preserves_first_real_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实请求组装后，动态背景不能吞掉活动链的首个 USER。"""
    session = KFCSession(user_id="user", stream_id="stream")
    snapshot = serialize_payloads([
        LLMPayload(ROLE.USER, Text("original question")),
        LLMPayload(ROLE.ASSISTANT, Text("original answer")),
    ])
    session.context_snapshot = copy.deepcopy(snapshot)
    stream = SimpleNamespace(
        platform="test", chat_type="private", bot_id="bot", bot_nickname="bot",
        stream_id="stream", stream_name="partner",
        context=SimpleNamespace(history_messages=[]),
    )

    async def system_prompt(*args: Any) -> str:
        """提供不依赖运行时配置的系统提示词。"""
        return "stable policy"

    async def inject_usables(request: LLMRequest) -> dict[str, object]:
        """保留真实请求组装，不注册外部组件。"""
        return {}

    monkeypatch.setattr(renderer, "build_system_prompt", system_prompt)
    monkeypatch.setattr(
        context_builder, "plan_initial_context",
        lambda **kwargs: InitialContextPlan(history_summary="background diary"),
    )
    monkeypatch.setattr(
        context_builder, "create_llm_request",
        lambda models, name, **kwargs: LLMRequest(
            models, request_name=name, context_manager=kwargs["context_manager"],
        ),
    )
    save_session = AsyncMock()
    request, _ = await context_builder.build_initial_request(
        cast(Any, SimpleNamespace(stream_id="stream", inject_usables=inject_usables, save_session=save_session)),
        cast(Any, stream), KFCConfig(), session,
        [{"model_identifier": "gpt-4", "max_context": 1000}],
    )
    assert serialize_payloads(request.payloads)[2:] == snapshot
    assert request.payloads[0] == LLMPayload(ROLE.SYSTEM, Text("stable policy"))
    assert session.context_snapshot == serialize_payloads(request.payloads)
    save_session.assert_awaited_once_with(session)


def test_initial_diary_history_uses_three_day_window() -> None:
    """三天内的有效消息保留，窗口之外的消息不写入初始日记素材。"""
    start = time.time() - 3 * 86400
    end = start + 3 * 86400
    messages = [
        SimpleNamespace(time=start - 1, processed_plain_text="太早", sender_id="u", sender_name="用户", message_id="a"),
        SimpleNamespace(time=start, processed_plain_text="边界", sender_id="u", sender_name="用户", message_id="b"),
        SimpleNamespace(time=end + 1, processed_plain_text="未来", sender_id="u", sender_name="用户", message_id="c"),
        SimpleNamespace(time="invalid", processed_plain_text="无效", sender_id="u", sender_name="用户", message_id="d"),
    ]
    stream = cast(Any, SimpleNamespace(
        bot_id="bot", context=SimpleNamespace(history_messages=messages)
    ))

    assert "边界" in build_recent_chat_history(stream, start, before_ts=end)
    assert "太早" not in build_recent_chat_history(stream, start, before_ts=end)
    assert "未来" not in build_recent_chat_history(stream, start, before_ts=end)
    assert "无效" not in build_recent_chat_history(stream, start, before_ts=end)


@pytest.mark.asyncio
async def test_summary_handoff_keeps_concurrent_context_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """候选构建期间到达的语音记录不能被旧候选覆盖。"""
    payloads = [
        LLMPayload(ROLE.SYSTEM, Text("synthetic-system")),
        LLMPayload(ROLE.USER, Text("old-question")),
        LLMPayload(ROLE.ASSISTANT, Text("old-answer")),
        LLMPayload(ROLE.USER, Text("current-question")),
    ]
    entries = serialize_payloads(payloads)
    session = KFCSession(user_id="synthetic-user", stream_id="synthetic-stream")
    session.context_snapshot = copy.deepcopy(entries)
    session.completed_context_length = 3
    store = _Store()
    latest = [*entries, *serialize_payloads([LLMPayload(ROLE.USER, Text("concurrent-voice-input"))])]

    async def rebuild(*args: Any, **kwargs: Any) -> Any:
        """在异步构建边界模拟由其他入口持久化新消息。"""
        session.context_snapshot = copy.deepcopy(latest)
        session.history_summary = "concurrent-diary"
        return SimpleNamespace(payloads=deserialize_snapshot(args[3].context_snapshot)), {}

    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    monkeypatch.setattr(context_budget, "count_payload_tokens", lambda *args, **kwargs: 1)
    with pytest.raises(ValueError, match="构建期间上下文已变化"):
        await context_rotation._commit_rotation(
            cast(Any, SimpleNamespace(session_store=store)), cast(Any, SimpleNamespace()),
            KFCConfig(), session, [{"model_identifier": "synthetic", "max_context": 1000}],
            [], entries, 3, "summary-diary", [], 3,
        )
    assert session.context_snapshot == latest
    assert session.history_summary == "concurrent-diary"
    assert not store.saved


@pytest.fixture
async def summary_runtime(monkeypatch: pytest.MonkeyPatch) -> Any:
    """提供隔离整理任务、合成上下文和不访问生产存储的轮换入口。"""
    monkeypatch.setattr(summary_service.SummaryService, "_states", {})
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    monkeypatch.setattr(context_budget, "count_payload_tokens", lambda *args, **kwargs: 1)
    payloads = [
        LLMPayload(ROLE.SYSTEM, Text("synthetic-system")),
        LLMPayload(ROLE.USER, Text("old-question")),
        LLMPayload(ROLE.ASSISTANT, Text("old-answer")),
        LLMPayload(ROLE.USER, Text("recent-question")),
        LLMPayload(ROLE.ASSISTANT, Text("recent-answer")),
        LLMPayload(ROLE.USER, Text("current-question")),
    ]
    session = KFCSession(user_id="synthetic-user", stream_id="synthetic-stream")
    session.context_snapshot = serialize_payloads(payloads)
    session.completed_context_length = 5
    response = SimpleNamespace(payloads=payloads)
    store = _Store()
    chatter = SimpleNamespace(stream_id=session.stream_id, session_store=store)
    models = [{"model_identifier": "synthetic-model", "max_context": 1000}]

    async def rebuild(*args: Any, **kwargs: Any) -> Any:
        """读取交接候选，不替换真实角色与内容顺序。"""
        return SimpleNamespace(payloads=deserialize_snapshot(args[3].context_snapshot)), {}

    async def rotate(new_user_input: bool = False) -> Any:
        """在下次请求开始前执行实际轮换入口。"""
        return await context_rotation.rotate_if_needed(
            cast(Any, chatter), response, cast(Any, SimpleNamespace()), KFCConfig(),
            session, models, [], new_user_input=new_user_input,
        )

    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    try:
        yield SimpleNamespace(session=session, response=response, store=store, models=models, rotate=rotate)
    finally:
        tasks = [state.task_info.task for state in summary_service.SummaryService._states.values()
                 if state.task_info is not None and state.task_info.task is not None]
        summary_service.SummaryService.cancel_all()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_failed_summary_requires_new_user_input_for_another_batch(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any,
) -> None:
    """失败批次不随工具续轮重启，新用户消息才生成包含最新内容的新快照。"""
    summarize = AsyncMock(side_effect=[None, diary_compressor.SnapshotSummary("synthetic-diary", [])])
    monkeypatch.setattr(summary_service, "summarize_snapshot", summarize)
    runtime = summary_runtime
    await runtime.rotate(True)
    await summary_service.SummaryService.wait(runtime.session.stream_id)
    for _ in range(3):
        assert not (await runtime.rotate())[2]
    assert summarize.await_count == 1
    runtime.response.payloads.append(LLMPayload(ROLE.USER, Text("new-user-input")))
    await runtime.rotate(True)
    await summary_service.SummaryService.wait(runtime.session.stream_id)
    assert summarize.await_count == 2
    assert summarize.await_args is not None
    assert "new-user-input" in str(summarize.await_args.args[3])
    actual, _, rotated = await runtime.rotate()
    assert rotated and "new-user-input" in str(actual.payloads)


@pytest.mark.asyncio
async def test_new_input_during_summary_never_starts_parallel_task(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any,
) -> None:
    """运行中只累计新输入标记，失败后合并新消息启动下一批。"""
    started = asyncio.Event()
    release = asyncio.Event()
    snapshots: list[Any] = []

    async def summarize(*args: Any) -> None:
        snapshots.append(copy.deepcopy(args[3]))
        started.set()
        await release.wait()
        return None

    monkeypatch.setattr(summary_service, "summarize_snapshot", summarize)
    runtime = summary_runtime
    await runtime.rotate(True)
    await started.wait()
    runtime.response.payloads.append(LLMPayload(ROLE.USER, Text("arrived-during-generation")))
    await runtime.rotate(True)
    assert len(snapshots) == 1
    assert "arrived-during-generation" not in str(snapshots[0])
    release.set()
    await summary_service.SummaryService.wait(runtime.session.stream_id)
    await runtime.rotate()
    await summary_service.SummaryService.wait(runtime.session.stream_id)
    assert len(snapshots) == 2
    assert "arrived-during-generation" in str(snapshots[1])


@pytest.mark.asyncio
async def test_successful_summary_preserves_messages_arriving_after_snapshot(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any,
) -> None:
    """交接只移出快照覆盖的旧部分，保留生成期间新增原话及旧工具声明。"""
    release = asyncio.Event()

    async def summarize(*args: Any) -> diary_compressor.SnapshotSummary:
        await release.wait()
        return diary_compressor.SnapshotSummary("synthetic-diary", [])

    monkeypatch.setattr(summary_service, "summarize_snapshot", summarize)
    runtime = summary_runtime
    await runtime.rotate(True)
    runtime.response.payloads.extend([
        LLMPayload(ROLE.ASSISTANT, Text("answer-during-generation")),
        LLMPayload(ROLE.USER, Text("question-after-snapshot")),
    ])
    release.set()
    await summary_service.SummaryService.wait(runtime.session.stream_id)
    actual, _, rotated = await runtime.rotate()
    assert rotated
    assert [part.text for payload in actual.payloads[-2:] for part in payload.content] == [
        "answer-during-generation", "question-after-snapshot",
    ]
    assert runtime.session.context_snapshot == serialize_payloads(actual.payloads)


@pytest.mark.asyncio
@pytest.mark.parametrize("oldest_is_sealed", [True, False])
async def test_summary_trims_oldest_turn_and_keeps_its_original(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any, oldest_is_sealed: bool,
) -> None:
    """超预算时裁掉最旧的完整回合，成功交接后保留未整理的原文。"""
    from unittest.mock import Mock

    from src.kernel.llm.token_counter import count_payload_tokens

    runtime = summary_runtime
    oldest_payloads = [
        LLMPayload(ROLE.USER, Text(" oldest" * 800)),
        LLMPayload(ROLE.ASSISTANT, ToolCall(id="old-call", name="old-tool", args={})),
        LLMPayload(ROLE.TOOL_RESULT, ToolResult(value="old-tool-result", call_id="old-call", name="old-tool")),
    ]
    oldest = serialize_payloads(oldest_payloads)
    newer = serialize_payloads([
        LLMPayload(ROLE.USER, Text("newer-sealed-question")),
        LLMPayload(ROLE.ASSISTANT, Text("newer-sealed-answer")),
    ])
    if oldest_is_sealed:
        runtime.session.sealed_segments = [oldest + newer]
    else:
        runtime.response.payloads[1:1] = oldest_payloads
        runtime.response.payloads[-1:-1] = [
            LLMPayload(ROLE.USER, Text("another-completed-question")),
            LLMPayload(ROLE.ASSISTANT, Text("another-completed-answer")),
        ]
        runtime.session.context_snapshot = serialize_payloads(runtime.response.payloads)
        runtime.session.completed_context_length = len(runtime.response.payloads) - 1
    before = copy.deepcopy(runtime.session.context_to_dict())
    runtime.session.history_summary = "previous-diary"
    monkeypatch.setattr(context_budget, "count_payload_tokens", count_payload_tokens)
    monkeypatch.setattr(diary_compressor, "build_diary_system_prompt", AsyncMock(return_value=" system" * 350))

    async def send(*, stream: bool) -> Any:
        """返回可等待的离线日记正文。"""
        assert not stream
        return AsyncMock(return_value="new-diary")()

    request = SimpleNamespace(payloads=[], send=send)
    create = Mock(return_value=request)
    monkeypatch.setattr(diary_compressor, "create_llm_request", create)

    await runtime.rotate(True)
    await summary_service.SummaryService.wait(runtime.session.stream_id)
    create.assert_called_once()
    assert count_payload_tokens(request.payloads, model_identifier="synthetic-model") <= 1000
    material = str(request.payloads)
    assert "oldest" not in material and "old-tool-result" not in material
    assert all(text in material for text in (
        "previous-diary", "old-question", "recent-question", "current-question",
    ))
    assert ("newer-sealed-question" in material) is oldest_is_sealed
    assert runtime.session.sealed_segments == before["sealed_segments"]
    assert runtime.session.context_snapshot == before["context_snapshot"]

    actual, _, rotated = await runtime.rotate()
    assert rotated
    assert runtime.session.history_summary == "new-diary"
    retained = [
        entry for segment in runtime.session.sealed_segments for entry in segment
        if entry["role"] != ROLE.SYSTEM.value
    ]
    assert retained == oldest
    assert runtime.store.saved[0]["sealed_segments"] == runtime.session.sealed_segments
    assert "recent-question" in str(actual.payloads)
    assert "old-question" not in str(actual.payloads)


@pytest.mark.asyncio
async def test_summary_does_not_send_without_a_complete_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """预算装不下任何待整理的完整回合时，不发送只有近期语境的请求。"""
    from unittest.mock import Mock

    entries = serialize_payloads([
        LLMPayload(ROLE.USER, Text(" oversize" * 1000)),
        LLMPayload(ROLE.ASSISTANT, Text("complete-answer")),
        LLMPayload(ROLE.USER, Text("current-question")),
    ])
    monkeypatch.setattr(diary_compressor, "build_diary_system_prompt", AsyncMock(return_value="diary-system"))
    create = Mock()
    monkeypatch.setattr(diary_compressor, "create_llm_request", create)
    assert await diary_compressor.summarize_snapshot(
        cast(Any, SimpleNamespace()), [{"model_identifier": "gpt-4", "max_context": 500}], "", entries, 2, [],
    ) is None
    create.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_write", [False, True])
async def test_hard_budget_waits_for_existing_summary_without_duplicate_request(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any, concurrent_write: bool,
) -> None:
    """硬预算前等待唯一已有任务，完成后交接，不启动第二份生成。"""
    started = asyncio.Event()
    release = asyncio.Event()

    async def summarize(*args: Any) -> diary_compressor.SnapshotSummary:
        started.set()
        await release.wait()
        return diary_compressor.SnapshotSummary("synthetic-diary", [])

    summarize_mock = AsyncMock(wraps=summarize)
    monkeypatch.setattr(summary_service, "summarize_snapshot", summarize_mock)
    runtime = summary_runtime
    await runtime.rotate(True)
    await started.wait()
    monkeypatch.setattr(context_budget, "count_payload_tokens", lambda payloads, **kwargs: (
        1001 if "old-question" in str(payloads) else 1
    ))
    task = get_task_manager().create_task(runtime.rotate()).task
    assert task is not None
    await asyncio.sleep(0)
    assert not task.done()
    assert runtime.store.saved == []
    latest = copy.deepcopy(runtime.session.context_snapshot)
    if concurrent_write:
        latest.extend(serialize_payloads([LLMPayload(ROLE.USER, Text("voice-during-hard-limit-wait"))]))
        runtime.session.context_snapshot = latest
    release.set()
    async with asyncio.timeout(3):
        if concurrent_write:
            with pytest.raises(ValueError, match="等待整理期间上下文已变化"):
                await task
            assert runtime.session.context_snapshot == latest
            assert runtime.store.saved == []
        else:
            actual, _, rotated = await task
            assert rotated and "old-question" not in str(actual.payloads)
    assert summarize_mock.await_count == 1


@pytest.mark.asyncio
async def test_hard_budget_failure_keeps_old_diary_and_seals_original_history(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any,
) -> None:
    """整理失败后可继续近期对话，旧日记和被移出原文均保留。"""
    monkeypatch.setattr(summary_service, "summarize_snapshot", AsyncMock(return_value=None))
    monkeypatch.setattr(context_budget, "count_payload_tokens", lambda payloads, **kwargs: (
        1001 if "old-question" in str(payloads) else 1
    ))
    runtime = summary_runtime
    runtime.session.history_summary = "previous-valid-diary"
    original = copy.deepcopy(runtime.session.context_snapshot)
    actual, _, rotated = await runtime.rotate(True)
    assert rotated
    assert runtime.session.history_summary == "previous-valid-diary"
    assert "previous-valid-diary" in str(actual.payloads)
    assert "current-question" in str(actual.payloads)
    assert runtime.session.sealed_segments == [original[:3]]
    assert runtime.store.saved[0]["sealed_segments"] == runtime.session.sealed_segments


@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes", [["", "", ""], [RuntimeError("synthetic"), "", "short-diary"]])
async def test_snapshot_summary_reuses_three_attempts_and_main_model(
    monkeypatch: pytest.MonkeyPatch, outcomes: list[Any],
) -> None:
    """整理沿用三次尝试，使用传入的主模型并保留思考和工具执行材料。"""
    monkeypatch.setattr(diary_compressor, "build_diary_system_prompt", AsyncMock(return_value="diary-system"))
    monkeypatch.setattr(diary_compressor, "payload_tokens", lambda *args: 1)
    monkeypatch.setattr(diary_compressor, "context_budget", lambda *args: 10000)
    requests: list[Any] = []
    models = [{"model_identifier": "synthetic-main"}]

    class Request:
        """捕获离线请求，不执行任何网络或工具调用。"""

        def __init__(self) -> None:
            self.payloads: list[LLMPayload] = []

        async def send(self, *, stream: bool) -> Any:
            """按序返回模型错误、空正文或有效日记。"""
            outcome = outcomes[len(requests)]
            requests.append(copy.deepcopy(self.payloads))
            if isinstance(outcome, Exception):
                raise outcome

            async def content() -> str:
                """模拟已消费的真实正文返回。"""
                return outcome

            return content()

    def create(actual_models: Any, *args: Any, **kwargs: Any) -> Request:
        """不解析第二套模型任务，直接沿用主对话模型集。"""
        assert actual_models is models
        return Request()

    monkeypatch.setattr(diary_compressor, "create_llm_request", create)
    entries = [{"role": "assistant", "content": [
        {"type": "reasoning", "text": "synthetic-thought"},
        {"type": "tool_call", "name": "synthetic-tool", "id": "synthetic-call", "args": {"query": "synthetic-argument"}},
    ]}, {"role": "tool_result", "content": [
        {"type": "tool_result", "call_id": "synthetic-call", "value": {"ok": True, "receipt": "synthetic-result"}},
    ]}]
    before = copy.deepcopy(entries)
    result = await diary_compressor.summarize_snapshot(cast(Any, SimpleNamespace()), models, "old-diary", entries, 2, [])
    assert len(requests) == 3
    assert result == (diary_compressor.SnapshotSummary("short-diary", []) if outcomes[-1] else None)
    assert requests[0] == requests[1] == requests[2]
    assert "synthetic-thought" in str(requests[0])
    assert "synthetic-argument" in str(requests[0])
    assert "synthetic-result" in str(requests[0])
    assert "开始压缩上下文" in str(requests[0][-1])
    assert entries == before


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [200, 401])
async def test_summary_uses_real_request_and_sdk_without_chat_tools(
    monkeypatch: pytest.MonkeyPatch, status_code: int,
) -> None:
    """公开请求经真实 SDK 到离线传输层，整理不携带可执行聊天工具。"""
    import httpx
    from openai import AsyncOpenAI

    from src.kernel.llm.model_client.openai_client import OpenAIChatClient
    from src.kernel.llm.model_client.registry import ModelClientRegistry

    sent: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """捕获实际编码的请求，在内存中返回成功或认证失败。"""
        sent.append(json.loads(request.content))
        if status_code == 401:
            return httpx.Response(401, json={"error": {
                "message": "synthetic-auth-error", "type": "authentication_error",
                "code": "invalid_api_key",
            }})
        return httpx.Response(200, json={
            "id": "synthetic-summary", "object": "chat.completion", "created": 0,
            "model": "synthetic-main", "choices": [{"index": 0,
            "message": {"role": "assistant", "content": "short-diary"}, "finish_reason": "stop"}],
        })

    models = [{
        "api_provider": "test", "base_url": "https://example.invalid/v1",
        "api_key": "test-key", "client_type": "openai", "model_identifier": "synthetic-main",
        "max_retry": 0, "timeout": 5.0, "retry_interval": 0.0,
        "price_in": 0.0, "cache_hit_price_in": 0.0, "price_out": 0.0,
        "temperature": 0.0, "max_tokens": 64, "max_context": 8192,
        "tool_call_compat": False, "force_stream_mode": False, "extra_params": {},
    }]
    entries = [{"role": "system", "content": [{"type": "text", "text": "chat-tool-protocol"}]},
               {"role": "user", "content": [{"type": "text", "text": "synthetic-completed-fact " * 40}]},
               {"role": "assistant", "content": [
                   {"type": "reasoning", "text": "synthetic-reasoning"},
                   {"type": "tool_call", "name": "synthetic-tool", "id": "synthetic-call", "args": {"query": "synthetic-argument"}},
               ]}, {"role": "tool_result", "content": [
                   {"type": "tool_result", "call_id": "synthetic-call", "value": {"receipt": "synthetic-result"}},
               ]}, {"role": "user", "content": [{"type": "text", "text": "synthetic-unfinished-input"}]}]
    source = copy.deepcopy(entries)
    monkeypatch.setattr(diary_compressor, "build_diary_system_prompt", AsyncMock(return_value="diary-persona"))
    provider = OpenAIChatClient()
    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    create_request = diary_compressor.create_llm_request
    async with AsyncOpenAI(
        api_key="test-key", base_url="https://example.invalid/v1", http_client=transport,
    ) as sdk:
        monkeypatch.setattr(provider, "_get_client", lambda **kwargs: sdk)

        def create(actual_models: Any, *args: Any, **kwargs: Any) -> LLMRequest:
            """保留真实公开构造入口，只替换最终客户端的 HTTP 传输。"""
            assert actual_models is models
            request = create_request(actual_models, *args, **kwargs)
            request.clients = ModelClientRegistry(openai=provider)
            request.enable_metrics = False
            return request

        monkeypatch.setattr(diary_compressor, "create_llm_request", create)
        if status_code == 401:
            with pytest.raises(diary_compressor.SummaryConfigurationError):
                await diary_compressor.summarize_snapshot(cast(Any, SimpleNamespace()), models, "old-diary", entries, 4, [])
        else:
            assert await diary_compressor.summarize_snapshot(
                cast(Any, SimpleNamespace()), models, "old-diary", entries, 4, [],
            ) == diary_compressor.SnapshotSummary("short-diary", [])
    assert len(sent) == 1
    assert sent[0]["model"] == "synthetic-main"
    assert not sent[0].get("tools")
    assert [message["role"] for message in sent[0]["messages"]] == ["system", "user", "user"]
    assert "diary-persona" in str(sent[0]["messages"][0])
    assert "chat-tool-protocol" not in str(sent[0])
    assert all(value in str(sent[0]) for value in (
        "synthetic-reasoning", "synthetic-argument", "synthetic-result", "synthetic-unfinished-input",
    ))
    assert "开始压缩上下文" in str(sent[0]["messages"][-1])
    assert entries == source


@pytest.mark.asyncio
async def test_summary_shutdown_awaits_task_cleanup(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any,
) -> None:
    """卸载等待被取消整理任务的清理逻辑，不遗留会话写入。"""
    started = asyncio.Event()
    finished = asyncio.Event()

    async def summarize(*args: Any) -> None:
        """模拟需要异步退出清理的后台请求。"""
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            finished.set()

    monkeypatch.setattr(summary_service, "summarize_snapshot", summarize)
    runtime = summary_runtime
    await runtime.rotate(True)
    await started.wait()
    assert await summary_service.SummaryService.shutdown() == 1
    assert finished.is_set()
    assert summary_service.SummaryService.get(runtime.session) is None
    assert runtime.store.saved == []


@pytest.mark.asyncio
async def test_summary_authentication_error_does_not_retry_on_new_input(
    monkeypatch: pytest.MonkeyPatch, summary_runtime: Any,
) -> None:
    """明确认证错误不随新用户消息反复调用。"""
    summarize = AsyncMock(side_effect=diary_compressor.SummaryConfigurationError("synthetic-auth"))
    monkeypatch.setattr(summary_service, "summarize_snapshot", summarize)
    runtime = summary_runtime
    await runtime.rotate(True)
    await summary_service.SummaryService.wait(runtime.session.stream_id)
    await runtime.rotate(True)
    assert summarize.await_count == 1
    assert runtime.session.history_summary == ""


@pytest.mark.parametrize("existing_diary", ["", "已有日记"])
def test_diary_disabled_does_not_schedule_or_modify_context(
    monkeypatch: pytest.MonkeyPatch, existing_diary: str,
) -> None:
    """关闭日记时，即使满足生成条件也保留当前会话和封存资料。"""
    config = KFCConfig()
    config.prompt.diary_enabled = False
    transcript = serialize_payloads([LLMPayload(ROLE.USER, Text("封存消息"))])
    session = KFCSession(
        user_id="user", stream_id="diary-disabled", history_summary=existing_diary,
        sealed_segments=[transcript],
    )
    stream = cast(Any, SimpleNamespace(context=SimpleNamespace(history_messages=["近期消息"])))
    before = copy.deepcopy(session.context_to_dict())

    def unexpected_task_manager(*args: Any, **kwargs: Any) -> Any:
        """调度任务即表示日记开关未被遵守。"""
        pytest.fail("日记关闭时仍尝试后台调度")

    monkeypatch.setattr(summary_service.task_api, "create_task", unexpected_task_manager)
    assert not summary_service.SummaryService.maybe_schedule_compression(
        session, config, stream, transcript, 1, [],
    )
    assert session.context_to_dict() == before
    assert stream.context.history_messages == ["近期消息"]


@pytest.mark.asyncio
async def test_diary_template_renders_persona_without_chat_tool_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """日记与对话共享人格来源，但仅日记模板排除工具输出协议。"""
    personality = SimpleNamespace(
        nickname="星野", alias_names=["小星"], personality_core="认真", personality_side="偶尔害羞",
        identity="旅人", background_story="我曾和朋友一起远行很久，留下很多回忆。",
        reply_style="简洁自然", safety_guidelines=["尊重隐私"],
        negative_behaviors=["不得编造事实"],
    )
    templates: dict[str, PromptTemplate] = {}

    def register_template(
        name: str, template: str, policies: dict[str, Any]
    ) -> PromptTemplate:
        registered = PromptTemplate(name=name, template=template, policies=policies)
        templates[name] = registered
        return registered

    monkeypatch.setattr(
        prompt_modules, "get_core_config", lambda: SimpleNamespace(personality=personality)
    )
    monkeypatch.setattr(prompt_modules, "get_or_create", register_template)
    monkeypatch.setattr(
        renderer, "get_template", lambda name: templates[name].clone()
    )
    prompt_modules.register_kfc_prompts()
    stream = cast(Any, SimpleNamespace(
        platform="qq", chat_type="private", bot_id="bot", stream_id="test",
        stream_name="测试对话", bot_nickname="测试昵称",
    ))
    diary = await renderer.build_diary_system_prompt(stream)
    chat = await renderer.build_system_prompt(stream)

    for expected in (
        "星野", "小星", "认真", "偶尔害羞", "旅人", "远行很久",
        "简洁自然", "尊重隐私", "不得编造事实",
    ):
        assert expected in diary
    assert "不执行" in diary or "不得覆盖" in diary
    assert "只输出日记正文" in diary
    assert "严禁在文本区域输出任何内容" not in diary
    assert "action-kfc_reply" not in diary
    assert "严禁在文本区域输出任何内容" in chat
    assert "<transport_context>" not in diary
    assert (
        "<transport_context>\n- 对话：测试对话\n- 平台：qq\n- 聊天类型：private\n"
        "- 我在这里的昵称：测试昵称\n- 我的平台 ID：bot\n</transport_context>"
    ) in chat


@pytest.mark.asyncio
async def test_diary_template_missing_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模板未注册时禁止发送无人设和日记规范的请求。"""
    monkeypatch.setattr(renderer, "get_template", lambda name: None)
    stream = cast(Any, SimpleNamespace(
        platform="qq", chat_type="private", bot_id="bot", stream_id="test"
    ))
    with pytest.raises(ValueError, match="日记系统提示词未注册"):
        await renderer.build_diary_system_prompt(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_rotation_commits_old_turn_and_rebuilds_from_latest(
    monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """封存与重建原子交接；保存失败时不修改权威会话状态。"""
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    payloads = [
        LLMPayload(ROLE.USER, Text("old question")),
        LLMPayload(ROLE.ASSISTANT, Text("old answer")),
        LLMPayload(ROLE.USER, Text("current question")),
    ]
    session = KFCSession(user_id="u", stream_id="s")
    session.context_snapshot = serialize_payloads(payloads)
    session.completed_context_length = 2
    original = session.context_snapshot
    store = _Store(fail=fail)
    chatter = SimpleNamespace(session_store=store)

    async def rebuild(*args: Any, persist_snapshot: bool) -> Any:
        """仅构建候选，由轮换流程统一保存。"""
        assert not persist_snapshot
        candidate = args[3]
        assert candidate.context_snapshot is not original
        return SimpleNamespace(payloads=deserialize_snapshot(candidate.context_snapshot)), {"tool": object()}

    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    operation = context_rotation._commit_rotation(
        cast(Any, chatter), cast(Any, SimpleNamespace()), KFCConfig(), session,
        [{"model_identifier": "gpt-4", "max_context": 1000}], [],
        serialize_payloads(payloads), 2, "", [serialize_payloads(payloads[:2])], 2,
    )
    if fail:
        with pytest.raises(OSError, match="disk full"):
            await operation
        assert session.context_snapshot == original
        assert session.sealed_segments == []
        return

    rebuilt, tools, rotated = await operation
    assert rotated and "tool" in tools
    assert len(store.saved) == 1
    assert [entry["role"] for entry in cast(Any, store.saved[0]["sealed_segments"])[0]] == [
        "user", "assistant"
    ]
    assert len(rebuilt.payloads) == 1
    assert rebuilt.payloads[0].content == [Text("current question")]


@pytest.mark.asyncio
async def test_rotation_keeps_closed_tool_segment_in_current_turn(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """工具调用和回执留在活动回合；旧完整回合仍能先封存。"""
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    session = KFCSession(user_id="u", stream_id="s")
    session.completed_context_length = 2
    store = _Store()
    payloads = [
        LLMPayload(ROLE.USER, Text("old question")),
        LLMPayload(ROLE.ASSISTANT, Text("old answer")),
        LLMPayload(ROLE.USER, Text("current question")),
        LLMPayload(ROLE.ASSISTANT, ToolCall(id="c1", name="lookup", args={})),
        LLMPayload(ROLE.TOOL_RESULT, ToolResult(value="result", call_id="c1", name="lookup")),
    ]

    async def rebuild(*args: Any, persist_snapshot: bool) -> Any:
        """恢复活动工具段，不提前写入候选会话。"""
        assert not persist_snapshot
        return SimpleNamespace(payloads=deserialize_snapshot(args[3].context_snapshot)), {}

    monkeypatch.setattr(context_rotation, "build_initial_request", rebuild)
    _, _, rotated = await context_rotation._commit_rotation(
        cast(Any, SimpleNamespace(session_store=store)), cast(Any, SimpleNamespace()),
        KFCConfig(), session, [{"model_identifier": "gpt-4", "max_context": 1000}], [],
        serialize_payloads(payloads), 2, "", [serialize_payloads(payloads[:2])], 2,
    )
    assert rotated
    assert len(session.sealed_segments) == 1
    assert session.context_snapshot is not None
    assert [entry["role"] for entry in session.context_snapshot] == [
        "user", "assistant", "tool_result"
    ]


@pytest.mark.asyncio
async def test_rotation_refuses_unpaired_tool_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """活动回合的工具调用未配对时，不得持久化一个会被恢复逻辑裁掉的尾部。"""
    monkeypatch.setattr(context_rotation, "should_rotate", lambda *args: True)
    session = KFCSession(user_id="u", stream_id="s")
    session.completed_context_length = 2
    store = _Store()
    payloads = [
        LLMPayload(ROLE.USER, Text("old question")),
        LLMPayload(ROLE.ASSISTANT, Text("old answer")),
        LLMPayload(ROLE.USER, Text("current question")),
        LLMPayload(ROLE.ASSISTANT, ToolCall(id="c1", name="lookup", args={})),
    ]
    with pytest.raises(ValueError, match="未闭合工具段"):
        await context_rotation._commit_rotation(
            cast(Any, SimpleNamespace(session_store=store)),
            cast(Any, SimpleNamespace()), KFCConfig(), session,
            [{"model_identifier": "gpt-4", "max_context": 1000}], [],
            serialize_payloads(payloads), 2, "", [serialize_payloads(payloads[:2])], 2,
        )
    assert store.saved == []
    assert session.sealed_segments == []


@pytest.mark.asyncio
async def test_minimum_model_budget_rotates_and_never_trims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """按最小回退窗口提前轮换，超限时拒绝静默丢掉历史。"""
    models = [
        {"model_identifier": "small", "max_context": 100},
        {"model_identifier": "large", "max_context": 300},
    ]
    payloads = [LLMPayload(ROLE.USER, Text("一整条原话"))]
    monkeypatch.setattr(context_budget, "count_payload_tokens", lambda *args, **kwargs: 85)
    assert context_budget.should_rotate(payloads, models)

    monkeypatch.setattr(context_budget, "count_payload_tokens", lambda *args, **kwargs: 101)
    manager = context_budget.KFCContextManager()
    with pytest.raises(ValueError, match="超出模型预算"):
        await manager.prepare_payloads_for_model(payloads, models[0])
    assert len(payloads) == 1
