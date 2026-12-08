"""上下文压力触发的后台日记任务与待交接结果。"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from src.app.plugin_system.api import task_api
from src.app.plugin_system.api.log_api import get_logger

from ..diary_compressor import SnapshotSummary, SummaryConfigurationError, summarize_snapshot

if TYPE_CHECKING:
    from src.app.plugin_system.types import ChatStream

    from ..config import KFCConfig
    from ..session import KFCSession

logger = get_logger("kfc_summary")


@dataclass
class SummaryState:
    """一批快照、来源版本、后台任务和尚未提交的日记。"""

    session: KFCSession
    snapshot: list[dict[str, Any]]
    cutoff: int
    history_summary: str
    sealed_segments: list[list[dict[str, Any]]]
    task_info: task_api.TaskInfo | None = None
    summary: SnapshotSummary | None = None
    failed: bool = False
    permanent_error: bool = False
    new_input_pending: bool = False

    @property
    def running(self) -> bool:
        """后台任务是否尚未完成。"""
        return self.task_info is not None and not self.task_info.is_done()


class SummaryService:
    """每流只运行一个整理任务，成功结果由主循环统一交接。"""

    _states: ClassVar[dict[str, SummaryState]] = {}

    @classmethod
    def get(cls, session: KFCSession) -> SummaryState | None:
        """读取当前会话的任务；重新加载的会话不接收旧任务结果。"""
        state = cls._states.get(session.stream_id)
        if state is not None and state.session is not session:
            cls.discard(session.stream_id)
            return None
        return state

    @classmethod
    def maybe_schedule_compression(
        cls,
        session: KFCSession,
        config: KFCConfig,
        chat_stream: ChatStream,
        snapshot: list[dict[str, Any]],
        cutoff: int,
        model_set: Any,
        *,
        new_user_input: bool = False,
    ) -> bool:
        """预警后启动整理；失败批次只有新用户输入才能重新获得三次尝试。"""
        if not config.prompt.diary_enabled or not cutoff:
            return False
        previous = cls.get(session)
        if previous is not None:
            previous.new_input_pending |= new_user_input
            if previous.running or previous.summary or previous.permanent_error:
                return False
            if not previous.new_input_pending:
                return False
        state = SummaryState(
            session, deepcopy(snapshot), cutoff, session.history_summary,
            deepcopy(session.sealed_segments),
        )
        cls._states[session.stream_id] = state

        async def run_compression() -> None:
            """只更新任务结果，生成期间不写盘、不持有会话锁。"""
            try:
                state.summary = await summarize_snapshot(
                    chat_stream, model_set, state.history_summary,
                    state.snapshot, state.cutoff, state.sealed_segments,
                )
                state.failed = state.summary is None
            except SummaryConfigurationError:
                state.failed = True
                state.permanent_error = True
                logger.error("主模型认证或配置错误，暂停该流的自动整理")
            except Exception as error:
                state.failed = True
                logger.error(f"后台整理未完成：{type(error).__name__}")

        state.task_info = task_api.create_task(
            run_compression(), name=f"kfc_compress_{session.stream_id}", daemon=True,
            metadata={"plugin": "kokoro_flow_chatter", "purpose": "history_compression", "stream_id": session.stream_id},
        )
        logger.info(f"窗口预警，开始后台整理：流 {session.stream_id[:8]}")
        return True

    @classmethod
    async def wait(cls, stream_id: str) -> None:
        """硬预算前等待已有任务，取消调用者时不误取消共享整理任务。"""
        state = cls._states.get(stream_id)
        if state is not None and state.task_info is not None and state.task_info.task is not None:
            await asyncio.shield(state.task_info.task)

    @classmethod
    async def shutdown(cls) -> int:
        """取消并等待本服务任务退出，再释放插件运行时资源。"""
        tasks = [state.task_info.task for state in cls._states.values()
                 if state.task_info is not None and state.task_info.task is not None and state.running]
        cancelled = cls.cancel_all()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                continue
        return cancelled

    @classmethod
    def discard(cls, stream_id: str) -> None:
        """交接、会话替换或卸载时清理本服务持有的任务。"""
        state = cls._states.pop(stream_id, None)
        if state is not None and state.running and state.task_info is not None:
            task_api.cancel_task(state.task_info.task_id)

    @classmethod
    def cancel_all(cls) -> int:
        """取消所有未完成任务并清除待交接结果。"""
        cancelled = sum(state.running for state in cls._states.values())
        for stream_id in tuple(cls._states):
            cls.discard(stream_id)
        return cancelled
