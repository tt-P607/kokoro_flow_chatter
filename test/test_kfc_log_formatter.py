"""KFC 决策面板与调试日志格式化测试。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import plugins.kokoro_flow_chatter.debug.log_formatter as log_formatter  # noqa: E402
import plugins.kokoro_flow_chatter.execution.decision_executor as decision_executor  # noqa: E402
from plugins.kokoro_flow_chatter.config import KFCConfig  # noqa: E402
from plugins.kokoro_flow_chatter.debug import (  # noqa: E402
    build_kfc_decision_panel,
    log_kfc_result,
    print_kfc_decision_panel,
)
from plugins.kokoro_flow_chatter.execution.decision_executor import (  # noqa: E402
    execute_decision_draft,
)
from plugins.kokoro_flow_chatter.models import (  # noqa: E402
    DO_NOTHING,
    KFC_REPLY,
    KFC_VOICE_REPLY,
    ToolCallResult,
)
from plugins.kokoro_flow_chatter.protocol.tool_call_adapter import (  # noqa: E402
    build_decision_draft,
)
from src.app.plugin_system.types import ToolCall  # noqa: E402


def _render_plain(title: str, body: str) -> str:
    """用 Rich 实际渲染面板并返回纯文本，验证所有 markup 合法可解析。"""
    renderable = Text.from_markup(body)
    console = Console(record=True, width=100, force_terminal=False)
    console.print(Panel(renderable, title=title, border_style="magenta"))
    return console.export_text()


def test_build_panel_renders_reply_reasoning_and_kfc_metadata() -> None:
    """完整文本回复回合应展示聊天流、心情、等待、模型思考、内心想法、预期反应与分段消息。"""
    chat_stream = SimpleNamespace(stream_id="stream-1234567890", stream_name="测试好友")
    call = ToolCall(
        id="call-1",
        name="action-kfc_reply",
        args={
            "content": ["第一条消息", "第二条消息"],
            "thought": "顺着对方的话接一句，气氛很轻松",
            "mood": "开心",
            "expected_reaction": "对方继续聊细节",
            "max_wait_seconds": 180,
            "reply_to": "msg-42",
        },
    )
    response = SimpleNamespace(
        reasoning_content="先判断对方语气轻松，拆成两条短消息更自然。",
        message="",
        call_list=[call],
    )

    title, body = build_kfc_decision_panel(chat_stream, response)
    rendered = _render_plain(title, body)

    assert "KFC 心流决策 · 测试好友" in rendered
    assert "聊天流：测试好友" in rendered
    assert "心情：开心" in rendered
    assert "等待：180s" in rendered
    assert "思考：" in rendered
    assert "先判断对方语气轻松，拆成两条短消息更自然。" in rendered
    assert "内心想法：" in rendered
    assert "顺着对方的话接一句，气氛很轻松" in rendered
    assert "预期反应：对方继续聊细节" in rendered
    assert "独白：" not in rendered
    assert "action-kfc_reply | 引用 msg-42" in rendered
    assert "[1/2] 第一条消息" in rendered
    assert "[2/2] 第二条消息" in rendered


def test_build_panel_renders_voice_do_nothing_wait_proactive_and_tools() -> None:
    """语音回复、不回复、等待、预约、备忘与第三方工具均应清晰渲染。"""
    chat_stream = SimpleNamespace(stream_id="abcdef123456", stream_name="")
    calls = [
        ToolCall(
            id="c1",
            name="action-kfc_voice_reply",
            args={
                "content": "慢慢说，我在听呢",
                "voice_style": "温柔",
                "speed": 1.0,
                "thought": "通话里直接轻声安抚",
                "mood": "温和",
                "expected_reaction": "继续倾诉",
                "max_wait_seconds": 0,
            },
        ),
        ToolCall(id="c2", name="action-do_nothing", args={}),
        ToolCall(id="c3", name="action-pass_and_wait", args={}),
        ToolCall(
            id="c4",
            name="action-schedule_proactive",
            args={"delay_minutes": 60, "reason": "一小时后问问吃饭没"},
        ),
        ToolCall(
            id="c5",
            name="action-schedule_proactive",
            args={"delay_minutes": 0},
        ),
        ToolCall(
            id="c6",
            name="action-kfc_memo",
            args={"content": "周六有空", "expire_hours": 24, "reason": "审计原因"},
        ),
        ToolCall(
            id="c7",
            name="tool-search_memory",
            args={"query": "周末计划", "limit": 5, "reason": "需要查记忆"},
        ),
    ]
    response = SimpleNamespace(
        reasoning_content="",
        message="一段伴随工具调用的独白",
        call_list=calls,
    )

    title, body = build_kfc_decision_panel(chat_stream, response)
    rendered = _render_plain(title, body)

    assert "KFC 心流决策 · abcdef12" in rendered
    assert "等待：不等待" in rendered
    assert "思考：（无）" in rendered
    assert "独白：" in rendered
    assert "一段伴随工具调用的独白" in rendered
    assert "语音回复" in rendered
    assert "风格: 温柔" in rendered
    assert "慢慢说，我在听呢" in rendered
    assert "选择不回复" in rendered
    assert "登记等待" in rendered
    assert "预约主动发起" in rendered
    assert "60 分钟后：一小时后问问吃饭没" in rendered
    assert "取消主动预约" in rendered
    assert "action-kfc_memo" in rendered
    assert "周六有空" in rendered
    assert "tool-search_memory" in rendered
    assert "query: 周末计划" in rendered
    assert "审计原因" not in rendered
    assert "需要查记忆" not in rendered


def test_build_panel_tool_only_turn_omits_control_metadata() -> None:
    """纯第三方工具续轮回合应展示模型思考与工具参数，不伪造心情或等待状态。"""
    chat_stream = SimpleNamespace(stream_id="tool-stream-999")
    call = ToolCall(
        id=None,
        name="tool-web_search",
        args={"query": "今日天气"},
    )
    response = SimpleNamespace(
        reasoning_content="需要查一下天气再回答。",
        message="",
        call_list=[call],
    )

    title, body = build_kfc_decision_panel(chat_stream, response)
    rendered = _render_plain(title, body)

    assert "聊天流：tool-str" in rendered
    assert "心情：" not in rendered
    assert "等待：" not in rendered
    assert "内心想法：" not in rendered
    assert "需要查一下天气再回答。" in rendered
    assert "tool-web_search (query: 今日天气)" in rendered
    assert call.id is None


def test_build_panel_escapes_rich_markup_in_dynamic_text() -> None:
    """用户昵称、思考与正文中的方括号内容必须安全转义，不能破坏 Rich 渲染。"""
    chat_stream = SimpleNamespace(
        stream_id="markup-1",
        stream_name="[Admin] 昵称[测试",
    )
    call = ToolCall(
        id="m1",
        name="action-kfc_reply",
        args={
            "content": ["收到[图片]啦", "[bold red]不是标签[/bold red]"],
            "thought": "看到[表情包]和[未闭合括号",
            "mood": "[开心]",
            "expected_reaction": "回个[ok]",
            "max_wait_seconds": 30,
        },
    )
    response = SimpleNamespace(
        reasoning_content="解析 [system] 与 [未闭合",
        message="[tag] 正文",
        call_list=[call],
    )

    title, body = build_kfc_decision_panel(chat_stream, response)
    rendered = _render_plain(title, body)

    assert "[Admin] 昵称[测试" in rendered
    assert "解析 [system] 与 [未闭合" in rendered
    assert "看到[表情包]和[未闭合括号" in rendered
    assert "[bold red]不是标签[/bold red]" in rendered
    assert "[bold #F5C2E7]" not in rendered


def test_print_kfc_decision_panel_respects_config_and_call_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """关闭 show_response 或无调用列表时跳过渲染；开启时输出 magenta 面板与 debug 摘要。"""
    panel_mock = Mock()
    debug_mock = Mock()
    monkeypatch.setattr(
        log_formatter,
        "logger",
        SimpleNamespace(print_panel=panel_mock, debug=debug_mock),
    )

    chat_stream = SimpleNamespace(stream_id="s1", stream_name="好友A")
    response = SimpleNamespace(
        reasoning_content="推理",
        message="",
        call_list=[ToolCall(id="1", name="action-do_nothing", args={"thought": "先不回"})],
    )

    hidden_cfg = KFCConfig()
    hidden_cfg.debug.show_response = False
    print_kfc_decision_panel(chat_stream, response, hidden_cfg)
    panel_mock.assert_not_called()
    debug_mock.assert_not_called()

    shown_cfg = KFCConfig()
    shown_cfg.debug.show_response = True
    empty_response = SimpleNamespace(reasoning_content="推理", message="", call_list=[])
    print_kfc_decision_panel(chat_stream, empty_response, shown_cfg)
    panel_mock.assert_not_called()

    print_kfc_decision_panel(chat_stream, response, shown_cfg)
    panel_mock.assert_called_once()
    _, kwargs = panel_mock.call_args
    assert kwargs["title"] == "[bold #F5C2E7]KFC 心流决策 · 好友A[/bold #F5C2E7]"
    assert kwargs["border_style"] == "#D988A6"
    debug_mock.assert_called_once()
    assert "stream=好友A" in debug_mock.call_args.args[0]


def test_log_kfc_result_uses_decision_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    """兼容入口 log_kfc_result 也应通过面板输出并支持语音回复。"""
    panel_mock = Mock()
    monkeypatch.setattr(
        log_formatter,
        "logger",
        SimpleNamespace(print_panel=panel_mock),
    )
    config = KFCConfig()
    result = ToolCallResult(
        thought="打个招呼",
        mood="愉快",
        expected_reaction="回招呼",
        max_wait_seconds=60.0,
        actions=[
            {"type": KFC_REPLY, "content": ["早呀"]},
            {"type": KFC_VOICE_REPLY, "content": ["语音早呀"], "voice_style": "元气"},
            {"type": DO_NOTHING},
        ],
    )

    log_kfc_result(result, config)
    panel_mock.assert_called_once()
    body = panel_mock.call_args.args[0]
    rendered = _render_plain(panel_mock.call_args.kwargs["title"], body)
    assert "打个招呼" in rendered
    assert "早呀" in rendered
    assert "语音早呀" in rendered
    assert "选择不回复" in rendered


def test_decision_executor_omits_placeholder_reason_when_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """执行层日志对无 reason 参数的控制动作不应再输出“未提供原因”。"""
    info_mock = Mock()
    monkeypatch.setattr(
        decision_executor,
        "logger",
        SimpleNamespace(info=info_mock, debug=Mock(), warning=Mock()),
    )

    draft = build_decision_draft(
        [
            ToolCall(
                id="c1",
                name="action-kfc_reply",
                args={"content": ["你好"], "thought": "打招呼"},
            ),
            ToolCall(
                id="c2",
                name="action-schedule_proactive",
                args={"delay_minutes": 30, "reason": "半小时后继续聊"},
            ),
        ]
    )
    response = SimpleNamespace(payloads=[], add_payload=lambda p: None)
    config = KFCConfig()
    config.reply.typing_chars_per_sec = 0.0

    async def _send_reply(
        _content: str, _cfg: KFCConfig, _msg: Any, _reply_to: str
    ) -> bool:
        return True

    async def _run_tools(
        calls: list[Any], _resp: Any, _usables: Any, _msg: Any
    ) -> list[tuple[bool, bool]]:
        return [(True, True) for _ in calls]

    asyncio.run(
        execute_decision_draft(
            draft,
            response,
            cast(Any, {}),
            None,
            config,
            execute_reply_fn=_send_reply,
            run_tool_call_fn=_run_tools,
        )
    )

    logged_messages = [call.args[0] for call in info_mock.call_args_list]
    assert "LLM 调用 action-kfc_reply" in logged_messages
    assert all("未提供原因" not in msg for msg in logged_messages)
    assert "LLM 调用 action-schedule_proactive，原因: 半小时后继续聊" in logged_messages
