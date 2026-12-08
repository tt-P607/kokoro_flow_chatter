"""KFC 上下文快照序列化与恢复测试。"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from plugins.kokoro_flow_chatter.snapshot import (  # noqa: E402
    capture_snapshot,
    deserialize_snapshot,
    serialize_payloads,
)
from src.app.plugin_system.types import (  # noqa: E402
    Audio,
    Image,
    LLMPayload,
    ROLE,
    Text,
    ToolCall,
    ToolResult,
)
from src.kernel.llm.payload import ReasoningText  # noqa: E402


def _text_of(payload: LLMPayload) -> str:
    """提取 payload 内全部文本片段。"""
    content = payload.content
    if not isinstance(content, list):
        content = [content]
    return "".join(
        part.text for part in content if isinstance(part, (Text, ReasoningText))
    )


def test_serialize_round_trip_preserves_all_parts() -> None:
    """round-trip 应保留全部内容类型与字段。"""
    payloads = [
        LLMPayload(
            ROLE.USER,
            Text("你好"),
        ),
        LLMPayload(
            ROLE.ASSISTANT,
            [
                ReasoningText("内心推理", signature="sig-1"),
                Text("回复文本"),
                ToolCall(id="c1", name="action-kfc_reply", args={"content": ["hi"]}),
            ],
        ),
        LLMPayload(
            ROLE.TOOL_RESULT,
            ToolResult(value={"ok": True}, call_id="c1", name="action-kfc_reply"),
        ),
        LLMPayload(
            ROLE.USER,
            [Text("新消息"), Image("aGVsbG8="), Audio("YXVkaW8=", format="mp3")],
        ),
    ]
    entries = serialize_payloads(payloads)
    restored = deserialize_snapshot(entries)
    assert restored is not None
    assert len(restored) == 4
    assert [payload.role for payload in restored] == [
        ROLE.USER,
        ROLE.ASSISTANT,
        ROLE.TOOL_RESULT,
        ROLE.USER,
    ]
    assert _text_of(restored[0]) == "你好"
    assert _text_of(restored[1]) == "内心推理回复文本"
    assert isinstance(restored[1].content, list)
    tool_calls = [
        part for part in restored[1].content if isinstance(part, ToolCall)
    ]
    assert len(tool_calls) == 1
    assert tool_calls[0].id == "c1"
    assert tool_calls[0].args == {"content": ["hi"]}
    tool_results = [
        part for part in restored[2].content if isinstance(part, ToolResult)
    ]
    assert len(tool_results) == 1
    assert tool_results[0].value == {"ok": True}
    assert tool_results[0].call_id == "c1"
    assert any(isinstance(part, Image) for part in restored[3].content)
    audio = next(part for part in restored[3].content if isinstance(part, Audio))
    assert audio.format == "mp3"


def test_serialize_preserves_system_and_tool_roles() -> None:
    """SYSTEM / TOOL 稳定前缀与真实输入一起保留。"""
    entries = serialize_payloads(
        [
            LLMPayload(ROLE.SYSTEM, Text("系统提示")),
            LLMPayload(ROLE.TOOL, Text("工具声明")),
            LLMPayload(ROLE.USER, Text("真实消息")),
        ]
    )
    assert [entry["role"] for entry in entries] == ["system", "tool", "user"]


def test_serialize_preserves_system_reminder_in_user() -> None:
    """混有提醒的 User 正文原样保存。"""
    entries = serialize_payloads(
        [
            LLMPayload(
                ROLE.USER,
                Text("<system_reminder>\n提示内容\n</system_reminder>\n真实内容"),
            )
        ]
    )
    parts = entries[0]["content"]
    text = "".join(str(part.get("text", "")) for part in parts)
    assert text == "<system_reminder>\n提示内容\n</system_reminder>\n真实内容"


def test_snapshot_drops_transient_text_but_keeps_mixed_user_content() -> None:
    """临时 Text 不入快照，普通文本与媒体仍按原顺序保留。"""
    payloads = [
        LLMPayload(
            ROLE.USER,
            [
                Text("正文"),
                Text("本轮临时提醒", transient=True),
                Image("aGVsbG8="),
                Text("正文尾部"),
            ],
        )
    ]

    snapshot = capture_snapshot(payloads)
    assert snapshot == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "正文"},
                {"type": "image", "data": "aGVsbG8=", "mime_type": "image/png"},
                {"type": "text", "text": "正文尾部"},
            ],
        }
    ]
    restored = deserialize_snapshot(snapshot)
    assert restored is not None
    assert [
        (type(part), getattr(part, "text", getattr(part, "value", None)))
        for part in restored[0].content
    ] == [
        (Text, "正文"),
        (Image, "aGVsbG8="),
        (Text, "正文尾部"),
    ]
    assert all(
        not part.transient for part in restored[0].content if isinstance(part, Text)
    )


def test_legacy_background_deduplication_keeps_mixed_content() -> None:
    """六份相同旧背景只留一份，混合内容、媒体及闪回不被删除。"""
    background = Text("【动态背景】\n\n以下为融合了聊天记录与你内心活动的时间线：\n[2026-01-01 12:00:00] 用户说：旧消息")
    flashback = Text("<system_reminder>\n[engram_memory_flashback_example]\nold-body\n</system_reminder>")
    mixed = Text(background.text + "\n真实原话，没有时间线前缀")
    payloads = [LLMPayload(ROLE.USER, background) for _ in range(5)]
    payloads.append(LLMPayload(ROLE.USER, [background, Image("aGVsbG8="), Text("real-input"), flashback, mixed]))
    restored = deserialize_snapshot(capture_snapshot(payloads))
    assert restored is not None
    assert [payload.content for payload in restored] == [[background], [Image("aGVsbG8="), Text("real-input"), flashback, mixed]]


def test_snapshot_roundtrip_preserves_tool_schema_and_attachments() -> None:
    """声明与回执附件不被降级为文本或丢弃。"""
    class SyntheticTool:
        """提供离线工具 schema。"""

        @staticmethod
        def to_schema() -> dict[str, object]:
            """返回稳定的合成声明。"""
            return {"type": "function", "function": {"name": "synthetic_tool", "parameters": {"type": "object"}}}

    payloads = [
        LLMPayload(ROLE.SYSTEM, Text("system")), LLMPayload(ROLE.TOOL, SyntheticTool),
        LLMPayload(ROLE.USER, Text("input")),
        LLMPayload(ROLE.ASSISTANT, ToolCall("call", "synthetic_tool", {})),
        LLMPayload(ROLE.TOOL_RESULT, ToolResult({"done": [1, 2]}, call_id="call", attachments=(Image("aGVsbG8="),))),
    ]
    restored = deserialize_snapshot(capture_snapshot(payloads))
    assert restored is not None
    assert restored[1].content[0].to_schema() == SyntheticTool.to_schema()
    assert restored[4].content == payloads[4].content


def test_capture_snapshot_none_on_empty() -> None:
    """无可捕获内容时返回 None。"""
    assert capture_snapshot([]) is None


def test_round_trip_preserves_empty_text_and_reminder_verbatim() -> None:
    """空文本、提醒与闪回原文逐 part 原样往返。"""
    texts = ["", "  <system_reminder>\n原始提醒\n</system_reminder>\n", "\n闪回原文  "]
    snapshot = capture_snapshot([LLMPayload(ROLE.USER, [Text(text) for text in texts])])

    assert snapshot == [
        {"role": "user", "content": [{"type": "text", "text": text} for text in texts]}
    ]
    restored = deserialize_snapshot(snapshot)
    assert restored is not None
    assert [part.text for part in restored[0].content if isinstance(part, Text)] == texts


def test_capture_snapshot_keeps_user_head() -> None:
    """长原话链的快照不丢弃前缀。"""
    payloads = []
    for index in range(10):
        payloads.append(LLMPayload(ROLE.USER, Text(f"u{index}")))
        payloads.append(LLMPayload(ROLE.ASSISTANT, Text(f"a{index}")))
    snapshot = capture_snapshot(payloads)
    assert snapshot is not None
    assert len(snapshot) == len(payloads)
    assert snapshot[0]["role"] == "user"


def test_capture_snapshot_retains_leading_non_user() -> None:
    """快照层不自行修补或裁剪原始链。"""
    snapshot = capture_snapshot([
        LLMPayload(ROLE.ASSISTANT, Text("孤立")),
        LLMPayload(ROLE.USER, Text("u")),
    ])
    assert snapshot is not None
    assert snapshot[0]["role"] == "assistant"


def test_deserialize_drops_unpaired_tail_tool_calls() -> None:
    """尾部未配对的 assistant(tool_calls) 悬挂段应被丢弃，避免发送时校验失败。"""
    entries = [
        {"role": "user", "content": [{"type": "text", "text": "u"}]},
        {"role": "assistant", "content": [{"type": "tool_call", "id": "c1", "name": "x", "args": {}}]},
    ]
    restored = deserialize_snapshot(entries)
    assert restored is not None
    assert len(restored) == 1
    assert restored[0].role == ROLE.USER


def test_deserialize_returns_none_on_empty_or_dirty() -> None:
    """空快照或无法还原为合法链时返回 None。"""
    assert deserialize_snapshot(None) is None
    assert deserialize_snapshot([]) is None
    assert deserialize_snapshot([{"role": "assistant", "content": []}]) is None


def test_deserialize_restores_audio_and_reasoning_redacted() -> None:
    """音频与带 redacted_data 的推理应完整还原。"""
    entries = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "带音频"},
                {"type": "audio", "data": "YXVkaW8="},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "reasoning", "text": "", "redacted_data": "REDACTED"}],
        },
    ]
    restored = deserialize_snapshot(entries)
    assert restored is not None
    assert any(isinstance(part, Audio) for part in restored[0].content)
    audio = next(part for part in restored[0].content if isinstance(part, Audio))
    assert audio.format == "wav"
    reasoning = [
        part for part in restored[1].content if isinstance(part, ReasoningText)
    ]
    assert reasoning and reasoning[0].redacted_data == "REDACTED"


def test_capture_snapshot_and_deserialize_round_trip() -> None:
    """capture + deserialize 整链 round-trip 合法。"""
    payloads = [
        LLMPayload(ROLE.USER, Text("第一轮")),
        LLMPayload(ROLE.ASSISTANT, [ReasoningText("想了一下"), Text("回复1")]),
        LLMPayload(
            ROLE.USER,
            Text("<system_reminder>\n动态注入\n</system_reminder>\n第二轮"),
        ),
        LLMPayload(
            ROLE.ASSISTANT,
            [
                ToolCall(id="c2", name="action-do_nothing", args={}),
            ],
        ),
        LLMPayload(
            ROLE.TOOL_RESULT,
            ToolResult(value="已选择不回复", call_id="c2", name="action-do_nothing"),
        ),
        LLMPayload(ROLE.ASSISTANT, Text("好的")),
    ]
    snapshot = capture_snapshot(payloads)
    assert snapshot is not None
    restored = deserialize_snapshot(snapshot)
    assert restored is not None
    roles = [payload.role for payload in restored]
    assert roles[0] == ROLE.USER
    assert roles[-1] == ROLE.ASSISTANT
    # reminder 已剥离
    assert "system_reminder" not in _text_of(restored[1])


def test_restore_chain_keeps_dynamic_user_and_snapshot_history() -> None:
    """快照恢复拼接：最新动态 USER 为链头，快照完整历史接其后。

    这等价于 ``context_builder`` 的拼接语义（动态 USER 含最新日记总结，
    快照历史含真实用户消息与 bot 回复），确保两者都不丢失。
    """
    snapshot = capture_snapshot(
        [
            LLMPayload(ROLE.USER, Text("[新消息]\n你好")),
            LLMPayload(ROLE.ASSISTANT, Text("回复")),
        ],
    )
    restored = deserialize_snapshot(snapshot)
    assert restored is not None

    dynamic_user = LLMPayload(
        ROLE.USER,
        Text("[通道]\n\n---\n\n【日记总结】今天很开心。\n\n---\n\n[历史叙事]"),
    )
    final_chain = [dynamic_user, *restored]

    joined = "\n".join(_text_of(p) for p in final_chain)
    # 最新日记总结在链中（不再被快照覆盖）
    assert "【日记总结】今天很开心。" in joined
    # 快照历史完整保留
    assert "你好" in joined
    assert "回复" in joined
    # 首条为 USER，快照首条 USER 也保留（不丢首轮真实消息）
    assert final_chain[0].role == ROLE.USER
    assert final_chain[1].role == ROLE.USER
