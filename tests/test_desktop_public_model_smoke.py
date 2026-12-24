import logging

import pytest
from desktop.scripts.smoke_backend import (
    _assert_public_model_status,
    _report_backend_log,
    summarize_backend_log,
)

# Lines of a real Windows build. Its backend writes Chinese as escapes.
SLOW_FLUSH = r"2026-12-23 14:03:24,926 [src.agent.session] WARNING: [IO] flush_all \u6162\u5237\u76d8: dirty_sessions=2, \u8017\u65f6=3.55s"
SAVE_FAILED = r"2026-12-23 14:03:23,915 [session.15e7d3ee] ERROR: \u4fdd\u5b58\u4f1a\u8bdd\u5931\u8d25: [Errno 9] Bad file descriptor"
LOOP_STOPPED = r"2026-12-23 14:03:24,928 [session.220b4fd6] INFO: \u6d88\u8d39\u5faa\u73af\u5df2\u505c\u6b62"
TRACEBACK = [
    "Traceback (most recent call last):",
    r'  File "src\session_index\sync.py", line 186, in persist_source',
    "OSError: [Errno 9] Bad file descriptor",
]


def test_first_run_public_model_can_wait_for_explicit_activation():
    _assert_public_model_status({"state": "unavailable", "ui": {"service_enabled": True}, "header_status": {"visible": True}})


def test_packaging_rejects_platform_disabled_public_plugin():
    with pytest.raises(RuntimeError, match="桌面平台不可用"):
        _assert_public_model_status({"state": "disabled", "last_error": "unsupported platform", "ui": {"service_enabled": True}, "header_status": {"visible": True}})


def test_packaging_rejects_missing_public_header():
    with pytest.raises(RuntimeError, match="状态入口"):
        _assert_public_model_status({"state": "unavailable", "header_status": None})


def test_log_summary_lists_warnings_and_silences():
    summary = summarize_backend_log("\n".join([SAVE_FAILED, *TRACEBACK, SLOW_FLUSH, LOOP_STOPPED]))

    assert summary == [
        "后端日志共 6 行，WARNING 及以上 2 条",
        "  2026-12-23 14:03:23,915 [session.15e7d3ee] ERROR: 保存会话失败: [Errno 9] Bad file descriptor",
        "  2026-12-23 14:03:24,926 [src.agent.session] WARNING: [IO] flush_all 慢刷盘: dirty_sessions=2, 耗时=3.55s",
        "后端日志相邻两行的最大间隔 1.011 秒：2026-12-23 14:03:23.915 到 2026-12-23 14:03:24.926",
        "超过 0.9 秒的间隔 1 处",
        "  1.011 秒：2026-12-23 14:03:23.915 到 2026-12-23 14:03:24.926",
    ]


def test_log_summary_limits_the_listed_silences():
    lines = [f"2026-12-23 14:03:{second:02d},000 [src] INFO: x" for second in range(24)]
    summary = summarize_backend_log("\n".join(lines))

    assert summary[2] == "超过 0.9 秒的间隔 23 处"
    assert len(summary) == 3 + 20 + 1
    assert summary[-1] == "  另有 3 处未列出"


def test_log_summary_says_when_no_silence_is_long():
    summary = summarize_backend_log(f"{SLOW_FLUSH}\n{LOOP_STOPPED}")

    assert summary[-1] == "没有超过 0.9 秒的间隔"


def test_log_summary_keeps_escapes_that_are_not_characters():
    summary = summarize_backend_log(r"2026-12-23 14:03:24,926 [src] ERROR: \u4fdd \ud83d\uDE00 \u12 \uzzzz \x41 \u")

    assert summary[1] == r"  2026-12-23 14:03:24,926 [src] ERROR: 保 \ud83d\uDE00 \u12 \uzzzz \x41 \u"


@pytest.mark.parametrize("text", ["", "\n".join(TRACEBACK), "2026-99-99 14:03:24,926 [src] INFO: x\n" * 2])
def test_log_summary_without_usable_timestamps(text):
    summary = summarize_backend_log(text)

    assert summary[0].endswith("WARNING 及以上 0 条")
    assert summary[1:] == ["后端日志里带时间戳的行不足两条，没有间隔可算"]


def test_log_summary_limits_the_listed_warnings():
    summary = summarize_backend_log("\n".join([SLOW_FLUSH + "x" * 400] * 63))

    assert summary[0] == "后端日志共 63 行，WARNING 及以上 63 条"
    assert len(summary) == 1 + 60 + 3
    assert all(len(line) == 2 + 300 for line in summary[1:61])
    assert summary[61] == "  另有 3 条未列出"


def test_log_report_survives_undecodable_bytes_and_a_missing_log(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="desktop.smoke_backend")
    log = tmp_path / "backend.log"
    log.write_bytes(b"\xff\xfe\x00\n" + SLOW_FLUSH.encode() + b" \xb1\n")
    _report_backend_log(log)
    _report_backend_log(tmp_path / "missing.log")

    assert "WARNING 及以上 1 条" in caplog.messages[0]
    assert caplog.messages[-1].startswith("读不到后端日志")
