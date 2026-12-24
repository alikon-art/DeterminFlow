from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

import src.config as config
from src.agent import checkpoint_storage
from src.agent.checkpoint_storage import (
    CheckpointUnavailableError,
    close_checkpointer,
    get_checkpointer,
    require_checkpoint_available,
)
from src.config import load_session_checkpoint_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
SECRET = "super-secret-password"


def _child_env(updates: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "DETERMINFLOW_WORKFLOW_EXECUTOR_MODE",
        "AI_COMPANY_WORKFLOW_EXECUTOR_MODE",
        "DETERMINFLOW_DATA_DIR",
        "AI_COMPANY_DATA_DIR",
        "SESSION_CHECKPOINT_ENABLED",
        "SESSION_CHECKPOINT_BACKEND",
        "SESSION_CHECKPOINT_SQLITE_PATH",
        "SESSION_CHECKPOINT_POOL_MAX_SIZE",
        "SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS",
    ):
        env.pop(key, None)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["WORKFLOW_EXECUTOR_MODE"] = "inline"
    env.update(updates)
    return env


def _run_python(code: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.fixture(autouse=True)
def _drop_closed_checkpoint_caches():
    yield
    checkpoint_storage._discard_closed_loops()


def test_default_checkpoint_settings_are_enabled(tmp_path: Path) -> None:
    settings = load_session_checkpoint_settings(
        {},
        data_dir=tmp_path,
        executor_mode="inline",
    )

    assert settings.enabled is True
    assert settings.sqlite_path == (tmp_path / "df.sqlite").resolve()
    assert settings.pool_max_size == 4
    assert settings.pool_timeout_seconds == 5.0
    assert not settings.sqlite_path.exists()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("1", True), ("yes", True), ("on", True), ("false", False), ("0", False)],
)
def test_checkpoint_enabled_accepts_existing_boolean_words(
    tmp_path: Path,
    raw: str,
    expected: bool,
) -> None:
    settings = load_session_checkpoint_settings(
        {"SESSION_CHECKPOINT_ENABLED": raw},
        data_dir=tmp_path,
        executor_mode="inline",
    )
    assert settings.enabled is expected


# Backend, maximum connection count, numeric parsing, SQLite file paths and the
# executor-mode conflict are independent settings gates.
@pytest.mark.parametrize(
    ("updates", "executor_mode", "match"),
    [
        ({"SESSION_CHECKPOINT_BACKEND": "postgres"}, "inline", "社区版只支持 SQLite"),
        (
            {
                "SESSION_CHECKPOINT_ENABLED": "true",
                "SESSION_CHECKPOINT_POSTGRES_DSN": f"postgresql://user:{SECRET}@127.0.0.1/db",
            },
            "process",
            "社区版只支持 SQLite",
        ),
        ({"SESSION_CHECKPOINT_POOL_MAX_SIZE": "0"}, "inline", "大于 0"),
        ({"SESSION_CHECKPOINT_POOL_MAX_SIZE": "four"}, "inline", "必须是整数"),
        ({"SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS": "0"}, "inline", "大于 0"),
        ({"SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS": "-1"}, "inline", "大于 0"),
        ({"SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS": "abc"}, "inline", "必须是数字"),
        ({"SESSION_CHECKPOINT_SQLITE_PATH": ":memory:"}, "inline", "文件路径"),
        (
            {
                "SESSION_CHECKPOINT_ENABLED": "true",
                "SESSION_CHECKPOINT_BACKEND": "sqlite",
            },
            "process",
            "社区版只支持单进程执行器",
        ),
    ],
)
def test_checkpoint_settings_reject_invalid_values(
    tmp_path: Path,
    updates: dict[str, str],
    executor_mode: str,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match) as caught:
        load_session_checkpoint_settings(
            updates,
            data_dir=tmp_path,
            executor_mode=executor_mode,
        )
    assert SECRET not in str(caught.value)


def test_enabled_process_sqlite_fails_when_config_imports(tmp_path: Path) -> None:
    env = _child_env(
        {
            "SESSION_CHECKPOINT_ENABLED": "true",
            "SESSION_CHECKPOINT_BACKEND": "sqlite",
            "WORKFLOW_EXECUTOR_MODE": "process",
            "DETERMINFLOW_WORKFLOW_EXECUTOR_MODE": "process",
            "DETERMINFLOW_DATA_DIR": str(tmp_path),
        }
    )
    result = _run_python("import src.config", env)

    assert result.returncode != 0
    assert "社区版只支持单进程执行器" in result.stderr
    assert "DETERMINFLOW_WORKFLOW_EXECUTOR_MODE 改成 inline" in result.stderr
    assert SECRET not in result.stderr
    assert not (tmp_path / "checkpoints.sqlite").exists()


def test_v1_env_file_is_told_to_switch_to_the_single_process_executor(tmp_path: Path) -> None:
    # The v1 .env.example sets process mode and never mentions checkpoints.
    env = _child_env({
        "DETERMINFLOW_WORKFLOW_EXECUTOR_MODE": "process",
        "DETERMINFLOW_WORKFLOW_EXECUTOR_COUNT": "2",
        "DETERMINFLOW_DATA_DIR": str(tmp_path),
    })
    result = _run_python("import src.config", env)

    assert result.returncode != 0
    assert "沿用 v1 的 .env" in result.stderr
    assert "DETERMINFLOW_WORKFLOW_EXECUTOR_MODE 改成 inline" in result.stderr


def test_defaults_match_a_local_single_process_backend(tmp_path: Path) -> None:
    env = _child_env({"DETERMINFLOW_DATA_DIR": str(tmp_path), "DETERMINFLOW_CONFIG_DIR": str(tmp_path / "config")})
    for key in ("WORKFLOW_EXECUTOR_MODE", "WEB_HOST", "WEB_PORT", "DETERMINFLOW_LOCAL_HOST_CHECK"):
        env.pop(key, None)
    env["PYTHON_DOTENV_DISABLED"] = "1"
    result = _run_python(
        "from src import config as c; print(c.WEB_HOST, c.WEB_PORT, c.DETERMINFLOW_LOCAL_HOST_CHECK, "
        "c.SESSION_CHECKPOINT_ENABLED, c.WORKFLOW_EXECUTOR_MODE)", env,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["127.0.0.1", "8020", "True", "True", "inline"]


def test_disabled_checkpointer_does_not_import_database_drivers(tmp_path: Path) -> None:
    env = _child_env(
        {
            "SESSION_CHECKPOINT_ENABLED": "false",
            "DETERMINFLOW_DATA_DIR": str(tmp_path),
        }
    )
    result = _run_python(
        """
import asyncio
import sys
from src.agent.checkpoint_storage import (
    close_checkpointer,
    get_checkpointer,
    require_checkpoint_available,
)

async def main():
    assert await get_checkpointer() is None
    assert await require_checkpoint_available() is None
    await close_checkpointer()

asyncio.run(main())
prefixes = (
    "aiosqlite",
    "langgraph.checkpoint.sqlite",
)
found = [
    name for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)
]
if found:
    raise SystemExit("imported " + ",".join(sorted(found)))
""",
        env,
    )

    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "checkpoints.sqlite").exists()


def test_sqlite_write_read_reopen_uses_native_wal_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.checkpoint.base import empty_checkpoint

    path = tmp_path / "checkpoints.sqlite"
    settings = load_session_checkpoint_settings(
        {
            "SESSION_CHECKPOINT_ENABLED": "true",
            "SESSION_CHECKPOINT_BACKEND": "sqlite",
            "SESSION_CHECKPOINT_SQLITE_PATH": str(path),
        },
        data_dir=tmp_path,
        executor_mode="inline",
    )
    monkeypatch.setattr(config, "SESSION_CHECKPOINT", settings)
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"marker": "stage2"}
    metadata = {"source": "input", "step": 1, "writes": {"marker": "stage2"}, "score": 1}
    runnable = {"configurable": {"thread_id": "thread-stage2", "checkpoint_ns": ""}}

    async def write_and_read() -> None:
        try:
            saver = await get_checkpointer()
            assert saver is not None
            assert type(saver).__module__ == "langgraph.checkpoint.sqlite.aio"
            assert type(saver).__name__ == "AsyncSqliteSaver"
            assert await get_checkpointer() is saver
            await saver.aput(runnable, checkpoint, metadata, {})
            loaded = await saver.aget_tuple(runnable)
            assert loaded is not None
            assert loaded.checkpoint["id"] == checkpoint["id"]
            assert loaded.checkpoint["channel_values"]["marker"] == "stage2"
            async with saver.conn.execute("PRAGMA journal_mode") as cursor:
                mode = await cursor.fetchone()
            assert mode is not None
            assert str(mode[0]).lower() == "wal"
            assert path.is_file()
        finally:
            await close_checkpointer()
            await close_checkpointer()

    asyncio.run(write_and_read())

    async def reopen() -> None:
        try:
            saver = await require_checkpoint_available()
            assert saver is not None
            loaded = await saver.aget_tuple(runnable)
            assert loaded is not None
            assert loaded.checkpoint["id"] == checkpoint["id"]
            assert loaded.checkpoint["channel_values"]["marker"] == "stage2"
        finally:
            await close_checkpointer()

    asyncio.run(reopen())


def test_sqlite_directory_path_returns_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocked = tmp_path / "not-a-file"
    blocked.mkdir()
    monkeypatch.setattr(
        config,
        "SESSION_CHECKPOINT",
        load_session_checkpoint_settings(
            {
                "SESSION_CHECKPOINT_ENABLED": "true",
                "SESSION_CHECKPOINT_BACKEND": "sqlite",
                "SESSION_CHECKPOINT_SQLITE_PATH": str(blocked),
            },
            data_dir=tmp_path,
            executor_mode="inline",
        ),
    )

    async def check() -> None:
        try:
            await require_checkpoint_available()
        finally:
            await close_checkpointer()

    with pytest.raises(CheckpointUnavailableError) as caught:
        asyncio.run(check())

    assert caught.value.status_code == 503
    assert caught.value.code == "checkpoint_unavailable"
    assert caught.value.reason == "not_a_file"
    assert str(blocked) not in str(caught.value)


def test_sqlite_setup_cli_creates_native_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "checkpoints.sqlite"
    env = _child_env(
        {
            "SESSION_CHECKPOINT_ENABLED": "true",
            "SESSION_CHECKPOINT_BACKEND": "sqlite",
            "SESSION_CHECKPOINT_SQLITE_PATH": str(path),
            "DETERMINFLOW_DATA_DIR": str(tmp_path),
            "WORKFLOW_EXECUTOR_MODE": "inline",
        }
    )
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "session_checkpoint_setup.py")],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "session checkpoint native setup completed" in result.stdout
    assert path.is_file()


def test_disabled_setup_cli_does_not_connect(tmp_path: Path) -> None:
    path = tmp_path / "checkpoints.sqlite"
    env = _child_env(
        {
            "SESSION_CHECKPOINT_ENABLED": "false",
            "SESSION_CHECKPOINT_SQLITE_PATH": str(path),
            "DETERMINFLOW_DATA_DIR": str(tmp_path),
        }
    )
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "session_checkpoint_setup.py")],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "不会连接数据库" in result.stderr
    assert not path.exists()


def test_pool_capacity_can_exceed_recommended_default(tmp_path):
    settings = load_session_checkpoint_settings({"SESSION_CHECKPOINT_POOL_MAX_SIZE": "8"}, data_dir=tmp_path)
    assert settings.pool_max_size == 8


def test_sqlite_open_error_is_checkpoint_unavailable(tmp_path, monkeypatch):
    import aiosqlite
    settings = load_session_checkpoint_settings({"SESSION_CHECKPOINT_ENABLED": "true"}, data_dir=tmp_path)
    monkeypatch.setattr(config, "SESSION_CHECKPOINT", settings)
    async def fail(*args, **kwargs):
        raise OSError("private local filesystem failure")
    monkeypatch.setattr(aiosqlite, "connect", fail)
    async def scenario():
        try:
            with pytest.raises(CheckpointUnavailableError) as caught:
                await require_checkpoint_available()
            assert caught.value.status_code == 503
            assert "private" not in str(caught.value)
        finally:
            await close_checkpointer()
    asyncio.run(scenario())


def test_executor_role_cannot_bypass_sqlite_process_rejection(tmp_path):
    with pytest.raises(ValueError, match='社区版只支持单进程执行器'):
        load_session_checkpoint_settings({
            'SESSION_CHECKPOINT_ENABLED': 'true',
            'SESSION_CHECKPOINT_BACKEND': 'sqlite',
            'DETERMINFLOW_RUNTIME_ROLE': 'workflow-executor',
        }, data_dir=tmp_path, executor_mode='inline')
