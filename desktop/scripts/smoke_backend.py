"""Start the frozen backend and verify the real status endpoint."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

LOGGER = logging.getLogger("desktop.smoke_backend")

# The format of src/web_server.py: "2026-12-23 14:03:24,926 [src.agent.session] WARNING: message".
LOG_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2},[0-9]{3}(?= )")
LOG_PROBLEM = re.compile(rf"(?:{LOG_TIMESTAMP.pattern} )?(?:\[[^\]]*\] )?(?:WARNING|ERROR|CRITICAL):")
MAX_PROBLEM_LINES = 60
MAX_PROBLEM_LENGTH = 300
LONG_GAP_SECONDS = 0.9
MAX_LONG_GAPS = 20
# A Windows backend writes Chinese as \uXXXX. Surrogates stay escaped: alone they cannot be printed.
UNICODE_ESCAPE = re.compile(r"\\u(?![dD][89a-fA-F])([0-9a-fA-F]{4})")


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _seed_smoke_model(user_root: Path) -> None:
    config_dir = user_root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "default_params": {
            "thinking_enabled": False,
            "reasoning_effort": "low",
            "temperature": 0,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "thinking_budget": None,
        },
        "providers": {
            "desktop-smoke": {
                "name": "Desktop Smoke",
                "provider_type": "openai_compatible",
                "base_url": "http://127.0.0.1:9/v1",
                "api_key": "smoke-key-not-used",
                "models": ["script-only"],
            },
        },
    }
    (config_dir / "models_config.json").write_text(
        json.dumps(models, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    defaults = (
        Path(__file__).resolve().parents[1]
        / "generated"
        / "default-config"
        / "agents_config.json"
    )
    agents = json.loads(defaults.read_text(encoding="utf-8"))
    agents["agents"]["main"]["model"] = "desktop-smoke:script-only"
    (config_dir / "agents_config.json").write_text(
        json.dumps(agents, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _request_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    timeout: float = 5.0,
) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=data, headers=headers, method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(f"HTTP {response.status}: {url}")
            parsed = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code}: {url}: {details[:2000]}"
        ) from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"JSON response is not an object: {url}")
    return parsed


def _assert_public_model_status(status: dict) -> None:
    header = status.get("header_status")
    if not isinstance(header, dict) or header.get("visible") is not True:
        raise RuntimeError("公益 Plugin 未提供首次启动状态入口")
    if status.get("state") == "disabled" and status.get("ui", {}).get("service_enabled"):
        raise RuntimeError(f"公益 Plugin 桌面平台不可用: {status.get('last_error')}")


def _check_installed_public_model(base_url: str) -> None:
    plugins = _request_json(f"{base_url}/api/plugins").get("plugins", [])
    if any(plugin.get("id") == "public-api" and plugin.get("active_enabled") for plugin in plugins):
        _assert_public_model_status(_request_json(f"{base_url}/api/public-api/status", timeout=30))


def _assert_single_process(status: dict) -> None:
    executor = status.get("workflow_executor")
    if not isinstance(executor, dict):
        raise RuntimeError("status did not include workflow_executor")
    if executor.get("mode") != "inline" or executor.get("members") != []:
        raise RuntimeError(
            "frozen backend is not running the single-process executor: "
            + json.dumps(executor, ensure_ascii=False, sort_keys=True)
        )


def _exercise_workflow_tasks(base_url: str, user_root: Path) -> None:
    workflow_id = "desktop-workflow-smoke"
    script_name = "smoke"
    _request_json(
        f"{base_url}/api/workflows",
        method="POST",
        payload={
            "workflow_id": workflow_id,
            "name": "Desktop workflow smoke",
            "nodes": [{
                "id": script_name,
                "label": script_name,
                "node_type": "script",
                "node_params": {
                    "script_source": "inline",
                    "script_type": "python",
                    "script_name": script_name,
                    "timeout": "30",
                },
            }],
            "edges": [
                {
                    "id": "start-smoke",
                    "source": "__start__",
                    "target": script_name,
                },
                {
                    "id": "smoke-end",
                    "source": script_name,
                    "target": "__end__",
                },
            ],
        },
    )
    script_dir = user_root / "data" / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True, exist_ok=True)
    (script_dir / f"{script_name}.py").write_text(
        'print("<script_out>ok</script_out>")\n', encoding="utf-8",
    )

    task_ids: list[str] = []
    for _ in range(20):
        created = _request_json(
            f"{base_url}/api/workflows/{workflow_id}/tasks",
            method="POST",
            payload={},
        )
        task_id = created.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise RuntimeError(f"invalid task creation response: {created}")
        task_ids.append(task_id)
    for task_id in task_ids:
        _request_json(
            f"{base_url}/api/workflows/{workflow_id}/tasks/{task_id}/run",
            method="POST",
            payload={},
        )

    deadline = time.monotonic() + 60.0
    completed: dict[str, dict] = {}
    while time.monotonic() < deadline and len(completed) < len(task_ids):
        for task_id in task_ids:
            if task_id in completed:
                continue
            detail = _request_json(
                f"{base_url}/api/workflows/{workflow_id}/tasks/{task_id}",
            )
            task = detail.get("task")
            if isinstance(task, dict) and task.get("status") in {
                "completed", "failed", "stopped",
            }:
                completed[task_id] = task
        if len(completed) < len(task_ids):
            time.sleep(0.1)
    if len(completed) != len(task_ids):
        missing = sorted(set(task_ids) - set(completed))
        raise RuntimeError(f"workflow tasks did not finish: {missing}")
    failed = {}
    for task_id, task in completed.items():
        if task.get("status") == "completed":
            continue
        node = (task.get("node_states") or {}).get(script_name) or {}
        failed[task_id] = {
            "status": task.get("status"),
            "node_status": node.get("status"),
            "error": node.get("error"),
            "stderr": str(node.get("stderr") or "")[-1000:],
        }
    if failed:
        raise RuntimeError(f"workflow tasks failed: {failed}")
    # Only a process pool assigns Tasks to an executor.
    assigned = {
        task_id: task.get("executor_id")
        for task_id, task in completed.items()
        if task.get("executor_id") is not None
    }
    if assigned:
        raise RuntimeError(f"workflow tasks left the single process: {assigned}")
    usage = _request_json(
        f"{base_url}/api/workflows/{workflow_id}/tasks/{task_ids[0]}/token-usage",
    )
    if usage.get("cost_status") != "no_usage":
        raise RuntimeError(f"unexpected script-only token usage: {usage}")


def _exercise_database(executable: Path, user_root: Path) -> str:
    """Create and reopen a database with the packaged SQLite, and find the one the backend made."""
    if not (user_root / "data" / "df.sqlite").is_file():
        raise RuntimeError("冻结后端启动后没有创建数据库 data/df.sqlite")
    code = (
        "import sqlite3, sys\n"
        "from pathlib import Path\n"
        "from src.database import DatabaseSettings, connect_database\n"
        "settings = DatabaseSettings(Path(sys.argv[1]))\n"
        "with connect_database(settings) as connection:\n"
        "    connection.execute('CREATE TABLE smoke (value TEXT)')\n"
        "    connection.execute(\"INSERT INTO smoke VALUES ('ok')\")\n"
        "with connect_database(settings, read_only=True) as connection:\n"
        "    assert connection.execute('SELECT value FROM smoke').fetchone()[0] == 'ok'\n"
        "print(sqlite3.sqlite_version)\n"
    )
    script = user_root / "database_smoke.py"
    script.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [str(executable), str(script), str(user_root / "smoke.sqlite")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    if result.returncode != 0:
        raise RuntimeError(f"冻结后端不能创建并打开数据库: {result.stderr[-2000:]}")
    return result.stdout.strip()


def _wait_until_ready(process: subprocess.Popen, base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_status_error: Exception | None = None
    while time.monotonic() < deadline and process.poll() is None:
        try:
            _assert_single_process(_request_json(f"{base_url}/api/system/status", timeout=2))
            return
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_status_error = exc
            time.sleep(0.25)
    raise RuntimeError(f"冻结后端未就绪，退出码={process.poll()}，最后状态错误={last_status_error}")


@contextmanager
def running_backend(
    executable: Path,
    user_root: Path,
    *,
    timeout: float,
    environment: dict[str, str] | None = None,
) -> Iterator[str]:
    """Run the packaged backend on a free port and yield its URL; failures carry its log."""
    port = _free_port()
    log_path = user_root / "backend.log"
    with log_path.open("wb") as log_file:
        process = subprocess.Popen(
            [str(executable), "--port", str(port), "--user-data-dir", str(user_root)],
            cwd=user_root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            _wait_until_ready(process, base_url, timeout)
            yield base_url
        except Exception as exc:
            details = log_path.read_text(encoding="utf-8", errors="replace")[-10000:]
            raise RuntimeError(f"冻结后端检查失败: {exc}\n{details}") from exc
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def _log_timestamp(line: str) -> datetime | None:
    match = LOG_TIMESTAMP.match(line)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(), "%Y-%m-%d %H:%M:%S,%f")
    except ValueError:
        return None


def _unescape(line: str) -> str:
    return UNICODE_ESCAPE.sub(lambda match: chr(int(match.group(1), 16)), line)


def _describe_gap(before: datetime, after: datetime) -> str:
    return (
        f"{(after - before).total_seconds():.3f} 秒："
        f"{before.isoformat(' ', 'milliseconds')} 到 {after.isoformat(' ', 'milliseconds')}"
    )


def summarize_backend_log(text: str) -> list[str]:
    """Describe the warnings and the silences of a backend log, one entry per output line."""
    lines = text.splitlines()
    problems = [line for line in lines if LOG_PROBLEM.match(line)]
    summary = [f"后端日志共 {len(lines)} 行，WARNING 及以上 {len(problems)} 条"]
    summary += [f"  {_unescape(line)[:MAX_PROBLEM_LENGTH]}" for line in problems[:MAX_PROBLEM_LINES]]
    if len(problems) > MAX_PROBLEM_LINES:
        summary.append(f"  另有 {len(problems) - MAX_PROBLEM_LINES} 条未列出")

    times = [stamp for stamp in map(_log_timestamp, lines) if stamp is not None]
    if len(times) < 2:
        summary.append("后端日志里带时间戳的行不足两条，没有间隔可算")
        return summary
    gaps = list(zip(times, times[1:]))
    longest = max(gaps, key=lambda gap: gap[1] - gap[0])
    summary.append(f"后端日志相邻两行的最大间隔 {_describe_gap(*longest)}")
    long_gaps = [gap for gap in gaps if (gap[1] - gap[0]).total_seconds() > LONG_GAP_SECONDS]
    if not long_gaps:
        summary.append(f"没有超过 {LONG_GAP_SECONDS} 秒的间隔")
        return summary
    summary.append(f"超过 {LONG_GAP_SECONDS} 秒的间隔 {len(long_gaps)} 处")
    summary += [f"  {_describe_gap(*gap)}" for gap in long_gaps[:MAX_LONG_GAPS]]
    if len(long_gaps) > MAX_LONG_GAPS:
        summary.append(f"  另有 {len(long_gaps) - MAX_LONG_GAPS} 处未列出")
    return summary


def _report_backend_log(log_path: Path) -> None:
    """Only informs: an unreadable log must not fail a check that passed."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        LOGGER.info("读不到后端日志，没有摘要: %s", exc)
        return
    for line in summarize_backend_log(text):
        LOGGER.info("%s", line)


def smoke_backend(executable: Path, timeout: float = 60.0) -> None:
    with tempfile.TemporaryDirectory(prefix="determinflow-desktop-smoke-") as root:
        user_root = Path(root)
        _seed_smoke_model(user_root)
        with running_backend(executable, user_root, timeout=timeout) as base_url:
            _check_installed_public_model(base_url)
            _exercise_workflow_tasks(base_url, user_root)
            sqlite_version = _exercise_database(executable, user_root)
        LOGGER.info("冻结后端单进程执行 20 个 Task 验证通过，SQLite %s 可以创建并打开数据库", sqlite_version)
        _report_backend_log(user_root / "backend.log")


def main() -> int:
    default_name = "determinflow-backend.exe" if sys.platform == "win32" else "determinflow-backend"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "executable",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime" / "backend" / default_name,
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    options = parser.parse_args()
    smoke_backend(options.executable.resolve(), timeout=options.timeout)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
