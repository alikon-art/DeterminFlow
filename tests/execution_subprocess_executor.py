"""Test-only execution environment. A child process runs LocalExecutionEnvironment over JSON lines."""
from __future__ import annotations

import atexit
import asyncio
import base64
import builtins
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_FILE_TIMEOUT_SECONDS = 60.0
_SHELL_CLEANUP_SECONDS = 20.0
_POLL_SECONDS = 0.05
_METHODS = frozenset({
    "read_file", "write_to_file", "replace_in_file", "apply_diff", "search_files",
    "search_file", "list_files", "list_code_definitions", "resolve_directory",
    "run_shell", "run_process",
})


def _environment_token(env):
    return tuple(sorted(
        (key, value) for key, value in env.items() if key != "PYTEST_CURRENT_TEST"
    ))


def _encode_result(method, result):
    if method == "resolve_directory":
        return {"ok": result.ok, "error": result.error, "directory": result.directory}
    if method in {"run_shell", "run_process"}:
        return {
            "exit_code": result.exit_code,
            "stdout": base64.b64encode(result.stdout).decode("ascii"),
            "stderr": base64.b64encode(result.stderr).decode("ascii"),
            "timed_out": result.timed_out,
            "aborted": result.aborted,
            "error": result.error,
        }
    return result


def _decode_result(method, result):
    if method == "resolve_directory":
        from src.core.execution.contracts import DirectoryResolution

        return DirectoryResolution(
            ok=result["ok"], error=result["error"], directory=result["directory"],
        )
    if method in {"run_shell", "run_process"}:
        from src.core.execution.contracts import CommandResult

        return CommandResult(
            exit_code=result["exit_code"],
            stdout=base64.b64decode(result["stdout"]),
            stderr=base64.b64decode(result["stderr"]),
            timed_out=result["timed_out"],
            aborted=result["aborted"],
            error=result["error"],
        )
    if not isinstance(result, str):
        raise RuntimeError(f"expected a string result from {method}")
    return result


def _raise_remote(error):
    name = error.get("type") if isinstance(error, dict) else None
    message = error.get("message") if isinstance(error, dict) else ""
    if not isinstance(message, str):
        message = str(message)
    candidate = getattr(builtins, name, None) if isinstance(name, str) else None
    if isinstance(candidate, type) and issubclass(candidate, BaseException):
        raise candidate(message)
    raise RuntimeError(message)


class _Abort:
    def __init__(self):
        self.requested = False

    def set(self):
        self.requested = True

    def __call__(self):
        return self.requested


class _Waiter:
    def __init__(self):
        self.event = threading.Event()
        self.response = None
        self.error = None


class _Child:
    def __init__(self):
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._generation = 0
        self._proc = None
        self._stdout_thread = None
        self._stderr_thread = None
        self._stderr_chunks = []
        self._started_env = None
        self._server_error = None
        self._waiters = {}
        self._ids = 0

    def call(self, settings, method, params, timeout, abort_requested, cancel_flag):
        with self._lock:
            self._ensure_locked()
            request_id = self._ids + 1
            self._ids = request_id
            waiter = _Waiter()
            with self._state_lock:
                self._waiters[request_id] = waiter
            try:
                self._write({
                    "id": request_id,
                    "method": method,
                    "settings": settings,
                    "params": params,
                })
                return self._wait_locked(
                    request_id, waiter, method, timeout, abort_requested, cancel_flag,
                )
            finally:
                with self._state_lock:
                    self._waiters.pop(request_id, None)

    def shutdown(self):
        if not self._lock.acquire(timeout=5):
            self._kill_unlocked()
            return
        try:
            self._shutdown_locked()
        finally:
            self._lock.release()

    def pid(self):
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return None
            return proc.pid

    def _ensure_locked(self):
        env = dict(os.environ)
        token = _environment_token(env)
        proc = self._proc
        if proc is not None and (proc.poll() is not None or token != self._started_env):
            self._shutdown_locked()
        if self._proc is None:
            self._start_locked(token, env)

    def _start_locked(self, token, env):
        self._generation += 1
        generation = self._generation
        self._stderr_chunks = []
        self._server_error = None
        proc = subprocess.Popen(
            [sys.executable, "-m", "tests.execution_subprocess_executor"],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._proc = proc
        self._started_env = token
        self._stdout_thread = threading.Thread(
            target=self._read_stdout, args=(proc, generation),
            name="execution-subprocess-stdout", daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, args=(proc, generation),
            name="execution-subprocess-stderr", daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _shutdown_locked(self):
        self._generation += 1
        proc = self._proc
        stdout_thread = self._stdout_thread
        stderr_thread = self._stderr_thread
        self._proc = None
        self._stdout_thread = None
        self._stderr_thread = None
        self._started_env = None
        if proc is None:
            return
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=_SHELL_CLEANUP_SECONDS)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if stdout_thread is not None:
            stdout_thread.join(timeout=2)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()
        self._fail_waiters("execution subprocess shut down before responding")

    def _kill_unlocked(self):
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.kill()

    def _wait_locked(self, request_id, waiter, method, timeout, abort_requested, cancel_flag):
        deadline = time.monotonic() + timeout
        cancel_sent = False
        while True:
            if waiter.response is not None:
                return waiter.response
            if waiter.error is not None:
                raise waiter.error
            proc = self._proc
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(self._exit_message(proc))
            if self._server_error and waiter.response is None:
                raise RuntimeError(self._server_error)
            if method in {"run_shell", "run_process"} and not cancel_sent and (
                cancel_flag.is_set()
                or (abort_requested is not None and abort_requested())
            ):
                self._write({"method": "cancel", "target": request_id})
                cancel_sent = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"timed out waiting for execution subprocess {method} id={request_id}"
                )
            waiter.event.wait(min(_POLL_SECONDS, remaining))

    def _write(self, payload):
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("execution subprocess is not running")
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            with self._write_lock:
                proc.stdin.write(data)
                proc.stdin.flush()
        except OSError as exc:
            raise RuntimeError(self._exit_message(proc)) from exc

    def _read_stdout(self, proc, generation):
        try:
            while True:
                try:
                    line = proc.stdout.readline()
                except (OSError, ValueError):
                    break
                if not line:
                    break
                try:
                    message = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._fail_waiters(f"invalid execution subprocess response: {exc}")
                    continue
                if not isinstance(message, dict):
                    self._fail_waiters(f"invalid execution subprocess response: {message!r}")
                    continue
                request_id = message.get("id")
                with self._state_lock:
                    waiter = self._waiters.get(request_id)
                    if waiter is None or waiter.response is not None:
                        continue
                    waiter.response = message
                    waiter.event.set()
        finally:
            if generation == self._generation:
                self._server_error = self._exit_message(proc)
                self._fail_waiters(self._server_error)

    def _read_stderr(self, proc, generation):
        while True:
            try:
                chunk = proc.stderr.read(4096)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            with self._state_lock:
                if generation != self._generation:
                    return
                self._stderr_chunks.append(chunk)
                if sum(len(item) for item in self._stderr_chunks) > 65536:
                    tail = b"".join(self._stderr_chunks)[-65536:]
                    self._stderr_chunks = [tail]

    def _exit_message(self, proc):
        code = proc.poll()
        text = self._stderr_text()
        detail = f": {text}" if text else ""
        return f"execution subprocess exited with status {code}{detail}"

    def _stderr_text(self):
        with self._state_lock:
            raw = b"".join(self._stderr_chunks)
        return raw.decode("utf-8", errors="replace").strip()

    def _fail_waiters(self, message):
        error = RuntimeError(message)
        with self._state_lock:
            for waiter in self._waiters.values():
                if waiter.response is None and waiter.error is None:
                    waiter.error = error
                    waiter.event.set()


_CHILD = _Child()


def shutdown_server():
    _CHILD.shutdown()


def server_pid():
    return _CHILD.pid()


atexit.register(shutdown_server)


def _settings_payload(settings):
    return {
        "workspace_path": settings.workspace_path,
        "path_sandbox_enabled": settings.path_sandbox_enabled,
        "max_file_size": settings.max_file_size,
    }


class SubprocessExecutionEnvironment:
    def __init__(self, settings, run_io):
        del run_io
        self._settings = settings

    async def read_file(self, path: str, offset: int = 0, limit: int = 0) -> str:
        return await self._call("read_file", {"path": path, "offset": offset, "limit": limit})

    async def write_to_file(self, path: str, content: str) -> str:
        return await self._call("write_to_file", {"path": path, "content": content})

    async def replace_in_file(self, path: str, old_str: str, new_str: str) -> str:
        return await self._call(
            "replace_in_file", {"path": path, "old_str": old_str, "new_str": new_str},
        )

    async def apply_diff(self, path: str, diff: str) -> str:
        return await self._call("apply_diff", {"path": path, "diff": diff})

    async def search_files(self, path: str, regex: str, file_pattern: str = "") -> str:
        return await self._call(
            "search_files", {"path": path, "regex": regex, "file_pattern": file_pattern},
        )

    async def search_file(
        self, path: str, pattern: str, recursive: bool = True, caseSensitive: bool = False,
    ) -> str:
        return await self._call("search_file", {
            "path": path,
            "pattern": pattern,
            "recursive": recursive,
            "caseSensitive": caseSensitive,
        })

    async def list_files(self, path: str, recursive: bool = True) -> str:
        return await self._call("list_files", {"path": path, "recursive": recursive})

    async def list_code_definitions(self, path: str) -> str:
        return await self._call("list_code_definitions", {"path": path})

    async def resolve_directory(self, cwd: str) -> DirectoryResolution:
        return await self._call("resolve_directory", {"cwd": cwd})

    async def run_shell(
        self,
        command: str,
        *,
        directory: str,
        timeout: float,
        abort_requested: Callable[[], bool] | None,
    ) -> CommandResult:
        return await self._call(
            "run_shell",
            {"command": command, "directory": directory, "timeout": timeout},
            timeout=float(timeout) + _SHELL_CLEANUP_SECONDS,
            abort_requested=abort_requested,
        )

    async def run_process(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None,
        env: Mapping[str, str] | None,
        timeout: float | None,
    ) -> CommandResult:
        call_timeout = (
            _FILE_TIMEOUT_SECONDS
            if timeout is None
            else float(timeout) + _SHELL_CLEANUP_SECONDS
        )
        return await self._call(
            "run_process",
            {
                "argv": list(argv),
                "cwd": cwd,
                "env": dict(env) if env is not None else None,
                "timeout": None if timeout is None else float(timeout),
            },
            timeout=call_timeout,
        )

    async def _call(self, method, params, timeout=_FILE_TIMEOUT_SECONDS, abort_requested=None):
        cancel_flag = threading.Event()
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        box = {}

        def worker():
            try:
                box["response"] = _CHILD.call(
                    _settings_payload(self._settings),
                    method,
                    params,
                    timeout,
                    abort_requested,
                    cancel_flag,
                )
            except BaseException as exc:
                box["error"] = exc
            finally:
                try:
                    loop.call_soon_threadsafe(done.set)
                except RuntimeError:
                    pass

        threading.Thread(target=worker, name=f"execution-subprocess-{method}", daemon=True).start()
        try:
            await asyncio.wait_for(done.wait(), timeout + 5)
        except asyncio.CancelledError:
            cancel_flag.set()
            raise
        except TimeoutError:
            cancel_flag.set()
            raise
        if "error" in box:
            raise box["error"]
        payload = box["response"]
        if not isinstance(payload, dict) or "ok" not in payload:
            raise RuntimeError(f"malformed execution subprocess response: {payload!r}")
        if payload["ok"] is not True:
            _raise_remote(payload.get("error"))
        return _decode_result(method, payload.get("result"))


def subprocess_environment_factory(settings, run_io):
    return SubprocessExecutionEnvironment(settings, run_io)


def _claim_protocol_fd():
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    return protocol_fd


def _write_protocol(protocol_fd, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
    view = memoryview(data)
    while view:
        try:
            written = os.write(protocol_fd, view)
        except InterruptedError:
            continue
        if written <= 0:
            raise OSError("protocol write failed")
        view = view[written:]


def _load_local():
    from src.core.execution.contracts import LocalExecutionSettings
    from src.core.execution.local import LocalExecutionEnvironment

    return LocalExecutionEnvironment, LocalExecutionSettings


def _remove_global_coding_settings():
    import src.config as config

    # These two values must come only from the request settings; if the local implementation reads the global config in this subprocess, it raises AttributeError and the test fails.
    delattr(config, "CODING_PATH_SANDBOX_ENABLED")
    delattr(config, "CODING_MAX_FILE_SIZE")


async def _dispatch(environment, method, params, abort):
    if method == "run_shell":
        return await environment.run_shell(
            params["command"],
            directory=params["directory"],
            timeout=float(params["timeout"]),
            abort_requested=abort,
        )
    if method == "run_process":
        raw_timeout = params["timeout"]
        return await environment.run_process(
            params["argv"],
            cwd=params["cwd"],
            env=params["env"],
            timeout=None if raw_timeout is None else float(raw_timeout),
        )
    if method not in _METHODS:
        raise ValueError(f"unknown method: {method}")
    return await getattr(environment, method)(**params)


async def _serve(protocol_fd, local_environment, settings_type):
    pending = {}
    pending_tasks = {}
    tasks = set()

    def emit(payload):
        try:
            _write_protocol(protocol_fd, payload)
        except OSError:
            return

    async def handle(message, abort):
        request_id = message.get("id")
        try:
            raw_settings = message["settings"]
            settings = settings_type(
                workspace_path=raw_settings["workspace_path"],
                path_sandbox_enabled=raw_settings["path_sandbox_enabled"],
                max_file_size=raw_settings["max_file_size"],
            )
            environment = local_environment(settings, run_io=asyncio.to_thread)
            params = message.get("params") or {}
            if not isinstance(params, dict):
                raise TypeError("params must be an object")
            result = await _dispatch(environment, message["method"], params, abort)
            emit({
                "id": request_id,
                "ok": True,
                "result": _encode_result(message["method"], result),
            })
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            emit({
                "id": request_id,
                "ok": False,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            })
        finally:
            pending.pop(request_id, None)
            pending_tasks.pop(request_id, None)

    while True:
        line = await asyncio.to_thread(sys.stdin.buffer.readline)
        if not line:
            for abort in list(pending.values()):
                abort.set()
            break
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            emit({"id": None, "ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}})
            continue
        if not isinstance(message, dict):
            continue
        if message.get("method") == "cancel":
            target = message.get("target")
            abort = pending.get(target)
            if abort is not None:
                abort.set()
            target_info = pending_tasks.get(target)
            if target_info is not None and target_info[0] == "run_process":
                target_info[1].cancel()
            continue
        request_id = message.get("id")
        if type(request_id) is not int:
            emit({
                "id": request_id,
                "ok": False,
                "error": {"type": "TypeError", "message": "request id must be an int"},
            })
            continue
        abort = _Abort()
        pending[request_id] = abort
        task = asyncio.create_task(handle(message, abort))
        pending_tasks[request_id] = (message.get("method"), task)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    if tasks:
        _done, leftover = await asyncio.wait(tasks, timeout=_SHELL_CLEANUP_SECONDS)
        for task in leftover:
            task.cancel()
        if leftover:
            await asyncio.wait(leftover, timeout=10)


def main():
    protocol_fd = _claim_protocol_fd()
    try:
        local_environment, settings_type = _load_local()
        _remove_global_coding_settings()
        asyncio.run(_serve(protocol_fd, local_environment, settings_type))
    finally:
        os.close(protocol_fd)


if __name__ == "__main__":
    main()
