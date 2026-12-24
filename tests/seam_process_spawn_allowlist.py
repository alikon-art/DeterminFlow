"""Allowlists for process creation outside the owned-process seam.

Keys are ``(relative path, qualified function, trigger symbol)``.
Values are allowed counts. Counts may only decrease, and a key belongs to
only one table.
"""

from __future__ import annotations

# The owned-process seam, local execution environment implementations, and
# recognized callers of execution-environment process/terminal launchers.
RECOGNIZED: dict[tuple[str, str, str], int] = {
    # spawn_owned_process is the owned-process seam and selects this launcher itself.
    ("src/core/process_groups.py", "spawn_owned_process", "asyncio.create_subprocess_exec"): 1,
    # The same seam selects the shell launcher before it calls the chosen function.
    ("src/core/process_groups.py", "spawn_owned_process", "asyncio.create_subprocess_shell"): 1,
    # Windows taskkill stays inside the owned-process seam, next to the spawn it cleans up.
    ("src/core/process_groups.py", "terminate_process_tree", "asyncio.create_subprocess_exec"): 1,
    # LocalExecutionEnvironment is the host-local implementation of the execution seam.
    ("src/core/execution/local.py", "<module>", "communicate_owned_process"): 1,
    ("src/core/execution/local.py", "<module>", "import subprocess"): 1,
    ("src/core/execution/local.py", "<module>", "spawn_owned_process"): 1,
    ("src/core/execution/local.py", "LocalExecutionEnvironment.run_shell", "communicate_owned_process"): 1,
    ("src/core/execution/local.py", "LocalExecutionEnvironment.run_shell", "spawn_owned_process"): 1,
    ("src/core/execution/local.py", "_search_with_ripgrep", "subprocess.run"): 1,
    # LocalProcessMixin is the host-local implementation of ExecutionEnvironment.run_process.
    ("src/core/execution/local_process.py", "<module>", "communicate_owned_process"): 1,
    ("src/core/execution/local_process.py", "<module>", "import subprocess"): 1,
    ("src/core/execution/local_process.py", "<module>", "spawn_owned_process"): 1,
    ("src/core/execution/local_process.py", "LocalProcessMixin.run_process", "communicate_owned_process"): 1,
    ("src/core/execution/local_process.py", "LocalProcessMixin.run_process", "spawn_owned_process"): 1,
    # ScriptNode launches workflow task scripts through ExecutionEnvironment.run_process.
    ("src/workflow/nodes/script.py", "ScriptNode.execute", "run_process"): 1,
    # 本机执行环境的 git 实现。
    # git_head_commit 的 subprocess.run 从 session_orchestration._resolve_git_head_commit 原样搬入 worktree.py。
    ("src/projects/git_changes.py", "<module>", "import subprocess"): 1,
    ("src/projects/git_changes.py", "_git", "subprocess.run"): 1,
    ("src/projects/worktree.py", "<module>", "import subprocess"): 1,
    ("src/projects/worktree.py", "_run", "subprocess.run"): 1,
    ("src/projects/worktree.py", "git_head_commit", "subprocess.run"): 1,
    # 本机执行环境的 PTY 实现。
    ("src/terminal/pty_child.py", "main", "os.execve"): 1,
    ("src/terminal/pty_process.py", "<module>", "import subprocess"): 1,
    ("src/terminal/pty_process.py", "PtyProcess.__init__", "os.openpty"): 1,
    ("src/terminal/pty_process.py", "PtyProcess.__init__", "subprocess.Popen"): 1,
    # Terminal.start 经 ExecutionEnvironment.open_terminal 启动 PTY。
    ("src/terminal/session.py", "Terminal.start", "open_terminal"): 1,
}

# 平台自身管理操作，不替会话或任务执行，没有执行位置可言。
# 注意：替委托运行时会话启动外部 CLI 的入口不属于平台管理。
PLATFORM: dict[tuple[str, str, str], int] = {
    ("src/extension_host/lifecycle.py", "_run_command", "asyncio.create_subprocess_exec"): 1,
    ("src/extension_host/source_config.py", "<module>", "import subprocess"): 1,
    ("src/extension_host/source_config.py", "_git_file", "subprocess.run"): 1,
    ("src/extension_host/source_config.py", "_run_git", "subprocess.run"): 1,
    ("src/plugin_system/dependencies.py", "<module>", "import subprocess"): 1,
    ("src/plugin_system/dependencies.py", "install_plugin_requirements", "subprocess.run"): 1,
    ("src/plugin_system/registry_release.py", "<module>", "import subprocess"): 1,
    ("src/plugin_system/registry_release.py", "S3CompatibleRegistryPublisher.__init__", "subprocess.run"): 1,
    ("src/plugin_system/registry_release.py", "_run_git", "subprocess.run"): 1,
    ("src/plugin_system/source_selection.py", "<module>", "import subprocess"): 1,
    ("src/plugin_system/source_selection.py", "_probe_git_source", "subprocess.run"): 1,
    ("src/plugin_system/store.py", "<module>", "import subprocess"): 1,
    ("src/plugin_system/store.py", "PluginStore._resolve_ref", "subprocess.run"): 1,
    ("src/plugin_system/store.py", "PluginStore._run_git", "subprocess.run"): 1,
    ("src/workflow/executor_supervisor.py", "WorkflowExecutorSupervisor._spawn", "asyncio.create_subprocess_exec"): 1,
}

# No launch site reaches the host directly any more.
FROZEN: dict[tuple[str, str, str], int] = {}
