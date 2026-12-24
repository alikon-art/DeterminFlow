"""Shell selection and startup hooks, embedded for the frozen backend."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from src import config


_DF_CONFIG_KEYS = frozenset(item["key"] for item in config.CONFIG_ITEMS) | {
    "LOG_LEVEL", "CORS_ORIGINS", "CORS_ALLOW_ALL",
    "CLI_AGENT_SESSIONS_ENABLED", "CLI_AGENT_IDLE_UNLOAD_SECONDS",
    "CLI_BRIDGE_BASE_URL", "CRON_SCHEDULER_ENABLED",
    # 这两项已离开设置页，后端仍读取。固定留在过滤名单里，会话终端继续不继承它们。
    "ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS", "MAX_CONTEXT_TOKENS",
}
_DF_CONFIG_PREFIXES = ("DETERMINFLOW_", "DF_", "WORKFLOW_", "SESSION_CHECKPOINT_",
                       "SESSION_INDEX_", "STORAGE_RETENTION_")

# Encode cwd as a file URI, including paths with control characters or non-ASCII bytes.
_COMMON = r"""
__df_cwd() {
    local LC_ALL=C path="$PWD" char encoded='' hex
    while [ -n "$path" ]; do
        char=${path%"${path#?}"}
        path=${path#?}
        case "$char" in
            [a-zA-Z0-9/_.~-]) encoded="$encoded$char" ;;
            *) printf -v hex '%%%02X' "'$char"; encoded="$encoded$hex" ;;
        esac
    done
    printf '\033]7;file://localhost%s\007' "$encoded"
}
__df_command() {
    local command="${1//[[:cntrl:]]/}"
    printf '\033]633;DF;command;%s\007\033]133;C\007' "$command"
}
"""

_ZSH_ENV = r"""
__df_startup="$ZDOTDIR"
__df_user_set=${__DF_ZDOTDIR_SET-}
__df_user_zdot=${__DF_USER_ZDOTDIR-}
unset __DF_USER_ZDOTDIR __DF_ZDOTDIR_SET
__df_user_file() {
    local file
    if [[ $__df_user_set == 1 ]]; then
        ZDOTDIR=$__df_user_zdot
    else
        unset ZDOTDIR
    fi
    file="${ZDOTDIR-$HOME}/$1"
    if [[ -r $file && $file != "$__df_startup/$1" ]]; then
        builtin source "$file"
    fi
    __df_user_set=${ZDOTDIR+1}
    __df_user_zdot=${ZDOTDIR-}
    ZDOTDIR=$__df_startup
}
__df_user_file .zshenv
"""

_ZSH_HOOKS = _COMMON + r"""
__df_precmd() {
    if [[ -n ${__df_prompt_seen-} ]]; then
        printf '\033]133;D;%s\007' "${__df_last_status:-0}"
    fi
    __df_prompt_seen=1
    __df_cwd
    local a=$'%{\e]133;A\a%}' b=$'%{\e]133;B\a%}'
    PROMPT="$a${${PROMPT#"$a"}%"$b"}$b"
}
__df_return_status() { return "$1"; }
if (( $+functions[precmd] )); then
    functions -c precmd __df_user_precmd
fi
precmd() {
    __df_last_status=$?
    if (( $+functions[__df_user_precmd] )); then
        if __df_return_status "$__df_last_status"; then
            __df_user_precmd
        else
            __df_user_precmd
        fi
    fi
}
autoload -Uz add-zsh-hook
add-zsh-hook precmd __df_precmd
add-zsh-hook preexec __df_command
printf '\033]633;DF;ready\007'
"""

_BASH_RC = _COMMON + r"""
# --rcfile is ignored for login shells. Bootstrap at the first prompt
# so the login files and the integration run in the same login shell.
unset PROMPT_COMMAND __DF_BASH_STARTUP
if [ "${__DF_BASH_PROMPT_COMMAND+x}" ]; then
    export PROMPT_COMMAND="$__DF_BASH_PROMPT_COMMAND"
fi
unset __DF_BASH_PROMPT_COMMAND
[ ! -r /etc/profile ] || . /etc/profile
for __df_profile in "$HOME/.bash_profile" "$HOME/.bash_login" "$HOME/.profile"; do
    if [ -r "$__df_profile" ]; then
        . "$__df_profile"
        break
    fi
done
[ ! -r "$HOME/.bashrc" ] || . "$HOME/.bashrc"
unset __df_profile

__df_precmd() {
    local status=$1
    __df_armed=
    if [ -n "${__df_prompt_seen-}" ]; then
        printf '\033]133;D;%s\007' "$((status & 255))"
    fi
    __df_prompt_seen=1
    __df_cwd
    return "$status"
}
__df_prompt() {
    local status=$?
    local a='\[\e]133;A\a\]' b='\[\e]133;B\a\]'
    PS1="$a${PS1#"$a"}"
    PS1="${PS1%"$b"}$b"
    __df_armed=1
    return "$status"
}
__df_preexec() {
    if [ "$2" = '__df_precmd "$?"' ]; then
        __df_armed=
    elif [ -n "${__df_armed-}" ]; then
        __df_armed=
        __df_command "$2"
    fi
    return "$1"
}
# Bash 3.2 lacks PS0 and array PROMPT_COMMAND. Keep existing prompt commands
# (and on newer Bash, its array elements) between our two prompt hooks.
if [[ $(declare -p PROMPT_COMMAND 2>/dev/null) == 'declare -a '* ]]; then
    PROMPT_COMMAND=('__df_precmd "$?"' "${PROMPT_COMMAND[@]}" '__df_prompt')
else
    PROMPT_COMMAND='__df_precmd "$?"'${PROMPT_COMMAND:+$'\n'"$PROMPT_COMMAND"}$'\n__df_prompt'
fi
printf -v __df_first_prompt '%s\n' "${PROMPT_COMMAND[@]}"
__df_capture_debug() { __df_old_debug=$1; }
__df_trap=$(trap -p DEBUG)
if [ -n "$__df_trap" ]; then
    eval "__df_capture_debug ${__df_trap#trap -- }"
fi
unset __df_trap
if [ -n "${__df_old_debug-}" ]; then
    trap '__df_preexec "$?" "$BASH_COMMAND"'$'\n'"$__df_old_debug" DEBUG
else
    trap '__df_preexec "$?" "$BASH_COMMAND" || :' DEBUG
fi
unset __df_old_debug
printf '\033]633;DF;ready\007'
builtin eval -- "$__df_first_prompt"
"""


def shell_environment() -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items()
        if key not in _DF_CONFIG_KEYS | {"TMUX", "TMUX_PANE", "STY", "WINDOW", "_MEIPASS2"}
        and not key.startswith((*_DF_CONFIG_PREFIXES, "_PYI_", "PYINSTALLER_", "ZELLIJ"))
    }
    if getattr(sys, "frozen", False):
        frozen = Path(sys.executable).parent.resolve()
        env["PATH"] = os.pathsep.join(
            part for part in env.get("PATH", os.defpath).split(os.pathsep)
            if Path(part).resolve() != frozen
        )
    env["TERM"] = "xterm-256color"
    return env


def select_shell(env: dict[str, str]) -> str:
    for candidate in (env.get("SHELL"), "zsh", "bash", "sh"):
        if candidate and (shell := shutil.which(candidate, path=env.get("PATH"))):
            return os.path.abspath(shell)
    raise FileNotFoundError("没有可执行的 shell")


def shell_arguments(shell: str, directory: Path, env: dict[str, str]) -> list[str]:
    match Path(shell).name:
        case "zsh":
            env["__DF_ZDOTDIR_SET"] = "1" if "ZDOTDIR" in env else ""
            env["__DF_USER_ZDOTDIR"] = env.get("ZDOTDIR", "")
            env["ZDOTDIR"] = str(directory)
            (directory / ".zshenv").write_text(_ZSH_ENV, encoding="utf-8")
            for file in (".zprofile", ".zshrc", ".zlogin"):
                script = f"__df_user_file {file}\n"
                if file == ".zlogin":
                    script += """
if [[ $__df_user_set == 1 ]]; then
    ZDOTDIR=$__df_user_zdot
else
    unset ZDOTDIR
fi
unset __df_user_set __df_user_zdot __df_startup
unfunction __df_user_file
""" + _ZSH_HOOKS
                (directory / file).write_text(script, encoding="utf-8")
            return ["-il"]
        case "bash":
            rc = directory / "bashrc"
            rc.write_text(_BASH_RC, encoding="utf-8")
            if "PROMPT_COMMAND" in env:
                env["__DF_BASH_PROMPT_COMMAND"] = env["PROMPT_COMMAND"]
            env["__DF_BASH_STARTUP"] = str(rc)
            env["PROMPT_COMMAND"] = 'builtin source "$__DF_BASH_STARTUP"'
            return ["--noprofile", "--norc", "-il"]
        case _:
            return ["-i"]
