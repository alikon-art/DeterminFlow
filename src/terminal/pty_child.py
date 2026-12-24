"""Acquire the inherited PTY as a controlling terminal, then exec the shell."""
from __future__ import annotations

import os
import sys


def main() -> None:
    import fcntl
    import termios

    fd = int(sys.argv[1])
    cwd, shell, *args = sys.argv[2:]
    os.setsid()
    fcntl.ioctl(fd, termios.TIOCSCTTY, 0)
    for target in range(3):
        os.dup2(fd, target)
    if fd > 2:
        os.close(fd)
    os.chdir(cwd)

    # A frozen helper may have added its own loader paths and bootloader state.
    env = dict(os.environ)
    if getattr(sys, "frozen", False):
        for key in ("LD_LIBRARY_PATH", "LIBPATH"):
            original = env.pop(key + "_ORIG", None)
            if original is None:
                env.pop(key, None)
            else:
                env[key] = original
    for key in tuple(env):
        if key.startswith(("_PYI_", "PYINSTALLER_")) or key == "_MEIPASS2":
            del env[key]
    os.execve(shell, [shell, *args], env)


if __name__ == "__main__":
    main()
