"""Synthetic process tree for cancellation tests; no product or network I/O."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid-file", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--ignore-term", action="store_true")
    parser.add_argument("--parent-exits", action="store_true")
    parser.add_argument("--separate-groups", action="store_true")
    args = parser.parse_args()
    if args.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    args.pid_file.parent.mkdir(parents=True, exist_ok=True)
    row = {"pid": os.getpid(), "ppid": os.getppid(), "pgid": os.getpgrp(), "sid": os.getsid(0)}
    descriptor = os.open(args.pid_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, (json.dumps(row) + "\n").encode())
    finally:
        os.close(descriptor)
    child = None
    if args.depth:
        command = [sys.executable, __file__, "--pid-file", str(args.pid_file),
                   "--release", str(args.release), "--depth", str(args.depth - 1)]
        if args.ignore_term:
            command.append("--ignore-term")
        if args.separate_groups:
            command.append("--separate-groups")
        child = subprocess.Popen(command, **({"process_group": 0} if args.separate_groups else {}))
    if args.parent_exits:
        return
    deadline = time.monotonic() + 90.0
    heartbeat = args.pid_file.with_suffix(f".{os.getpid()}.heartbeat")
    while not args.release.exists() and time.monotonic() < deadline:
        heartbeat.write_text(str(time.monotonic()))
        time.sleep(0.05)
    if child is not None:
        child.wait(timeout=5)
    sys.stdout.write("<script_out>fixture-complete</script_out>\n")


if __name__ == "__main__":
    main()
