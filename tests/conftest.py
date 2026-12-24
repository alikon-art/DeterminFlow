"""Close native stores before the short event loops used by unit tests exit.

Production Web and Executor lifespans perform this same cleanup. The tests
also use standalone asyncio.run calls, which do not enter those lifespans.
"""
import os

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
# The community edition checks for a local Host by default, but test clients send
# names such as ``testserver``. Tests merged from the private edition, where the
# check is off by default, must run unchanged. This is an environment variable
# rather than a fixture because src.web_server builds its module-level app, and
# reads the setting, when a test module imports it. Tests of the product default
# remove the variable in a child process.
os.environ["DETERMINFLOW_LOCAL_HOST_CHECK"] = "false"

import asyncio
import sys

import pytest

pytest_plugins = ("scripts.testing.pytest_plugin",)


@pytest.fixture(autouse=True)
def _close_checkpoint_store_before_test_loop_exit(monkeypatch):
    original_close = asyncio.BaseEventLoop.close
    original_runner_close = asyncio.Runner.close

    def close_store(loop):
        storage = sys.modules.get('src.agent.checkpoint_storage')
        if (loop is not None and not loop.is_closed() and not loop.is_running()
                and loop in getattr(storage, '_STORES', {})):
            loop.run_until_complete(storage.close_checkpointer())

    def runner_close(runner):
        # Runner cancels background pool workers before closing its loop.
        # Release their owner first, just as the server lifespan does.
        try:
            close_store(getattr(runner, '_loop', None))
        finally:
            original_runner_close(runner)

    def close(loop):
        try:
            close_store(loop)
        finally:
            original_close(loop)

    monkeypatch.setattr(asyncio.BaseEventLoop, 'close', close)
    monkeypatch.setattr(asyncio.Runner, 'close', runner_close)
