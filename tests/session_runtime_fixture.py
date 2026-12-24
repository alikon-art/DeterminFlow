"""供 Core 契约测试登记的内存委托运行时。"""
from src.extension_api import (
    PROMPT_APPEND,
    SESSION_RESUME,
    SUBAGENTS_DISABLE,
    TOOLS_INJECT,
    DelegatedSessionRuntime,
    SessionRuntimeDeclaration,
)
from src.session_runtime.registry import SessionRuntimeRegistry


class LocalAdapter:
    def __init__(self, host, startup):
        self.host = host
        self.startup = startup

    async def run_turn(self, content):
        if self.startup.external_session_id is None:
            await self.host.remember_external_session_id("external-new")
        self.host.report_connected(True)
        await self.host.append_projection({"type": "assistant", "content": content})
        return content

    async def close(self):
        self.host.report_connected(False)

    async def interrupt(self):
        pass


async def no_probe(_provider, _model):
    raise AssertionError("挂接不应探测 CLI")


def fixture_declaration(*, adapter=LocalAdapter, probe=no_probe, capabilities=frozenset(), takeover=None):
    return SessionRuntimeDeclaration(
        kind="cli_fixture", cli="fixture", label="Fixture CLI", usage_accounting="subscription",
        capabilities=capabilities | {PROMPT_APPEND, SESSION_RESUME, SUBAGENTS_DISABLE, TOOLS_INJECT},
        execution=DelegatedSessionRuntime(adapter, probe, takeover),
    )


def fixture_registry(**options):
    registry = SessionRuntimeRegistry(owner_is_running=lambda owner: owner == "fixture")
    registry.register_plugin("fixture", [fixture_declaration(**options)])
    return registry
