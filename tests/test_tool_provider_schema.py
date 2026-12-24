from typing import Literal

import pytest
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, StrictInt, ValidationError

from src.core.tool_schema import bind_agent_tools, provider_tool_schema


class ActionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["get_current", "list"]
    limit: StrictInt | None = None
    query: str | None = None


def make_tool(name="query", metadata=None):
    return StructuredTool.from_function(
        func=lambda **kwargs: kwargs, name=name, description="Query records",
        args_schema=ActionArgs, metadata=metadata,
    )


class Binder:
    def bind_tools(self, tools, **kwargs):
        self.tools, self.options = tools, kwargs
        return self


def test_default_binding_retains_existing_strict_behavior():
    tool = make_tool()
    model = Binder()
    assert bind_agent_tools(model, [tool]) is model
    assert model.tools == [tool]
    assert model.options == {"strict": True}
    assert provider_tool_schema(tool)["function"]["strict"] is True


def test_mixed_binding_preserves_real_optional_fields_and_other_strict_tools():
    action = make_tool(metadata={"provider_schema_strict": False})
    default = make_tool("default_query")
    model = Binder()
    bind_agent_tools(model, [action, default])
    optional, strict = [item["function"] for item in model.tools]
    assert model.options == {}
    assert optional["strict"] is False
    assert optional["parameters"]["required"] == ["action"]
    assert {"type": "null"} in optional["parameters"]["properties"]["limit"]["anyOf"]
    assert strict["strict"] is True
    assert strict["parameters"]["required"] == ["action", "limit", "query"]
    assert action.invoke({"action": "get_current"}) == {
        "action": "get_current", "limit": None, "query": None,
    }
    assert action.invoke({"action": "list", "query": "null"})["query"] == "null"
    with pytest.raises(ValidationError):
        action.invoke({"action": "list", "limit": "null"})
    with pytest.raises(ValidationError):
        action.invoke({"action": "list", "extra": "ignored?"})


@pytest.mark.parametrize("value", [None, "false", 0, "null", True])
def test_only_explicit_boolean_false_opts_out(value):
    assert provider_tool_schema(make_tool(metadata={"provider_schema_strict": value}))["function"]["strict"] is True


def test_no_tools_does_not_bind():
    model = Binder()
    assert bind_agent_tools(model, []) is model
    assert not hasattr(model, "tools")


def test_real_provider_binding_preserves_modes_after_workspace_rebind(monkeypatch):
    import asyncio
    import socket
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_openai import ChatOpenAI

    from src.core.graph_builder import _make_llm_node

    def no_network(*args, **kwargs):
        raise AssertionError("Provider binding regression must remain offline")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    provider = ChatOpenAI(model="offline-binding", api_key="offline-placeholder",
                          base_url="https://invalid.test/v1", max_retries=0)
    action = make_tool(metadata={"provider_schema_strict": False})
    default = make_tool("default_query")
    withheld = make_tool("withheld_query")

    class OfflineModel:
        def __init__(self):
            self.bound = []

        def bind_tools(self, tools, **kwargs):
            self.bound.append(provider.bind_tools(tools, **kwargs).kwargs["tools"])
            return self

        async def ainvoke(self, messages):
            return AIMessage(content="offline completion")

    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: SimpleNamespace(
        get_model_info=lambda _: {"maxContextTokens": 100000}))
    monkeypatch.setattr("src.core.tool_scope.available_session_tools",
                        lambda tools, _: [t for t in tools if t.name != "withheld_query"])
    model = OfflineModel()
    node = _make_llm_node(model, [action, default, withheld])
    asyncio.run(node({"messages": [HumanMessage(content="offline")], "session_id": "test",
                      "agent_type": "assistant", "remaining_rounds": 3, "metadata": {}}))
    assert [len(batch) for batch in model.bound] == [3, 2]
    for batch in model.bound:
        functions = {item["function"]["name"]: item["function"] for item in batch}
        assert functions["query"]["strict"] is False
        assert functions["query"]["parameters"]["required"] == ["action"]
        assert functions["default_query"]["strict"] is True
        assert functions["default_query"]["parameters"]["required"] == ["action", "limit", "query"]
