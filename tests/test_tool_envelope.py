"""Tool result envelope: input tolerance."""
import json

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from test_tool_node_guard_errors import invoke_tool_node, production_tool_node


class PageInput(BaseModel):
    start_line: int | None = None
    label: str | None = None


def page_tool(calls):
    async def read_page(start_line=None, label=None):
        calls.append((start_line, label))
        return json.dumps({"ok": True, "data": {}})
    return StructuredTool.from_function(coroutine=read_page, name="read_page",
                                        description="Read a page", args_schema=PageInput)


@pytest.mark.parametrize(("args", "received"), [
    ({"start_line": " 12 ", "label": "7"}, (12, "7")),
    ({"start_line": "-3"}, (-3, None)),
])
def test_integer_strings_become_integers_only_for_integer_parameters(args, received):
    calls = []
    result = invoke_tool_node(production_tool_node([page_tool(calls)]),
                              [{"id": "c", "name": "read_page", "args": args}])
    message = next(row for row in result["messages"] if isinstance(row, ToolMessage))
    assert message.status != "error" and calls == [received]


def test_non_integer_text_still_fails_validation():
    calls = []
    result = invoke_tool_node(production_tool_node([page_tool(calls)]),
                              [{"id": "c", "name": "read_page", "args": {"start_line": "1.5"}}])
    message = next(row for row in result["messages"] if isinstance(row, ToolMessage))
    assert message.status == "error" and calls == []
    assert json.loads(message.content)["error"]["reason"] == "arguments_invalid"
