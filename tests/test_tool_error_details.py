"""V1 tool validation preserves business reasons without private inputs."""
import json
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langgraph.prebuilt.tool_node import ToolInvocationError
from pydantic import BaseModel, ValidationError, create_model, model_validator
from pydantic_core import PydanticCustomError
from src.core.tool_errors import safe_error_message, validation_error_content
from test_tool_node_guard_errors import invoke_tool_node, production_tool_node
REASON = 'write_outline 必须提供 chapter；未选择章节时无法写入细纲。'
SECRET = 'sk-test-secret-should-not-escape'

class OutlineInput(BaseModel):
    action: str
    chapter: int | None = None

    @model_validator(mode='after')
    def require_chapter(self):
        if self.action == 'write_outline' and self.chapter is None:
            raise PydanticCustomError('chapter_required', REASON)
        return self

def outline_tool(calls):

    async def write_outline(action, chapter=None):
        calls.append((action, chapter))
        return json.dumps({'state': 'awaiting_approval', 'proposal': {'chapter': chapter}})
    result = StructuredTool.from_function(coroutine=write_outline, name='outline', description='Prepare a chapter outline for later confirmation', args_schema=OutlineInput)
    result.metadata = {'conversation_effect_contract': {'revision': 'v1', 'effect_policy': 'non_replayable'}}
    return result

@pytest.mark.parametrize('message', ['Basic configuration is missing', 'Bearer authentication is required to select a chapter'])
def test_business_words_that_resemble_auth_schemes_remain_verbatim(message):
    assert safe_error_message(message) == message

@pytest.mark.parametrize('scheme', ['Basic', 'Bearer'])
def test_only_an_explicit_authorization_header_redacts_auth_scheme_credentials(scheme):
    text = 'chapter 权限核验失败；Authorization: ' + scheme + ' private-credential'
    assert safe_error_message(text) == 'chapter 权限核验失败；Authorization: [REDACTED]'

def test_pydantic_business_message_and_location_reach_real_tool_node_before_execution():
    calls = []
    request = AIMessage(content='', tool_calls=[{'id': 'missing-chapter', 'name': 'outline', 'args': {'action': 'write_outline'}}])
    result = invoke_tool_node(production_tool_node([outline_tool(calls)]), request.tool_calls)
    message = next((row for row in result['messages'] if isinstance(row, ToolMessage)))
    error = json.loads(message.content)['error']
    assert error['message'] == REASON and 'fix' not in error
    assert (error['code'], error['reason'], error['retry']) == ('invalid_argument', 'arguments_invalid', 'fix_arguments')
    assert message.status == 'error' and calls == []

def test_pydantic_feedback_preserves_all_fields_and_full_paths():
    names = ['chapter_' + 'long_path_' * 16, *['required_' + str(index) for index in range(20)]]
    schema = create_model('ManyRequired', **{name: (str, ...) for name in names})
    with pytest.raises(ValidationError) as raised:
        schema.model_validate({'credential': SECRET})
    content = validation_error_content(raised.value)
    fields = json.loads(content)['error']['fix']['fields']
    assert [row['name'] for row in fields] == names
    assert all((row['problem'] == 'missing' for row in fields))
    assert SECRET not in content and '"input"' not in content and ('"ctx"' not in content)

def test_filtered_injected_argument_errors_still_remain_hidden():
    schema = create_model('InjectedInput', chapter=(int, ...), runtime=(int, ...))
    with pytest.raises(ValidationError) as raised:
        schema.model_validate({'chapter': 'bad', 'runtime': SECRET})
    filtered = [item for item in raised.value.errors() if item['loc'] == ('chapter',)]
    content = validation_error_content(ToolInvocationError('outline', raised.value, {'chapter': 'bad'}, filtered))
    fields = json.loads(content)['error']['fix']['fields']
    assert len(fields) == 1 and fields[0]['name'] == 'chapter'
    assert SECRET not in content and 'runtime' not in content

def test_validator_business_message_does_not_echo_credentials_or_exception_context():

    class Invalid(BaseModel):
        chapter: int

        @model_validator(mode='after')
        def fail(self):
            raise ValueError(f'chapter 不能用于细纲；token={SECRET}\nTraceback (most recent call last):\n  File private.py, line 1')
    with pytest.raises(ValidationError) as raised:
        Invalid(chapter=1)
    content = validation_error_content(raised.value)
    assert 'chapter 不能用于细纲' in content
    assert SECRET not in content and 'Traceback' not in content and ('private.py' not in content)
    assert '"input"' not in content and '"ctx"' not in content
