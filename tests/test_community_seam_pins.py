"""三处接缝在社区版里钉死：身份、执行位置、会话运行时。"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.execution.resolver import (
    execution_environment_for,
    execution_environment_for_session,
    execution_environment_for_target,
)
from src.core.principal import OPERATOR
from src.extension_api import session_runtime
from src.web.principals import web_principal
from tests.community_guard_lists import (
    EXECUTION_PROTOCOL_MEMBERS,
    PINNED_FILES,
    PRINCIPAL_BUILDERS,
    PRINCIPAL_FUNCTIONS,
    PRINCIPAL_KINDS,
    RESOLVER_NAMES,
    RESOLVER_STRINGS,
    SESSION_RUNTIME_CAPABILITY_CONSTANTS,
    SESSION_RUNTIME_MEMBERS,
    SESSION_RUNTIME_NAMES,
    SESSION_TOKEN_REFERENCES,
)
from tests.community_guard_scan import ROOT, imported_modules, parse, real_sources, walk_functions

PRINCIPAL = "src/core/principal.py"
WEB_PRINCIPAL = "src/web/principals.py"
ROUTE_SUPPORT = "src/web/api_route_support.py"
BRIDGE = "src/cli_agent/bridge_routes.py"
RESOLVER = "src/core/execution/resolver.py"
EXECUTION = "src/core/execution/"
EXECUTION_CONTRACT = "src/core/execution/contracts.py"
CONTRACT = "src/extension_api/session_runtime.py"
PLUGIN_SIDE = ("src/extension_api/", "src/extension_host/", "src/plugin_system/")


def report(seam: str, errors: Iterable[str]) -> str:
    """The text a failing check prints; empty when nothing changed."""
    lines = [f"- {error}" for error in errors]
    if not lines:
        return ""
    return "\n".join([
        f"社区版有意钉死的接缝变了：{seam}。",
        *lines,
        "如果这来自上游合并：这里加了或改了东西，先停下来请维护者确认要不要带进社区版。",
        "维护者确认之前，不要自己改 tests/community_guard_lists.py 或这项测试来放行。",
    ])


def differences(what: str, actual: Iterable, pinned: Iterable) -> list[str]:
    found, expected = Counter(actual), Counter(pinned)
    return [
        *(f"{what}：多了 {item}" for item in sorted((found - expected).elements(), key=str)),
        *(f"{what}：少了 {item}" for item in sorted((expected - found).elements(), key=str)),
    ]


def class_members(node: ast.ClassDef) -> list[str]:
    """Public methods and fields of a class, including attributes set on ``self``. Names only."""
    names = set()
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(item.name)
        elif isinstance(item, (ast.Assign, ast.AnnAssign)):
            names |= {ast.unparse(target) for target in (item.targets if isinstance(item, ast.Assign) else [item.target])}
    names |= {
        item.attr for item in ast.walk(node)
        if isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Store) and ast.unparse(item.value) == "self"
    }
    return sorted(f"{node.name}.{name}" for name in names if not name.startswith("_"))


def pinned_members(members: Mapping[str, Iterable[str]]) -> list[str]:
    return [f"{owner}.{name}" for owner, names in members.items() for name in names]


# --- 身份 -----------------------------------------------------------------


def principal_kinds(source: str) -> list[str]:
    for node in ast.walk(parse(source)):
        if isinstance(node, ast.ClassDef) and node.name == "Principal":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and ast.unparse(item.target) == "kind":
                    kind = item.annotation
                    if isinstance(kind, ast.Subscript) and ast.unparse(kind.value) == "Literal":
                        values = kind.slice.elts if isinstance(kind.slice, ast.Tuple) else [kind.slice]
                        return [ast.literal_eval(value) for value in values]
                    return [f"不是 Literal：{ast.unparse(kind)}"]
    return ["没有找到 Principal.kind"]


def _called_name(node: ast.Call) -> str:
    return ast.unparse(node.func).rpartition(".")[2]


def _accepted_principal(node: ast.expr | None) -> bool:
    """The operator, a value already checked elsewhere, or one of the pinned functions."""
    if isinstance(node, ast.Name):
        return node.id in {"principal", "OPERATOR"}
    return isinstance(node, ast.Call) and _called_name(node) in {"web_principal", "session_token_principal"}


def identity_errors(sources: Mapping[str, str]) -> list[str]:
    builders, token_references, functions, errors = [], [], [], []
    for path, source in sources.items():
        if "rincipal" not in source and "OPERATOR" not in source:
            continue
        tree = parse(source)
        class_names = {"Principal"} | {
            alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            for alias in node.names if alias.name == "Principal" and alias.asname
        }
        for owner, node in walk_functions(tree):
            at = f"{path}:{getattr(node, 'lineno', 0)}（{owner}）"
            if isinstance(node, ast.ImportFrom):
                token_references += [(path, owner) for item in node.names if item.name == "session_token_principal"]
            elif isinstance(node, ast.Call):
                name = _called_name(node)
                if name in class_names:
                    kinds = [item.value for item in node.keywords if item.arg == "kind"] or node.args[:1]
                    kind = kinds[0].value if kinds and isinstance(kinds[0], ast.Constant) else "看不出种类"
                    builders.append((path, owner, kind))
                elif name == "replace" and node.args and _accepted_principal(node.args[0]):
                    errors.append(f"改写已有的身份：{at} {ast.unparse(node)}")
            elif isinstance(node, ast.ClassDef) and any(
                ast.unparse(base).rpartition(".")[2] in class_names for base in node.bases
            ):
                errors.append(f"新的身份类：{at} {node.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                returned = ast.unparse(node.returns).strip("'\"") if node.returns else ""
                if node.name == "web_principal" or returned.rpartition(".")[2] in class_names:
                    functions.append((path, node.name))
                arguments = node.args
                positional = [*arguments.posonlyargs, *arguments.args]
                defaults = [
                    *zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults),
                    *zip(arguments.kwonlyargs, arguments.kw_defaults),
                ]
                errors += [
                    f"身份参数的默认值不是操作员：{path}:{node.lineno}（{node.name}）"
                    for argument, default in defaults
                    if argument.arg == "principal" and default is not None and ast.unparse(default) != "OPERATOR"
                ]
            elif isinstance(node, ast.keyword) and node.arg == "principal" and not _accepted_principal(node.value):
                errors.append(f"身份来自新的地方：{path}:{node.value.lineno}（{owner}）principal={ast.unparse(node.value)}")
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = {ast.unparse(target).rpartition(".")[2] for target in targets}
                if "principal" in names and node.value is not None and not _accepted_principal(node.value):
                    errors.append(f"身份来自新的地方：{at} {ast.unparse(node)}")
                if names & {"web_principal", "session_token_principal"} or ("OPERATOR" in names and path != PRINCIPAL):
                    errors.append(f"替换了固定的身份：{at} {ast.unparse(node)}")
            if (
                (isinstance(node, ast.Name) and node.id == "session_token_principal")
                or (isinstance(node, ast.Attribute) and node.attr == "session_token_principal")
                or (isinstance(node, ast.Constant) and node.value == "session_token_principal")
            ):
                token_references.append((path, owner))

    for path, expected in ((WEB_PRINCIPAL, "OPERATOR"), (ROUTE_SUPPORT, "current(request)")):
        returned = [
            ast.unparse(node.value) if node.value else "None"
            for owner, node in walk_functions(parse(sources[path]))
            if owner == "web_principal" and isinstance(node, ast.Return)
        ]
        if returned != [expected]:
            errors.append(f"网页请求映射成的身份变了：{path} 的 web_principal 返回 {returned}，应当只返回 {expected}")
    forwarded = [
        alias.name for owner, node in walk_functions(parse(sources[ROUTE_SUPPORT]))
        if owner == "web_principal" and isinstance(node, ast.ImportFrom) and node.module == "src.web.api_routes"
        for alias in node.names if alias.asname == "current"
    ]
    return [
        *differences("身份种类", principal_kinds(sources[PRINCIPAL]), PRINCIPAL_KINDS),
        *differences("构造身份的代码", builders, PRINCIPAL_BUILDERS),
        *differences("使用 session_token_principal 的代码", token_references, SESSION_TOKEN_REFERENCES),
        *differences("返回身份的函数", functions, PRINCIPAL_FUNCTIONS),
        *differences(f"{ROUTE_SUPPORT} 转交的函数", forwarded, ["web_principal"]),
        *errors,
    ]


def test_identity_seam_is_pinned() -> None:
    message = report("身份", identity_errors(real_sources()))
    if message:
        pytest.fail(message, pytrace=False)


@pytest.mark.parametrize("scope", ["http", "websocket"])
def test_web_callers_are_the_operator_whatever_they_send(scope) -> None:
    from starlette.requests import HTTPConnection

    connection = HTTPConnection({
        "type": scope, "path": "/", "query_string": b"token=session-token",
        "headers": [(b"authorization", b"Bearer session-token"), (b"x-user", b"someone")],
    })
    assert web_principal(connection) is OPERATOR


def _changed(path: str, old: str, new: str) -> dict[str, str]:
    sources = dict(real_sources())
    assert old in sources[path], f"{path} 里已经没有反例要改的原文，先看这处接缝的钉死检查：{old}"
    sources[path] = sources[path].replace(old, new, 1)
    return sources


def _added(text: str, path: str = "src/web/added_routes.py") -> dict[str, str]:
    return {**real_sources(), path: text}


@pytest.mark.parametrize("sources,expected", [
    pytest.param(lambda: _changed(PRINCIPAL, "kind: Literal[", 'kind: Literal["tenant", '), "身份种类：多了 tenant", id="kind"),
    pytest.param(lambda: _changed(PRINCIPAL, "kind: Literal[", "kind: Annotated["),
                 "身份种类：多了 不是 Literal", id="open-kind"),
    pytest.param(lambda: _changed(WEB_PRINCIPAL, "    return OPERATOR",
                                  "    if connection.headers.get('x-user'):\n        return connection.state.user\n"
                                  "    return OPERATOR"),
                 "网页请求映射成的身份变了", id="web-mapping"),
    pytest.param(lambda: _changed(ROUTE_SUPPORT, "from src.web.api_routes import web_principal as current",
                                  "from src.web.accounts import account_principal as current"),
                 "转交的函数：少了 web_principal", id="forwarding"),
    pytest.param(lambda: _added("from src.core.principal import Principal as P\n"
                                "def caller(request):\n    return P(kind='plugin', owner='demo')\n"),
                 "构造身份的代码：多了 ('src/web/added_routes.py', 'caller', 'plugin')", id="builder"),
    pytest.param(lambda: _added("def caller(request) -> Principal:\n    return request.state.caller\n"),
                 "返回身份的函数：多了 ('src/web/added_routes.py', 'caller')", id="mapper"),
    pytest.param(lambda: _added("def route(request):\n"
                                "    return access_session(m, s, principal=request.state.caller)\n"),
                 "身份来自新的地方：src/web/added_routes.py:2（route）principal=request.state.caller", id="argument"),
    pytest.param(lambda: _added("def route(request):\n    principal = from_header(request)\n"),
                 "身份来自新的地方", id="assignment"),
    pytest.param(lambda: _added("def route(request, *, principal=SYSTEM):\n    pass\n"),
                 "身份参数的默认值不是操作员", id="default"),
    pytest.param(lambda: _added("def route(principal):\n    return replace(principal, kind='system')\n"),
                 "改写已有的身份", id="rewrite"),
    pytest.param(lambda: _added("class Tenant(Principal):\n    pass\n"), "新的身份类", id="subclass"),
    pytest.param(lambda: _added("import src.web.principals as p\np.web_principal = other\n"),
                 "替换了固定的身份", id="patched"),
    pytest.param(lambda: _added("from src.core import principal as p\n"
                                "def route(sid):\n    return access_session(m, sid, principal=p.session_token_principal(sid))\n"),
                 "使用 session_token_principal 的代码：多了 ('src/web/added_routes.py', 'route')", id="token-caller"),
    pytest.param(lambda: _changed(BRIDGE, "principal=session_token_principal(session_id)", "principal=OPERATOR"),
                 "使用 session_token_principal 的代码：少了 ('src/cli_agent/bridge_routes.py', 'authorize_bridge_request')",
                 id="bridge-as-operator"),
])
def test_identity_check_catches(sources, expected) -> None:
    message = report("身份", identity_errors(sources()))
    assert expected in message
    assert "先停下来请维护者确认" in message


# --- 执行位置 --------------------------------------------------------------


def pinned_file_errors(root: Path, directory: str) -> list[str]:
    base = root / directory
    actual = [
        path.relative_to(base).as_posix() for path in base.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    ]
    return differences(f"{directory}/ 的文件", actual, PINNED_FILES[directory])


def _top_level_names(tree: ast.Module) -> list[str]:
    names = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names += [alias.asname or alias.name for alias in node.names]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            names += [ast.unparse(item) for item in (node.targets if isinstance(node, ast.Assign) else [node.target])]
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            names.append(ast.unparse(node))
    return names


def execution_errors(sources: Mapping[str, str]) -> list[str]:
    resolver = parse(sources[RESOLVER])
    prose = {
        id(node.value) for node in ast.walk(resolver)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    strings = {
        node.value for node in ast.walk(resolver)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose
    }
    protocol_members = [
        member for node in parse(sources[EXECUTION_CONTRACT]).body
        if isinstance(node, ast.ClassDef) and "Protocol" in map(ast.unparse, node.bases)
        for member in class_members(node)
    ]
    errors = [
        *differences("执行环境契约的成员", protocol_members, pinned_members(EXECUTION_PROTOCOL_MEMBERS)),
        *differences("解析器里的字符串", strings, RESOLVER_STRINGS),
        *differences("解析器里的名字", _top_level_names(resolver), RESOLVER_NAMES),
    ]
    for path, source in sources.items():
        if path.startswith(EXECUTION) or not any(
            word in source for word in ("ExecutionEnvironment", "execution_target", "execution", "local_environment_factory")
        ):
            continue
        for owner, node in walk_functions(parse(source)):
            at = f"{path}:{getattr(node, 'lineno', 0)}（{owner}）"
            if isinstance(node, ast.ClassDef) and any("ExecutionEnvironment" in ast.unparse(base) for base in node.bases):
                errors.append(f"新的执行环境：{at} {node.name}")
            elif isinstance(node, ast.Call) and _called_name(node) == "LocalExecutionEnvironment":
                errors.append(f"绕过解析器建执行环境：{at}")
            if (
                (isinstance(node, (ast.Name, ast.Attribute)) and ast.unparse(node).endswith("local_environment_factory"))
                or (isinstance(node, ast.Constant) and node.value == "local_environment_factory")
                or (isinstance(node, ast.ImportFrom)
                    and any(alias.name == "local_environment_factory" for alias in node.names))
            ):
                errors.append(f"在解析器外面使用建环境的函数：{at}")
            if path.startswith(PLUGIN_SIDE):
                name = getattr(node, "name", None) or getattr(node, "arg", None) or getattr(node, "attr", None) or ""
                if "execution_environment" in str(name) or "execution_target" in str(name) or any(
                    module == "src.core.execution" or module.startswith("src.core.execution.")
                    for module in imported_modules(path, node)
                ):
                    errors.append(f"插件侧出现执行环境的入口：{at}")
    return errors


def test_execution_seam_is_pinned() -> None:
    message = report("执行位置", [*pinned_file_errors(ROOT, "src/core/execution"), *execution_errors(real_sources())])
    if message:
        pytest.fail(message, pytrace=False)


@pytest.mark.parametrize("target", ["remote", "docker", "ssh://host", "LOCAL", "local2"])
def test_only_the_local_target_resolves(tmp_path, target) -> None:
    async def run_io(function, *args):
        return function(*args)

    workspace = str(tmp_path)
    calls = [
        lambda value: execution_environment_for_target(value, workspace_path=workspace),
        lambda value: execution_environment_for_session(
            SimpleNamespace(execution_target=value, workspace_path=workspace)),
        lambda value: execution_environment_for({"execution_target": value, "workspace_path": workspace}, run_io=run_io),
    ]
    for call in calls:
        assert type(call("local")).__name__ == "LocalExecutionEnvironment"
        with pytest.raises(ValueError, match="Unsupported execution target"):
            call(target)


@pytest.mark.parametrize("directory", sorted(PINNED_FILES))
def test_file_list_check_catches_added_and_missing_files(tmp_path, directory) -> None:
    base = tmp_path / directory
    base.mkdir(parents=True)
    for name in PINNED_FILES[directory]:
        (base / name).touch()
    (base / "__pycache__").mkdir()
    (base / "__pycache__" / "local.cpython-311.pyc").touch()
    assert pinned_file_errors(tmp_path, directory) == []

    (base / "remote").mkdir()
    (base / "remote" / "client.py").touch()
    (base / "__init__.py").unlink()
    assert pinned_file_errors(tmp_path, directory) == [
        f"{directory}/ 的文件：多了 remote/client.py", f"{directory}/ 的文件：少了 __init__.py",
    ]


@pytest.mark.parametrize("sources,expected", [
    pytest.param(lambda: _changed(RESOLVER, '    if resolved_target != "local":',
                                  '    if resolved_target == "docker":\n        return DockerEnvironment(workspace_path)\n'
                                  '    if resolved_target != "local":'),
                 "解析器里的字符串：多了 docker", id="target"),
    pytest.param(lambda: _changed(EXECUTION_CONTRACT, "class ExecutionEnvironment(Protocol):\n",
                                  "class ExecutionEnvironment(Protocol):\n    def sync_remote(self) -> None: ...\n"),
                 "执行环境契约的成员：多了 ExecutionEnvironment.sync_remote", id="protocol-method"),
    pytest.param(lambda: _changed(EXECUTION_CONTRACT, "def resize(", "def set_size("),
                 "执行环境契约的成员：少了 TerminalProcess.resize", id="protocol-rename"),
    pytest.param(lambda: _changed(RESOLVER, "def execution_environment_for_target(",
                                  "ENVIRONMENTS = {}\n\n\ndef execution_environment_for_target("),
                 "解析器里的名字：多了 ENVIRONMENTS", id="table"),
    pytest.param(lambda: _added("class Remote(LocalExecutionEnvironment):\n    pass\n"), "新的执行环境", id="class"),
    pytest.param(lambda: _added("def build():\n    return LocalExecutionEnvironment(settings, run_io=io)\n"),
                 "绕过解析器建执行环境", id="direct"),
    pytest.param(lambda: _added("from src.core.execution import resolver\nresolver.local_environment_factory = build\n"),
                 "在解析器外面使用建环境的函数", id="factory"),
    pytest.param(lambda: _added("class R:\n    def add_execution_environment(self, target, build):\n        pass\n",
                                "src/extension_api/added.py"),
                 "插件侧出现执行环境的入口", id="plugin-method"),
    pytest.param(lambda: _added("from ..core.execution.contracts import CommandResult\n", "src/extension_api/added.py"),
                 "插件侧出现执行环境的入口", id="plugin-import"),
])
def test_execution_check_catches(sources, expected) -> None:
    message = report("执行位置", execution_errors(sources()))
    assert expected in message
    assert "先停下来请维护者确认" in message


# --- 会话运行时 -------------------------------------------------------------


def contract_errors(source: str) -> list[str]:
    names, members, constants = [], [], {}
    for node in parse(source).body:
        if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").startswith("src")):
            names += [alias.asname or alias.name for alias in node.names]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
            if isinstance(node, ast.ClassDef) and node.name in SESSION_RUNTIME_MEMBERS:
                members += class_members(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(node.value, ast.Constant):
                    constants[ast.unparse(target)] = node.value.value
                else:
                    names.append(ast.unparse(target))
    return [
        *differences("插件侧契约的名字", (name for name in names if not name.startswith("_")), SESSION_RUNTIME_NAMES),
        *differences("插件侧契约的成员", members, pinned_members(SESSION_RUNTIME_MEMBERS)),
        *differences("能力常量", constants.items(), SESSION_RUNTIME_CAPABILITY_CONSTANTS.items()),
    ]


def test_session_runtime_seam_is_pinned() -> None:
    message = report("会话运行时", [
        *pinned_file_errors(ROOT, "src/session_runtime"),
        *contract_errors(real_sources()[CONTRACT]),
        *differences("SESSION_RUNTIME_CAPABILITIES", session_runtime.SESSION_RUNTIME_CAPABILITIES,
                     SESSION_RUNTIME_CAPABILITY_CONSTANTS.values()),
    ])
    if message:
        pytest.fail(message, pytrace=False)


@pytest.mark.parametrize("added,expected", [
    ("class RemoteSessionRuntime:\n    pass\n", "插件侧契约的名字：多了 RemoteSessionRuntime"),
    ("from src.session_runtime.host import SessionHost\n", "插件侧契约的名字：多了 SessionHost"),
    ('SESSION_SHARE = "session.share"\n', "能力常量：多了 ('SESSION_SHARE', 'session.share')"),
    ('TURN_STEER = "turn.redirect"\n', "能力常量：少了 ('TURN_STEER', 'turn.steer')"),
])
def test_contract_check_catches(added, expected) -> None:
    message = report("会话运行时", contract_errors(real_sources()[CONTRACT] + "\n" + added))
    assert expected in message
    assert "先停下来请维护者确认" in message


@pytest.mark.parametrize("old,new,expected", [
    ("class SessionRuntimeHost(Protocol):\n",
     "class SessionRuntimeHost(Protocol):\n    async def share(self) -> None: ...\n", "多了 SessionRuntimeHost.share"),
    ("    model_discovery: bool = False\n", "    model_discovery: bool = False\n    remote: bool = False\n",
     "多了 SessionRuntimeDeclaration.remote"),
    ("    async def report_title(", "    async def report_name(", "少了 SessionRuntimeHost.report_title"),
    ("        self.resets_at = resets_at\n", "        self.resets_at = resets_at\n        self.scope = None\n",
     "多了 CliQuotaExhausted.scope"),
])
def test_contract_check_catches_changed_members(old, new, expected) -> None:
    assert f"插件侧契约的成员：{expected}" in contract_errors(_changed(CONTRACT, old, new)[CONTRACT])


def test_contract_check_ignores_signatures_and_private_members() -> None:
    source = _changed(CONTRACT, "    async def report_title(self, title: str) -> None:\n",
                      "    def _helper(self) -> None: ...\n\n    async def report_title(self, title: str, *, force: bool) -> bool:\n")
    assert contract_errors(source[CONTRACT]) == contract_errors(real_sources()[CONTRACT])
