"""AST scans for process launch and entry-layer session access.

``scan_source`` returns ``(path, qualified function, symbol, count)``.
Process hits come from the given text; ``scan_src_tree`` limits them to ``src/**/*.py``.
Session hits are limited to ``src/web/``, three service modules, and ``APIRouter`` modules.
The qualified name is the innermost function; code outside a function uses ``<module>``.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from tests.seam_session_access_allowlist import SESSION_METHODS

PROCESS_SEAM_GUIDANCE = (
    "Route this process start through core/process_groups or the future execution-environment interface."
)
SESSION_SEAM_GUIDANCE = "Route this session access through the future access_session entry."
TOOL_IMPORTS_SEAM_GUIDANCE = (
    "Route host filesystem and process access in src/tools/ through src/core/execution/."
)
ACCESS_SESSION_WITHOUT_PRINCIPAL = "access_session without principal"

_PROCESS_MODULES = frozenset({"subprocess", "pty", "multiprocessing"})
_TOOL_HOST_FS_MODULES = frozenset({
    "os", "pathlib", "shutil", "glob", "tempfile", "subprocess", "fnmatch",
})
_TOOL_IMPORT_SYMBOLS = frozenset({*(f"import {name}" for name in _TOOL_HOST_FS_MODULES), "open"})
_MODULE_NAMES = _PROCESS_MODULES | {"asyncio", "os", "builtins"}
_SUBPROCESS_SPAWN = frozenset({
    "Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput",
})
_PTY_SPAWN = frozenset({"fork", "openpty", "spawn"})
_ASYNCIO_SPAWN = frozenset({"create_subprocess_exec", "create_subprocess_shell"})
_OS_EXACT = frozenset({
    "system", "popen", "fork", "forkpty", "openpty", "posix_spawn", "posix_spawnp",
})
_OWNED = frozenset({"spawn_owned_process", "communicate_owned_process"})
_EXECUTION_LAUNCH_ATTRS = frozenset({"run_process", "open_terminal"})
_SESSION_ATTRS = frozenset({"get_session", "sessions", "_session_catalog"})
_ENTRY_PATHS = frozenset({
    "src/cli_agent/bridge_routes.py",
    "src/terminal/manager.py",
    "src/storage_retention/service.py",
})
_COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_Binding = tuple[str, str]
_Key = tuple[str, str, str]
Finding = tuple[str, str, str, int]


def _is_os_spawn(name: str) -> bool:
    """os exec/spawn family. ``os.executable`` is the interpreter path, not a launcher."""
    if name in _OS_EXACT:
        return True
    if name.startswith("exec"):
        rest = name[4:]
    elif name.startswith("spawn"):
        rest = name[5:]
    else:
        return False
    return rest == "" or all(char in "lvpe" for char in rest)


def _module_attr_symbol(module: str, attr: str) -> str | None:
    if module == "subprocess" and attr in _SUBPROCESS_SPAWN:
        return f"subprocess.{attr}"
    if module == "pty" and attr in _PTY_SPAWN:
        return f"pty.{attr}"
    if module == "multiprocessing" and attr == "Process":
        return "multiprocessing.Process"
    if module == "asyncio" and attr in _ASYNCIO_SPAWN:
        return f"asyncio.{attr}"
    if module == "os" and _is_os_spawn(attr):
        return f"os.{attr}"
    return None


def is_process_symbol(symbol: str) -> bool:
    if (
        symbol in {f"import {name}" for name in _PROCESS_MODULES}
        or symbol in _OWNED
        or symbol in _EXECUTION_LAUNCH_ATTRS
    ):
        return True
    if symbol in {f"asyncio.{name}" for name in _ASYNCIO_SPAWN}:
        return True
    head, sep, tail = symbol.partition(".")
    if not sep:
        return False
    return _module_attr_symbol(head, tail) == symbol


def is_session_symbol(symbol: str) -> bool:
    if symbol in {f".{name}" for name in _SESSION_ATTRS} or symbol in {
        "AgentSession.load",
        ACCESS_SESSION_WITHOUT_PRINCIPAL,
    }:
        return True
    return symbol in SESSION_METHODS


def is_tool_import_symbol(symbol: str) -> bool:
    return symbol in _TOOL_IMPORT_SYMBOLS


def select_process_findings(findings: list[Finding]) -> list[Finding]:
    return [item for item in findings if is_process_symbol(item[2])]


def select_session_findings(findings: list[Finding]) -> list[Finding]:
    return [item for item in findings if is_session_symbol(item[2])]


def select_tool_import_findings(findings: list[Finding]) -> list[Finding]:
    return [
        item
        for item in findings
        if item[0].startswith("src/tools/") and is_tool_import_symbol(item[2])
    ]


@dataclass
class _Bag:
    assigned: set[str] = field(default_factory=set)
    owned_defs: set[str] = field(default_factory=set)
    imports: list[ast.AST] = field(default_factory=list)
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)

@dataclass
class _Scope:
    kind: str
    name: str
    parent: _Scope | None
    bindings: dict[str, _Binding] = field(default_factory=dict)
    global_names: set[str] = field(default_factory=set)


@dataclass
class _State:
    path: str
    session_scope: bool
    tool_scope: bool
    counts: Counter[tuple[str, str]] = field(default_factory=Counter)

    def add(self, qualname: str, symbol: str) -> None:
        self.counts[(qualname, symbol)] += 1


def _called_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _in_session_scope(path: str, tree: ast.AST) -> bool:
    if path.startswith("src/web/") or path in _ENTRY_PATHS:
        return True
    return any(
        isinstance(node, ast.Call) and _called_name(node.func) == "APIRouter"
        for node in ast.walk(tree)
    )


def _qualname_of(scope: _Scope) -> str:
    parts: list[str] = []
    current: _Scope | None = scope
    while current is not None and current.kind != "module":
        if current.kind in {"function", "class"} and current.name:
            parts.append(current.name)
        current = current.parent
    parts.reverse()
    return ".".join(parts) if parts else "<module>"


def _skip_class(scope: _Scope) -> bool:
    current: _Scope | None = scope
    while current is not None and current.kind == "comprehension":
        current = current.parent
    return current is not None and current.kind == "function"


def _lookup(scope: _Scope, name: str) -> _Binding | None:
    skip_class = _skip_class(scope)
    current: _Scope | None = scope
    while current is not None:
        if current.kind == "function" and name in current.global_names:
            while current.parent is not None:
                current = current.parent
            continue
        if skip_class and current.kind == "class":
            current = current.parent
            continue
        binding = current.bindings.get(name)
        if binding is not None:
            return binding
        current = current.parent
    return None


def _arg_names(args: ast.arguments) -> list[str]:
    names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return names


def _walk_signature_bindings(args: ast.arguments, bag: _Bag) -> None:
    for default in (*args.defaults, *(item for item in args.kw_defaults if item is not None)):
        _walk_bindings(default, bag)
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        if arg.annotation is not None:
            _walk_bindings(arg.annotation, bag)
    if args.vararg is not None and args.vararg.annotation is not None:
        _walk_bindings(args.vararg.annotation, bag)
    if args.kwarg is not None and args.kwarg.annotation is not None:
        _walk_bindings(args.kwarg.annotation, bag)


def _walk_bindings(node: ast.AST, bag: _Bag) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.name in _OWNED:
            bag.owned_defs.add(node.name)
        else:
            bag.assigned.add(node.name)
        for decorator in node.decorator_list:
            _walk_bindings(decorator, bag)
        _walk_signature_bindings(node.args, bag)
        if node.returns is not None:
            _walk_bindings(node.returns, bag)
        return
    if isinstance(node, ast.Lambda):
        _walk_signature_bindings(node.args, bag)
        return
    if isinstance(node, ast.ClassDef):
        bag.assigned.add(node.name)
        for decorator in node.decorator_list:
            _walk_bindings(decorator, bag)
        for base in node.bases:
            _walk_bindings(base, bag)
        for keyword in node.keywords:
            _walk_bindings(keyword.value, bag)
        return
    if isinstance(node, _COMPS):
        if node.generators:
            _walk_bindings(node.generators[0].iter, bag)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        bag.imports.append(node)
        return
    if isinstance(node, ast.Global):
        bag.globals.update(node.names)
        return
    if isinstance(node, ast.Nonlocal):
        bag.nonlocals.update(node.names)
        return
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        bag.assigned.add(node.id)
        return
    if isinstance(node, ast.ExceptHandler) and node.name:
        bag.assigned.add(node.name)
    elif isinstance(node, ast.MatchAs) and node.name:
        bag.assigned.add(node.name)
    elif isinstance(node, ast.MatchStar) and node.name:
        bag.assigned.add(node.name)
    elif isinstance(node, ast.MatchMapping) and node.rest:
        bag.assigned.add(node.rest)
    for child in ast.iter_child_nodes(node):
        _walk_bindings(child, bag)


def _import_module_binding(dotted: str, asname: str | None) -> _Binding:
    if asname:
        if dotted in _MODULE_NAMES:
            return ("module", dotted)
        return ("other", "")
    root = dotted.split(".", 1)[0]
    if root in _MODULE_NAMES:
        return ("module", root)
    return ("other", "")


def _from_binding(module: str, name: str) -> _Binding:
    if name in _OWNED or name == "AgentSession":
        return ("symbol", name if name in _OWNED else "AgentSession")
    if module == "builtins" and name in {"open", "getattr", "hasattr"}:
        return ("symbol", f"builtin.{name}")
    if module == "asyncio.subprocess":
        symbol = _module_attr_symbol("asyncio", name)
        if symbol:
            return ("symbol", symbol)
        return ("other", "")
    symbol = _module_attr_symbol(module, name)
    if symbol:
        return ("symbol", symbol)
    return ("other", "")


def _bind_star(scope: _Scope, module: str, blocked: set[str]) -> None:
    names: list[tuple[str, str]] = []
    if module == "subprocess":
        names = [(name, f"subprocess.{name}") for name in _SUBPROCESS_SPAWN]
    elif module == "pty":
        names = [(name, f"pty.{name}") for name in _PTY_SPAWN]
    elif module == "multiprocessing":
        names = [("Process", "multiprocessing.Process")]
    elif module == "asyncio":
        names = [(name, f"asyncio.{name}") for name in _ASYNCIO_SPAWN]
    elif module == "os":
        family = [f"{prefix}{suffix}" for prefix in ("exec", "spawn") for suffix in (
            "", "l", "le", "lp", "lpe", "v", "ve", "vp", "vpe",
        )]
        names = [(name, f"os.{name}") for name in (*_OS_EXACT, *family) if _is_os_spawn(name)]
    for local, symbol in names:
        if local not in blocked:
            scope.bindings[local] = ("symbol", symbol)


def _bind_import(node: ast.AST, scope: _Scope, blocked: set[str]) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            local = alias.asname or alias.name.split(".", 1)[0]
            if local in blocked:
                continue
            scope.bindings[local] = _import_module_binding(alias.name, alias.asname)
        return
    if not isinstance(node, ast.ImportFrom):
        return
    if node.level:
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            if local in blocked:
                continue
            if alias.name in _OWNED:
                scope.bindings[local] = ("symbol", alias.name)
            else:
                scope.bindings[local] = ("other", "")
        return
    module = node.module or ""
    for alias in node.names:
        if alias.name == "*":
            _bind_star(scope, module, blocked)
            continue
        local = alias.asname or alias.name
        if local in blocked:
            continue
        scope.bindings[local] = _from_binding(module, alias.name)


def _apply_bag(scope: _Scope, bag: _Bag) -> None:
    blocked = set(bag.assigned) - bag.globals - bag.nonlocals
    for name in blocked:
        scope.bindings[name] = ("other", "")
    for name in bag.owned_defs:
        if name not in blocked and name not in bag.globals and name not in bag.nonlocals:
            scope.bindings[name] = ("symbol", name)
    scope.global_names = set(bag.globals)
    for node in bag.imports:
        _bind_import(node, scope, blocked)


def _collect_statements(statements: list[ast.stmt], scope: _Scope) -> None:
    bag = _Bag()
    for statement in statements:
        _walk_bindings(statement, bag)
    _apply_bag(scope, bag)


def _collect_function(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, scope: _Scope) -> None:
    bag = _Bag()
    for name in _arg_names(node.args):
        bag.assigned.add(name)
    body = node.body if isinstance(node.body, list) else [node.body]
    for child in body:
        _walk_bindings(child, bag)
    _apply_bag(scope, bag)


def _count_import(node: ast.AST, qualname: str, state: _State) -> None:
    if isinstance(node, ast.Import):
        seen: set[str] = set()
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            in_process = root in _PROCESS_MODULES
            in_tool = state.tool_scope and root in _TOOL_HOST_FS_MODULES
            if (in_process or in_tool) and root not in seen:
                seen.add(root)
                state.add(qualname, f"import {root}")
        return
    if not isinstance(node, ast.ImportFrom):
        return
    if node.level:
        for alias in node.names:
            if alias.name in _OWNED:
                state.add(qualname, alias.name)
        return
    module = node.module or ""
    root = module.split(".", 1)[0]
    in_process = module == root and root in _PROCESS_MODULES
    in_tool = state.tool_scope and root in _TOOL_HOST_FS_MODULES
    if in_process or in_tool:
        state.add(qualname, f"import {root}")
    for alias in node.names:
        if alias.name in _OWNED:
            state.add(qualname, alias.name)


def _count_name(node: ast.Name, scope: _Scope, qualname: str, state: _State) -> None:
    if not isinstance(node.ctx, ast.Load):
        return
    binding = _lookup(scope, node.id)
    if binding is None or binding[0] != "symbol":
        return
    symbol = binding[1]
    if symbol in _OWNED or is_process_symbol(symbol):
        state.add(qualname, symbol)


def _count_session_attr_name(name: str, qualname: str, state: _State) -> None:
    if name in _SESSION_ATTRS:
        state.add(qualname, f".{name}")
    if name in SESSION_METHODS:
        # Any Attribute load or string getattr/hasattr counts, including
        # `fn = manager.stop_session` before `fn(sid)`.
        state.add(qualname, name)


def _count_attribute(node: ast.Attribute, scope: _Scope, qualname: str, state: _State) -> None:
    if not isinstance(node.ctx, ast.Load):
        return
    if state.session_scope:
        _count_session_attr_name(node.attr, qualname, state)
    if node.attr in _OWNED or node.attr in _EXECUTION_LAUNCH_ATTRS:
        state.add(qualname, node.attr)
    if not isinstance(node.value, ast.Name) or not isinstance(node.value.ctx, ast.Load):
        return
    binding = _lookup(scope, node.value.id)
    if binding is None or binding[0] != "module":
        return
    symbol = _module_attr_symbol(binding[1], node.attr)
    if symbol:
        state.add(qualname, symbol)


def _is_agent_session(scope: _Scope, name: str) -> bool:
    binding = _lookup(scope, name)
    if binding is None:
        return name == "AgentSession"
    return binding == ("symbol", "AgentSession")


def _is_builtin_open_call(func: ast.AST, scope: _Scope) -> bool:
    if isinstance(func, ast.Name) and isinstance(func.ctx, ast.Load):
        binding = _lookup(scope, func.id)
        if binding is None:
            return func.id == "open"
        return binding == ("symbol", "builtin.open")
    if isinstance(func, ast.Attribute) and isinstance(func.ctx, ast.Load) and func.attr == "open":
        if isinstance(func.value, ast.Name) and isinstance(func.value.ctx, ast.Load):
            return _lookup(scope, func.value.id) == ("module", "builtins")
    return False


def _is_builtin_attr_probe_call(func: ast.AST, scope: _Scope) -> bool:
    if isinstance(func, ast.Name) and isinstance(func.ctx, ast.Load):
        binding = _lookup(scope, func.id)
        if binding is None:
            return func.id in {"getattr", "hasattr"}
        return binding in {("symbol", "builtin.getattr"), ("symbol", "builtin.hasattr")}
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.ctx, ast.Load)
        and func.attr in {"getattr", "hasattr"}
        and isinstance(func.value, ast.Name)
        and isinstance(func.value.ctx, ast.Load)
    ):
        return _lookup(scope, func.value.id) == ("module", "builtins")
    return False


def _is_session_seam_call(name: str | None) -> bool:
    return name == "access_session" or (name is not None and name.startswith("session_action_"))


def _count_call(node: ast.Call, scope: _Scope, qualname: str, state: _State) -> None:
    if state.tool_scope and _is_builtin_open_call(node.func, scope):
        state.add(qualname, "open")
    if not state.session_scope:
        return
    if _is_builtin_attr_probe_call(node.func, scope) and len(node.args) >= 2:
        attr_arg = node.args[1]
        if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
            _count_session_attr_name(attr_arg.value, qualname, state)
    if _is_session_seam_call(_called_name(node.func)):
        if not any(keyword.arg == "principal" for keyword in node.keywords):
            state.add(qualname, ACCESS_SESSION_WITHOUT_PRINCIPAL)
        return
    if not isinstance(node.func, ast.Attribute):
        return
    func = node.func
    if not isinstance(func.ctx, ast.Load):
        return
    if func.attr == "load" and isinstance(func.value, ast.Name) and _is_agent_session(scope, func.value.id):
        state.add(qualname, "AgentSession.load")


def _signature_exprs(node: ast.AST) -> list[ast.expr]:
    exprs: list[ast.expr] = []
    decorators = getattr(node, "decorator_list", ())
    exprs.extend(decorators)
    args = node.args  # type: ignore[attr-defined]
    exprs.extend(default for default in args.defaults if default is not None)
    exprs.extend(default for default in args.kw_defaults if default is not None)
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        params.append(args.vararg)
    if args.kwarg is not None:
        params.append(args.kwarg)
    exprs.extend(arg.annotation for arg in params if arg.annotation is not None)
    returns = getattr(node, "returns", None)
    if returns is not None:
        exprs.append(returns)
    return exprs


def _visit(node: ast.AST, scope: _Scope, qualname: str, state: _State) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        _visit_function(node, scope, state)
        return
    if isinstance(node, ast.ClassDef):
        _visit_class(node, scope, qualname, state)
        return
    if isinstance(node, _COMPS):
        _visit_comprehension(node, scope, qualname, state)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        _count_import(node, qualname, state)
        return
    if isinstance(node, ast.Name):
        _count_name(node, scope, qualname, state)
        return
    if isinstance(node, ast.Attribute):
        _count_attribute(node, scope, qualname, state)
        _visit(node.value, scope, qualname, state)
        return
    if isinstance(node, ast.Call):
        _count_call(node, scope, qualname, state)
    for child in ast.iter_child_nodes(node):
        _visit(child, scope, qualname, state)


def _visit_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    outer: _Scope,
    state: _State,
) -> None:
    name = "<lambda>" if isinstance(node, ast.Lambda) else node.name
    inner = _Scope(kind="function", name=name, parent=outer)
    _collect_function(node, inner)
    qualname = _qualname_of(inner)
    for expr in _signature_exprs(node):
        _visit(expr, outer, qualname, state)
    body = node.body if isinstance(node.body, list) else [node.body]
    for child in body:
        _visit(child, inner, qualname, state)


def _visit_class(node: ast.ClassDef, outer: _Scope, qualname: str, state: _State) -> None:
    for decorator in node.decorator_list:
        _visit(decorator, outer, qualname, state)
    for base in node.bases:
        _visit(base, outer, qualname, state)
    for keyword in node.keywords:
        _visit(keyword.value, outer, qualname, state)
    inner = _Scope(kind="class", name=node.name, parent=outer)
    _collect_statements(node.body, inner)
    for statement in node.body:
        _visit(statement, inner, qualname, state)


def _visit_comprehension(node: ast.AST, scope: _Scope, qualname: str, state: _State) -> None:
    generators = node.generators  # type: ignore[attr-defined]
    if generators:
        _visit(generators[0].iter, scope, qualname, state)
    inner = _Scope(kind="comprehension", name="", parent=scope)
    bag = _Bag()
    for index, generator in enumerate(generators):
        _walk_bindings(generator.target, bag)
        if index:
            _walk_bindings(generator.iter, bag)
        for test in generator.ifs:
            _walk_bindings(test, bag)
    if isinstance(node, ast.DictComp):
        _walk_bindings(node.key, bag)
        _walk_bindings(node.value, bag)
    else:
        _walk_bindings(node.elt, bag)  # type: ignore[attr-defined]
    _apply_bag(inner, bag)
    for index, generator in enumerate(generators):
        if index:
            _visit(generator.iter, inner, qualname, state)
        for test in generator.ifs:
            _visit(test, inner, qualname, state)
    if isinstance(node, ast.DictComp):
        _visit(node.key, inner, qualname, state)
        _visit(node.value, inner, qualname, state)
    else:
        _visit(node.elt, inner, qualname, state)  # type: ignore[attr-defined]


def scan_source(source: str, relative_path: str) -> list[Finding]:
    path = relative_path.replace("\\", "/")
    tree = ast.parse(source)
    state = _State(
        path=path,
        session_scope=_in_session_scope(path, tree),
        tool_scope=path.startswith("src/tools/"),
    )
    module = _Scope(kind="module", name="", parent=None)
    _collect_statements(tree.body, module)
    for statement in tree.body:
        _visit(statement, module, "<module>", state)
    return sorted(
        (path, qualname, symbol, count)
        for (qualname, symbol), count in state.counts.items()
    )


def scan_src_tree(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in sorted((root / "src").rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        try:
            findings.extend(scan_source(source, relative))
        except SyntaxError as exc:
            raise SyntaxError(f"{relative}:{exc.lineno}: {exc.msg}") from exc
    return findings


def compare_allowlist(
    actual: list[Finding],
    frozen: dict[_Key, int],
    recognized: dict[_Key, int],
    platform: dict[_Key, int] | None = None,
    *,
    seam_guidance: str,
) -> list[str]:
    """Return mismatches. Empty means the scan matches the allowlist tables."""
    errors: list[str] = []
    tables: list[tuple[str, dict[_Key, int]]] = [
        ("FROZEN", frozen),
        ("RECOGNIZED", recognized),
    ]
    if platform is not None:
        tables.append(("PLATFORM", platform))
    all_keys: set[_Key] = set()
    for _name, table in tables:
        all_keys.update(table)
    overlap: set[_Key] = set()
    for key in sorted(all_keys):
        owners = [name for name, table in tables if key in table]
        if len(owners) > 1:
            overlap.add(key)
            path, qualname, symbol = key
            if len(owners) == 2:
                errors.append(
                    f"{path} {qualname} {symbol}: key is in both {owners[0]} and {owners[1]}; "
                    "keep it in only one table"
                )
            else:
                errors.append(
                    f"{path} {qualname} {symbol}: key is in multiple tables ({', '.join(owners)}); "
                    "keep it in only one table"
                )
    for table_name, table in tables:
        for path, qualname, symbol in sorted(table):
            if symbol == ACCESS_SESSION_WITHOUT_PRINCIPAL:
                errors.append(
                    f"{path} {qualname} {symbol}: {table_name} may not allowlist this finding"
                )
    allowed: dict[_Key, int] = {}
    for _name, table in tables:
        for key, count in table.items():
            if key not in overlap and key[2] != ACCESS_SESSION_WITHOUT_PRINCIPAL:
                allowed[key] = count
    found: dict[_Key, int] = {}
    for path, qualname, symbol, count in actual:
        key = (path, qualname, symbol)
        found[key] = found.get(key, 0) + count
    for path, qualname, symbol in sorted(set(found) | set(allowed)):
        if (path, qualname, symbol) in overlap:
            continue
        got = found.get((path, qualname, symbol), 0)
        expected = allowed.get((path, qualname, symbol), 0)
        if got > expected:
            errors.append(
                f"{path} {qualname} {symbol}: actual {got}, allowed {expected}. {seam_guidance}"
            )
        elif got < expected:
            errors.append(
                f"{path} {qualname} {symbol}: actual {got}, allowed {expected}. "
                "Lower the allowlist count or delete this entry."
            )
    return errors
