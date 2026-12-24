# Extension 开发指南

工具的返回格式、报错规则与成败判定见 [工具结果契约](tool-results.md)。
打包、安装和版本锁定见 [Plugin Package 规范](plugin-packages.md)。

## Manifest

```toml
[extension]
id = "example-tools"                 # 扩展唯一标识
name = "Example Tools"               # 展示名称
version = "1.0.0"                    # 扩展版本
api_version = "1"                    # Extension API 版本
backend = "example.backend:create"   # 可选 Python entrypoint
dependencies = []                     # 必需 Extension ID 完整列表
capabilities = ["agent.tools"]       # 能力声明，仅用于审计

[resource_namespace]
prefix = "example"                   # 开发者默认 Prefix，安装时可高级覆盖

[resources]
agents = "resources/agents.json"
prompts = "resources/prompts.json"
skill_bundles = "resources/skill-bundles"
rule_bundles = "resources/rule-bundles"
workflows = "resources/workflows"
script_libraries = "resources/script-library"
```

`dependencies` 当前只接受 Extension ID，Host 会自动启用传递依赖并检测环。

第三方 Python 包使用 `determinflow.extensions` Entry Point 时，名称必须与
`manifest.extension_id` 相同；未启用的 Entry Point 不会被 import。历史包使用的
`ai_company.extensions` 仍受支持，但新项目不应继续采用旧名称。

## Backend

```python
class ExampleExtension:
    def register(self, registrar):
        registrar.add_router(router)
        registrar.add_tool_contributor(register_tools)
        registrar.add_health_check(check_dependency)

    async def start(self, runtime):
        self.workflow = runtime.workflow_runtime

    async def stop(self):
        pass


def create():
    return ExampleExtension()
```

可用的注册方法：

| 方法 | 用途 |
|---|---|
| `add_router` | 插件自己的 HTTP 路由 |
| `add_tool_contributor` | Agent 工具 |
| `add_prompt_context_provider` | 构建会话时加入的 Prompt 片段 |
| `add_session_runtime` | 会话运行时 |
| `add_session_hook` | 会话生命周期回调 |
| `add_health_check` | 健康检查 |
| `add_resource_path` | 资源路径 |

### 社区版不提供的扩展面

下面这些扩展面在 v1 里有，社区版从 v2.0.0 起不提供，使用时会被拒绝：

| 扩展面 | 写法 | 拒绝时机 |
|---|---|---|
| 插件中间件 | `add_middleware` | 执行 `register()` 时 |
| 插件后台进程 | Manifest 中的 `[[processes]]` | 安装预检和加载时 |
| 记忆 | `capabilities` 中的 `memory` 或 `memory.*` | 安装预检和加载时 |
| 记忆 | `add_memory_provider`、`add_memory_scope_authorizer` | 执行 `register()` 时 |
| 持久工作区 | `capabilities` 中的 `workspace` 或 `workspace.*` | 安装预检和加载时 |
| 持久工作区 | `add_workspace_provider`、`add_workspace_scope_authorizer` | 执行 `register()` 时 |
| 任务级模型配置 | `create_task` 或创建任务的 HTTP 请求带 `node_model_overrides`、`node_model_params_overrides` | 创建任务时 |
| 产品助手会话 | `runtime.session_runtime` | 读取该属性时 |

报错格式为“社区版不提供这项扩展面：名称（写法）”，例如：

```text
社区版不提供这项扩展面：插件中间件（add_middleware）
```

安装预检时被拒绝的插件不会安装。已经在本机的插件在加载或执行 `register()` 时被拒绝，会进入 `degraded`。
注册方法不存在时抛出的是 `AttributeError`，可以先用 `hasattr()` 判断。

其他未列出的登记方法或建任务参数同样不可用，报错里会写明名称。

旧数据里的产品助手会话不出现在会话列表中，访问时返回 403 并说明社区版不支持，原文件不改动。

### 模型供应商

插件可以提供模型供应商：在 `capabilities` 中声明 `model.providers`，并用 `add_router` 注册供应商的路由。
没有单独的注册方法。

### 注册与启动规则

`register()` 只能声明贡献，不应连接数据库、启动任务或访问网络。I/O 初始化放在 `start()`，资源释放放在可重复调用的 `stop()`；即使启动只完成了一部分，Host 也可能调用 `stop()` 做回滚。

Manifest 只接受 Core 已声明的资源类型，资源路径必须位于当前 Extension 目录内。Tool contributor 获得的是 owner-scoped registry（所有者受限注册表），即使省略 `owner` 也会自动归属当前 Extension，停止或降级时可完整回滚；尝试冒充其他 owner 会失败。

工具默认以 Provider strict schema 绑定。按 `action` 复用一组可选参数的工具可以在注册时设置
`metadata={"provider_schema_strict": False}`，让模型看到真实的必填字段，避免严格 schema
把无关参数也要求为必填。此选项只改变模型接口声明；ToolNode 的 Pydantic 校验、权限与业务
校验不变。只有布尔值 `False` 生效，未标记工具继续严格绑定；同一图可混合两种声明，检查
面板展示同一转换结果。不得将用户输入映射到此注册元数据。

Extension 不应 import `src.web_server`、`src.agent.session_manager` 或 `src.workflow.manager` 等内部实现。需要的新能力应先以 Protocol/Facade 添加到 `src.extension_api`。

Core 账号会话属于敏感的产品级内部服务，不是通用 Extension API。Host 只向官方来源的
`public-api` Plugin 注入 `account_session`；第三方 Plugin 即使使用相同 ID 或能力声明也不会
获得该服务。普通 Extension 不应读取、复制或持久化 Core 的访问令牌和续期令牌。

`runtime.workflow_runtime` 只暴露工作流与 Agent 定义查询、创建任务、运行、停止、节点重试与跳过、任务快照和 Token 汇总；工作流编辑和 Manager 内部状态不属于 Extension API。健康检查返回 `HealthCheckResult`，失败时扩展进入 `degraded`，不会拖垮非严格模式下的 Core。降级扩展的 Prompt Context 与 Session Hook 不会执行。

Plugin 源文件使用本地资源 ID。Host 会按 Manifest 默认 Prefix 或安装时覆盖值构建
显式映射和运行快照；不要在代码中自行拼接、裁剪 Prefix。跨资源引用使用：

```python
runtime.resolve_resource("prompt", "writer")
runtime.resolve_resource(
    "workflow",
    "build",
    plugin_id="workflow-provider",
)
```

跨 Plugin owner 必须先列入当前 Manifest 的 `dependencies`，否则解析失败关闭。
Prompt 正文、脚本正文、Workflow node ID、公开 API 与数据库标识不参与自动改写。
Prefix 只在最终资源 ID 和 Plugin 详情中弱展示。

只有完成可选 lifecycle、`start()` 和全部健康检查、进入 `running` 后，Host 才注册该 Extension 的 Tool，并开放路由、会话运行时和资源层。Workflow Node 属于 Core，不是 Plugin Extension API。依赖失败时下游进入 `blocked`；注册阶段的 JSON 语法、section 形状、资源 ID 或 Workflow 冲突在非严格模式下只降级责任 Extension。

Skill/Rule Bundle 与 Script Library 是 Plugin 只读资源。Script Task 会冻结并在执行前
核验 Plugin revision 和文件摘要。需要修改时发布新的 Plugin commit，不要从运行时
写入 Plugin checkout。每个 Script Library 目录必须只依赖其目录内文件、Python 标准库和
`[installation].requirements` 声明的第三方包，不得导入 Core `src` 或 Plugin Backend
package、组级 helper 或兄弟脚本；预检会静态拒绝该耦合，Plugin 测试还应逐目录复制到
隔离安装布局并启动全部入口。数据库升级使用 Manifest `[lifecycle]` 的幂等
`migrate_command` 与 `verify_command`，不在 `register()` 或模块 import 时执行。

## Prompt 与 Session Hooks

Prompt Context Provider 输入 `PromptContextRequest`，输出 `PromptContribution`。它在构建会话的系统提示词时执行，
只适合放稳定的使用规则。

Session Lifecycle Hook 的 `on_session_end(session)` 用于异步归档。Hook 失败不会阻断 Core shutdown。

## 会话运行时

会话运行时让插件用自己的方式执行一轮对话，例如调用使用者本机安装的 CLI。契约在
`src/extension_api/session_runtime.py`：

```python
registrar.add_session_runtime(SessionRuntimeDeclaration(
    kind="example-cli",
    label="Example CLI",
    capabilities=frozenset({PROMPT_APPEND, TURN_INTERRUPT, SESSION_RESUME}),
    usage_accounting="subscription",
    cli="example",
    execution=DelegatedSessionRuntime(create=ExampleInstance, probe=probe),
    executables=("example",),
))
```

| 部分 | 要求 |
|---|---|
| `create` | 接收 `(host, startup)` 的实例类型，构造时不启动进程 |
| `run_turn(content)` | 执行一轮并返回最终正文 |
| `close()` | 幂等地关闭进程，可能与被取消的 `run_turn` 清理并行 |
| `probe` | 接收供应商配置和模型名，检查 CLI 是否可用 |
| `takeover`、`inspect` | 可选，用于终端接管和状态检查 |
| `capabilities` | 只声明真正支持的能力，常量在同一文件中 |

实例通过 `SessionRuntimeHost` 使用 Core 服务：取得系统提示词和工具桥接的启动参数、发送流式事件、写入展示消息、
请求审批、记录用量和外部会话 ID、读取中止请求。开始、结束和用量事件由 Core 统一发出。

失败时抛出 `CliRuntimeError` 或 `CliProviderError`，用 `code` 说明原因，不要把凭据或原始报文放进错误信息。
插件应只调用厂商的官方程序，不读取它的登录凭据。

## 界面

插件不能加入需要编译的界面模块。普通配置用 `[settings]` 声明，由 Core 生成表单；需要登录流程或状态总览时，
用 `[page]` 提供静态页面；需要在顶部显示简短状态时用 `[header_status]`。字段见
[Plugin Package 规范](plugin-packages.md)和[设置扩展契约](settings-extension-contract.md)。

## 失败标记 `turn_failures`

原生轮次以终止失败结束、且本轮的用户消息仍留在可见记录里时，Core 在这条消息上记一个
失败标记，历史本身不改。界面据此在原消息旁提示失败。

每个标记的字段固定如下：

| 字段 | 说明 |
| --- | --- |
| `failure_id` | 32 位十六进制，生成后不变 |
| `message_id` | 失败轮次的用户消息 ID |
| `error` | `{"code", "message"}` 或 `null`。普通失败沿用终止 `error` 事件的安全错误码和文案。没有安全错误码时为 `null` |
| `tool_started` | 本轮是否已有工具开始执行 |
| `failed_at` | ISO-8601 UTC 时间 |

不记标记的情况：用户停止或取消；输入未被接收
（`input_not_received`）；递归上限、内容安全与内容过滤的中断；用户消息已不在可见
记录里。标记靠本轮的输入回执定位用户消息，所以只在开启检查点的会话里产生。
关闭检查点的交互主会话用 `failed_turns`（整轮回滚后可一键重试）。

同一条消息再次失败时，用新的 `failure_id` 替换原标记。只有同一回合从检查点
继续并成功完成时才删除该消息的标记，被中断或又进入工具等待都不算完成；删除发生在本次调用的 `chain_end` 组装之前。放弃未完成轮次、
之后新消息的成功或失败都不影响已有标记。回退删掉的消息连同其标记一起移除；分叉出的
新会话从空列表开始。每个会话最多保留最近 20 条。

标记随会话保存，并在三处下发：

- 订阅会话流得到的 `snapshot` 总是带 `turn_failures`，没有标记时为 `[]`。
- 终止 `error` 事件与随后的 `chain_end` 带 `turn_failures`。`stream_end` 不带。

消费规则：事件里缺少 `turn_failures` 键时保留客户端现有列表；带了这个键（包括 `[]`）
就用它整体替换现有列表。`tests/fixtures/conversation_feed/` 中的
`kept_input_failed_turn.json` 是这项能力的消息样本。

## 验证

每个 Extension 至少验证：

1. Extension 关闭时 Core 能启动，且不出现扩展路由和工具。
2. Extension 启用时 manifest、资源和依赖能解析。
3. Extension 的数据库、网络或外部服务不可用时状态为 `degraded`，Core 仍可运行。
4. 所有资源 ID 无冲突。
5. Extension 关闭或降级时，历史 Workflow 可读但所有写入和执行入口返回不可用。
6. `python -m pytest -q` 通过。
