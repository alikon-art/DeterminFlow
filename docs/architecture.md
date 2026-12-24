# Core 与 Extension 架构

## 边界

Core 拥有 Agent Runtime、Workflow、Automation、Tool/MCP、工作目录和 Prompt 组装机制。Core 只定义 Extension 可以使用的端口，不包含小说等具体业务实现。

社区版以单进程在本机运行，默认只监听 `127.0.0.1`，数据保存在本机的 SQLite 和文件中。界面随官方桌面安装包提供，
源码不在本仓库。本文提到的 HTTP 路径是界面和插件使用的内部约定，可能随版本变化，不作为对外集成接口。

Extension 可以贡献：

- FastAPI Router，模型供应商也通过它提供
- Agent Tool Factory 与 Tool Group
- Prompt Context Provider
- Session Lifecycle Hook
- 会话运行时，例如调用本机 CLI 的委托会话
- Agent、Prompt、Skill/Rule Bundle、Workflow、Script Library 资源
- Health Check、设置表单、轻量静态页面和顶部状态

Workflow Node 类型由 Core 独占，Extension 只能组合现有 Node 的 Workflow 模板。

## 启动流程

```text
extensions.json / DETERMINFLOW_EXTENSIONS
  -> discover manifests and Python entry points
  -> validate Extension API version
  -> resolve dependencies topologically
  -> build namespaced resource snapshots and validate declarations transactionally
  -> initialize Core services
  -> run forward-only migrate and verify commands
  -> start Extension lifecycle hooks
  -> run Extension health checks
  -> mark Extension running
  -> register Extension tools
  -> reload layered resources from running Extensions
  -> build Agent graphs from active contributions
```

关闭时 Extension 按依赖顺序逆序停止，然后 Core 关闭 Session、Cron 和 MCP 资源。

生命周期状态如下：

| 状态 | 含义 |
|---|---|
| `disabled` | 已发现但未启用 |
| `discovered` / `loaded` | 已进入启用拓扑，声明已通过校验 |
| `starting` | 正在执行启动和健康检查 |
| `running` | 唯一可以激活工具、路由、会话运行时和资源的状态 |
| `degraded` | 本扩展加载、注册、启动或健康检查失败 |
| `blocked` | 依赖扩展未进入 `running` |

默认的非严格模式会隔离单个 Extension 的错误并让 Core 继续启动；`config/extensions.json` 中的 `strict_startup=true` 用于 CI 或开发期快速失败。注册、迁移、启动或工具安装中断时，Host 会撤销该 Extension 已安装的 Tool，并调用 `stop()` 清理。

## 资源流

输入：Core／用户 JSON、当前安装的 Extension 资源，以及 Agent 模型字段修改。

处理：Host 先用 Plugin Prefix 生成显式资源 ID mapping 和只读运行快照，再由
`LayeredJsonConfig` 按 owner 合并并检测冲突。Skill/Rule Bundle 保留 owner 与只读
来源元数据。

输出：Agent、Prompt、Skill、Rule 和预设短语使用的 resolved config。

Extension 提供的 Agent、Prompt、Skill、Rule、分组和预设短语在运行时只读，始终使用安装版本的定义。
仅插件 Agent 的 `model` 和 `model_params` 可修改：在插件默认定义上按这两个顶层字段合并，
只把与默认值不同的字段保存在 `config/extension-overrides/`，改回默认值即删除记录；
`model_params` 作为一个字段整体替换，不与默认参数字典递归合并。Core 内置与用户条目仍完整保存在基础配置文件。
显式修改插件禁改字段或删除插件条目返回 HTTP 403，`detail.code=extension_resource_read_only`，
附带 `resource_type`、`section`、`resource_id`、`resource_owner`、`fields`、`operation`；
配置管理器的启动同步与整份保存忽略插件禁改字段的差异，不生成整条副本或 `deleted` 标记。

管理 API 在插件条目上附加响应专用的 `resource_access`，不写入配置文件：

```json
{"resource_access": {"owner": "plugin-id", "editable_fields": ["model", "model_params"]}}
```

`editable_fields` 是可修改的顶层字段白名单，Agent 仅包含 `model`、`model_params`；
Prompt、Skill、Rule、分组和预设短语为空数组。Core 内置与用户条目省略此字段，保留原有编辑权限。
既有 `resource_owner`／`resource_read_only` 来源字段保持兼容；它们描述文件来源，不能代替配置写入权限。
元数据和写入校验共用策略模块的白名单，以及 `owners()` 和现有 Bundle 归属，不按 ID 前缀推断。
两者均包含仍已安装但停用的插件声明；与其同 ID 的本地 Skill／Rule 仍受既有写入策略限制。

界面按白名单锁定字段和删除操作，仍允许查看、筛选、展开和使用资源。插件 Agent 保存只提交
发生变化的模型字段，不提交可见性；分组删除同时检查自身归属和插件成员，避免间接改变插件归属。
通用 HTTP 客户端保留结构化 403 的全部 `detail`，显示插件只读原因、条目、owner、字段和操作。

Skill／Rule 的 ID 只要由插件在任一配对段声明，就归插件拥有；基础配置中该 ID 在
`skills`／`skill_configs` 或 `rules`／`rule_configs` 两段的旧条目均不参与生效值。
插件未声明的一段为空，由现有 Core getter 提供默认运行时值，不复制本地旧值。

首次迁移在覆盖文件同目录的 `.json.lock` 上用 `fcntl.flock` 串行化，取得锁后重新读取
基础文件与覆盖文件，判断是否仍有旧格式或基础文件残留。先为将被改写的原件保存
同目录 `.bak-*` 备份；基础配置和覆盖配置共用 UTC 时间戳。清除基础配置的插件条目后，
最后写入 `schema_version=2`，覆盖中只保留上述模型差异。版本标记与无基础残留共同保证幂等；
第二个加载者在锁内复读后不重复迁移。日志只记录来源、资源类型、条目 ID、字段名，不记录值。
所有原子写入使用独立临时文件，替换时保留原文件权限；新文件与备份严格为 `0600`。
停用但仍有已加载资源层的插件保留合法模型差异，运行时隐藏，恢复运行后生效；
无法取得当前默认定义的插件／已删除条目不保留活动覆盖，原数据留在备份中，避免不明旧值在日后重新生效。
安装预检仅验证资源，不执行迁移。`GET /api/extension-resource-overrides` 只读返回修改条目的
来源、启用状态、字段、插件默认值与生效值；只公开常规模型控制的标量值，任意 Provider 扩展参数脱敏为
`[redacted]`，不读取或返回模型供应商凭据。此查询不触发迁移或写盘。

迁移前的文件预演使用轻量入口
`src.resources.layered_json.preview_override_migrations(stores)`，不加载 Host、运行配置或插件代码。
`stores` 是一组显式构造的 `LayeredJsonConfig`：提供基础配置路径、覆盖文件路径、
带 owner 的资源层以及配置节名称。例如，使用 `python -B` 执行：

```python
import json
from pathlib import Path
from src.extension_api.registrar import OwnedPath
from src.resources.layered_json import LayeredJsonConfig, preview_override_migrations

stores = [LayeredJsonConfig(
    Path("config/agents_config.json"),
    [OwnedPath("plugin-id", Path("installed-resources/agents.json"))],
    dict_sections=("agents",), resource_type="agents",
    override_file=Path("config/extension-overrides/agents_config.json"),
)]
print(json.dumps(preview_override_migrations(stores), ensure_ascii=False, indent=2))
```

输入须使用与启动时相同的有效资源 ID 和资源层快照，不会自动发现或启动插件。输出仅有
`source`、`resource_type`、`resource_id`、`retained_fields`、`discarded_fields`；
`source=base_config` 表示基础配置中将移出的插件条目，`extension_overrides` 表示覆盖文件。
字段名包含配置节前缀。
丢弃字段的 `differs_from_default` 为布尔值，无对应 owner／条目默认定义时为 `null`（未知），
默认定义缺少该字段视为不同。`deleted` 标记单列丢弃。预演不输出字段值、不创建目录或备份、
不改写任何输入；真正启动迁移复用相同的字段判定逻辑。

## Workflow 与 Script

Extension Workflow 是不可变模板，启动时 provision 到运行目录。用户修改后的定义不会被 Extension 更新覆盖，运行 Task 继续使用自身 Snapshot。上游已删除且用户未修改的脚本会同步删除；用户修改过的脚本会保留，并在 `.extension.json` 的 `orphaned_files` 中记录。

只有 owner 处于 `running` 的 Workflow 才能创建、编辑或执行。Extension 不可用时仍可读取既有 Task 和 Run 历史，避免故障期间丢失诊断入口。

### 节点失败恢复

失败恢复属于 Core 编排能力，与 Agent、Script、Approval 或 Subprocess 插件实现无关。每个节点可配置首次失败后的 `auto_retry_count`、固定 `auto_retry_interval_seconds` 和重试耗尽后的 `fail_auto_skip`。默认均关闭；自动重试最多 20 次、间隔最多 86,400 秒。重试复用原 Task 的 definition snapshot（定义快照）、参数、workspace（工作空间）和首次冻结的节点输入，已完成节点、并行分支与循环迭代不会重跑。Subprocess 内部状态继续保留在父节点 `child_states`，由父 Subprocess 节点负责恢复调度。

失败节点详情提供原地“重试”和“跳过”。两个 mutation 都要求客户端提交当前 `expected_attempt_count`，用 CAS（比较并交换）拒绝过期或并发操作；对应接口为 `POST /api/workflows/{workflow_id}/tasks/{task_id}/nodes/{node_id}/retry|skip`。自动等待使用持久化 `retry_waiting`，人工操作或进程恢复使用 `resume_pending`，启动恢复器会继续到期重试和中断中的任务。每次尝试保留 trigger、时间、Session 与错误历史，累计 Token 不因重试清零。该能力提供 at-least-once（至少一次）执行保证；有外部副作用的插件仍必须自行保证幂等。

Script Library 使用按 owner 合并的只读 Plugin 目录；重复 `(group, script)` 会在
启动时拒绝。Task 创建时冻结 owner、revision、entrypoint 与文件摘要，执行前再次
核验，避免 Plugin 更新或文件漂移改变已创建 Task 的执行代码。

## 用户消息附加信息

Core 可以在新一轮真实用户消息前附加 `config/user_injection_config.json` 中启用的
Sections。`USER_MESSAGE_INJECTION_ENABLED` 是系统级总开关，默认开启以兼容现有行为；
关闭后，Core 不读取或附加任何 Section，也不生成对应的注入元数据，但保留已有 Section
配置供以后重新启用。

该开关只控制 Core 管理的用户消息附加信息。历史消息、工具调用结果和 System Prompt
都不受影响。

用户原话保存在 `content` 中，附加 Section 位于 `<SYSTEM_INJECTION>`。这些标记只存在于入模消息，
不会覆盖 `record` 或 `context.messages` 中的原始 `content`。重启、冷加载和未压缩上下文恢复时，
Core 根据持久化的 `injection_meta` 重建相同入模消息。界面默认只在用户气泡显示 `content`，
把系统附加信息放入默认折叠的“系统注入信息”。

供应商额度、鉴权、权限和非法请求属于永久性失败，Core 不在传输层重试；公开事件只给
`provider_error_code`，不回传原始供应商报文。取消调用必须结算持久状态，不能留下 `streaming`。

## 工具清单与入参校验

Prompt 检查面板优先展示热会话已经绑定的工具。会话冷卸载后不再保留
`session.tools`；检查面板只根据当前 AgentDefinition 与工具注册表重新解析工具清单，
不创建模型客户端、不编译 Graph，也不改变会话驻留状态。检查面板的“入模消息”直接从当前
`lc_messages` 生成，只保留模型协议实际接收的字段；不得使用展示权威 `record` 或 Core 内部追踪
元数据冒充入模上下文。工具定义保留与 `bind_tools` 相同转换路径产生的完整 Schema。
独立“系统提示词”页面只展示选中会话的 System Prompt 与其工具定义，不重复展示会话元信息、
入模消息或原始工具 JSON。工具展开区把 `bind_tools` 的标准 JSON Schema 转译为工具用途、
action 语义、参数类型、必填状态、允许值和约束；产品特定说明仍由 Plugin 的 Schema 提供，
Core 不猜测参数含义。工具清单使用紧凑的通用折叠行，折叠态只承担工具识别与契约数量摘要，
展开态再呈现结构化操作和参数；Core 不按工具名、Plugin 或产品来源切换专属展示。

工具调用的入参校验失败由 ToolNode 返回结构化字段规则，不回显原始输入、内部注入参数或
自定义异常正文。模型可以修正后重试；同一用户轮次重复相同工具与相同无效参数时，Core 仅在
ToolNode 入口跳过该次调用并返回 `invalid_argument` / `repeated_invalid_call`，同批其他调用继续执行并保留各自结果。
整批均被重复参数保护拦截时，下一次模型请求不再提供工具，让模型根据已有结果总结完成与未完成项；
若模型仍输出调用，配对记录 `tool_recovery_stopped` 并结束，避免空转。新用户轮次不继承该限制，业务失败也不按参数
错误去重。工具执行期异常（网关拒绝、超时等）保持原异常传播和会话安全失败，不得误分类为
字段反馈，也不得在错误处理中二次抛出 AttributeError 遮盖原因；取消不得被吞掉。
最后一个模型轮次只用于回答，不再提供工具；模型仍输出调用时，配对记录“未执行”。

流式工具参数按协议字典读取调用 ID、索引及参数片段。工具回调、图节点返回的跳过结果和
中断收尾共同保证一个调用只有一个终态；前端展示及持久化记录均不能将未知结果标为完成。
检查面板的参数摘要从正式 Schema 生成，保留联合类型、可空性、数组元素及约束。

## 会话运行时

默认会话由 Core 的 Agent Runtime 执行。Extension 可以用 `registrar.add_session_runtime()` 声明另一种会话运行时，
由它执行每一轮对话，Core 继续负责会话记录、工具桥接、审批、用量记录和中止。官方插件 `cli-agents` 用这种方式调用
使用者本机已安装并登录的官方 CLI。声明方式见 [extension-development.md](extension-development.md#会话运行时)。

## 界面扩展

可安装 Plugin 需要轻量可视化配置时，使用 manifest `[page]` 声明的静态页面，在 Plugin 管理详情中加载；
常规配置优先使用 Core 根据 `settings.schema.json` 生成的通用表单。插件不能加入需要编译的界面模块。

插件管理页面展示已安装 Plugin Package 的 manifest、依赖、能力、运行状态、降级原因与配置入口；安装、升级、启用、停用与卸载统一写入暂存状态（`restart_required=true`），在下次 Core 主进程重启时生效。详见 [plugin-packages.md](plugin-packages.md)。

Plugin 静态页面不作为安全沙箱；Plugin Backend 与 Core 同进程、同权限运行。
