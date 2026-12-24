# 会话检查点停止与查询

本文说明检查点会话的停止、状态查询和恢复。总开关或当前会话类型开关关闭时，新 stop 入口调用原 abort；新增同步超时和执行跟踪不启用。原 `/abort` 与普通取消仍保留其放弃本轮检查点的行为。

## 生命周期

`control_state` 只属于新控制响应和内存中的调用生命周期，不写入 Session JSON 已有 `status`。运行中为 `running`，收到 stop 或同步工具超时后为 `stopping`；只有实际同步 Future 与原生异步清理 Task 全部退出后才变成 `stopped`，正常运行完毕为 `idle`。冷加载没有活动调用时，若原生 `snapshot.next` 非空则返回 `resumable`。

stop 及时返回，不等待调用串行锁。status 也不获取该锁；活动 Session 直接查询内存，检查点存储掉线仍能取消和查询，新运行继续按既有规则返回 503。重复 stop 只转发一次取消。终态事件发出后调用方断线或再次 cancel，不会中断清理等待。

同步线程仍存活时，原 `_invoke_lock`、`invocation_active` 和 Workflow 子任务占用继续保留。普通 message、resume 不能在 `stopping` 期间重入，后续 fork/switch 必须沿用同一限制。Workflow/Cron 自己的执行超时同样先 stop 并等待真实退出；Workflow 保留原 Session，等待显式继续，不通过外层自动 retry 新建 Session。关闭对应开关时保留原超时处理。

用户 stop 的本次终态为 `cancelled`；同步工具超时为 `failed`，安全错误码为 `tool_timeout`；Workflow/Cron 自身超时为 `failed/execution_limit`。可以在清理等待之前结束本次事件流，但控制状态仍为 `stopping`；实际退出后只更新控制状态，不再发第二个结束事件。停止后的迟到工具完成回调不能放行 Workflow 下游。

## 状态内容

停止和查询返回同一种状态：

| 字段 | 含义 |
| --- | --- |
| `checkpoint_enabled` | 当前会话是否使用检查点 |
| `control_state` | `running`、`stopping`、`stopped`、`idle` 或 `resumable` |
| `reason` | 停止原因，例如 `user_stop` |
| `active_tools` | 尚未退出的工具：名称、调用 ID、已运行秒数、等待秒数、阈值和是否超时 |

Workflow 节点会话的停止和查询经过所属 Task 校验。绑定了单个会话的连接不能控制其他会话。

`active_tools` 包括仍未退出的受管同步工作和异步工具清理，同一工具调用合并展示。`elapsed_seconds` 从该次工具调用开始计时；`waiting_seconds` 从进入 stopping 开始计时。只有异步清理时 `timeout_seconds` 可以为 null；此配置不添加异步工具总超时。内存中的 stop 原因保留最先发生者，先用户 stop 后跨过同步阈值仍记录错误日志和 `timed_out=true`，本次取消不冒充同步超时失败。

## 同步超时配置与覆盖清单

`SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS` 默认 `60`；`SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES` 是工具名到正有限秒数的 JSON 对象，默认 `{}`。同名非机密配置可按现有方式写入 settings.json，环境变量优先。无新增前端设置交互，也无逐工具配置系统。

同一 `tool_call_id` 的多个 Core 受管同步阶段共享从工具入口开始的一条 deadline（截止时间）；阶段之间不会重新获得 60 秒。超过阈值后不再派发该调用的下一同步阶段。它约束 Core 等待同步阶段的时长，不给纯异步等待添加新的总截止时间。

| 工具或 Core 同步点 | 默认阈值（秒） | 可选覆盖建议（秒） | 适配范围 |
| --- | --- | --- | --- |
| `get_system_prompt` | 60 | 10 | StructuredTool 同步 func |
| `update_system_prompt` | 60 | 15 | 同上 |
| `list_agent_types` | 60 | 10 | 同上 |
| `get_agent_definition` | 60 | 10 | 同上 |
| `get_skills` | 60 | 30 | 同上 |
| `skill_manage` | 60 | 60 | 同上 |
| `skill_group_manage` | 60 | 30 | 同上 |
| `get_rules` | 60 | 30 | 同上 |
| `rule_manage` | 60 | 60 | 同上 |
| `rule_group_manage` | 60 | 30 | 同上 |
| `read_file` | 60 | 30 | 既有 `_run_io` 执行器 |
| `write_to_file` | 60 | 60 | 同上 |
| `replace_in_file` | 60 | 60 | 多个 I/O 阶段共用该调用 deadline |
| `search_files` | 60 | 60 | rg 仍保留自身 30 秒，Python 降级受管 |
| `search_file` | 60 | 60 | 既有 `_run_io` 执行器 |
| `list_files` | 60 | 60 | 同上 |
| `list_code_definitions` | 60 | 60 | 同上 |
| `apply_diff` | 60 | 60 | 多个 I/O 阶段共用该调用 deadline |
| 插件声明的同步 StructuredTool func | 60 | 按工具自身职责配置 | 保留宿主 owner 检查、callbacks、ID 注入 |
| `execute_command` | 既有默认 60、可配置至 300 | 沿用旧配置 | 继续使用[进程组终止与清理](process-cleanup.md)，不改为线程超时 |

覆盖建议不会自动生效，只有总默认值与明确配置的覆盖值生效。插件注册契约当前只允许 StructuredTool；仅实现 `_run` 的普通 BaseTool 子类被宿主拒绝。Core 只管理已声明的同步执行和自己的内部卸载点，不能终止第三方异步工具自行启动的后台线程，也不能强杀阻塞事件循环的第三方代码。

**默认60s是超时阈值，线程不退出则stopping无有限上限。** 超过阈值仍未退出时记录 error 级别日志，包含 Session ID、工具名和阈值，不包含参数或输出。同步线程不会被 asyncio 取消或超时强杀，Python 普通优雅退出也可能等待该线程；需要时退出并重启 DeterminFlow。

## 恢复和限制

- **并发工具 Task 与 Pending Writes**：新运行启用检查点时，每次模型返回的工具批次通过原生 `Send` 分为独立工具 task。同批工具保持并发，完成后经原生汇合节点统一路由。兄弟工具成功的 native pending writes 在失败恢复时被复用，不重复执行；原有白名单与轮次限制继续生效。
- **递归步数与剩余轮次**：`LANGGRAPH_RECURSION_LIMIT` 继续约束原有模型/工具业务节点预算；检查点模式只换算并补偿新增汇合节点的物理图步数，不增加模型或工具调用槽位。`max_rounds` 和持久化的 `remaining_rounds` 不变，关闭检查点时直接使用原配置值。
- **失败恢复（`input=None`）**：模型或工具抛出异常、既有重试用尽后，显式继续使用同一 Session、thread 与当前失败检查点，传入原生 `input=None`。不新建工具重试策略，不重新追加用户输入，不重放已持久模型用量。工具正常返回的业务错误字符串继续保留原语义，不等于图任务抛错。
- **`unknown_tool_calls` 披露**：恢复响应的 `checkpoint_recovery` 与恢复流的 `stream_start.checkpoint_recovery` 列出 `unknown_tool_calls`（工具名 `name`、调用 ID `tool_call_id`）。其唯一含义是：**可能已派发，但没有持久化结果，无法确认是否产生副作用**。列表只由原生状态及其成功 pending writes 推导，不新增派发标记或工具账本。日志只列同样的名称、ID 和该语义，不记录工具参数。
- **工具调用幂等 ID 透传**：Core 在单工具执行上下文 `get_session_context()["tool_call_id"]` 透传原模型调用 ID，作为工具可采用的幂等键；并行调用使用各自 ContextVar，同步工具由既有执行器传播上下文。`InjectedToolCallId` 的原生注入仍有效。MCP 请求通过 `_meta.tool_call_id` 和 `_meta.idempotency_key` 透传同一 ID，不改模型参数、不自行去重。当前 Session 启用检查点时，MCP 调用异常向原生图传播；关闭时保留旧错误字符串契约。

重启后不保留内存 stopping 标记，也不会自动继续；读取最后持久的原生检查点后显式恢复。正在停止的旧进程必须实际退出后再重启，不能让新旧进程同时拥有同一执行位置。

首次运行若在 context 准备或压缩阶段被停止，此时尚未进入原生图，可能没有该轮检查点，被取消的本轮准备操作不可恢复。
[输入接收状态](session-input-receipts.md)会明确该输入是否已被接收，未接收时需要重新发送。

[历史分叉](session-checkpoint-branches.md)复用 AgentSession.assert_checkpoint_idle，拒绝 running/stopping；真正变更在会话的串行边界内再次校验。终态事件发出后仍可能在等待清理，不能把它当作 idle。
