# 工具结果契约

本文定义模型看到的工具结果格式，以及 Core 判定工具成败的规则。它适用于 Core 内置工具和所有插件工具，是产品无关的通用契约。产品插件在此基础上定义自己的具体原因（`reason`）、状态字段和传输细节，但不得改动本文的字段含义。

设计依据：MCP 规范把工具执行失败作为结果返回给模型（含参数校验失败，见 SEP-1303）；错误类别沿用 Google API 通用错误码（AIP-193），具体原因与出错字段分别对应其 `ErrorInfo.reason` 与字段违规列表。

## 外壳

### 成功

```json
{"ok": true, "status": "done", "data": {}, "notices": ["已忽略与当前动作无关的参数 limit"], "context": {}}
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `ok` | 是 | 固定为 `true` |
| `status` | 否 | 省略等于 `done`。取值见下表 |
| `data` | 否 | 工具自身的结果数据，格式由工具定义 |
| `notices` | 否 | 不影响结果、但模型需要知道的事实，如已忽略的参数、结果已截断。最多 5 条，每条不超过 200 字 |
| `context` | 否 | 与本次结果无直接关系的附加信息，键由产品定义 |

| `status` | 含义 | 模型应如何对待 |
|---|---|---|
| `done` | 已按请求完成 | 依据 `data` 继续 |
| `declined` | 用户拒绝了这次待确认操作 | 不算失败；不要在没有新用户意图时重复提出同一操作 |
| `revision_requested` | 用户要求修改后再提 | 不算失败；按 `data.instruction` 修改 |
| `expired` | 待确认操作超时未处理 | 不算失败；需要时重新提出 |

后三种状态只出现在需要用户确认的操作上，由工具在确认流程结束后返回。

### 失败

```json
{
  "ok": false,
  "error": {
    "code": "not_found",
    "reason": "chapter_not_found",
    "message": "第 50 章不存在，这本书目前有第 1 到 20 章。",
    "retry": "fix_arguments",
    "fix": {"fields": [{"name": "chapter_number", "problem": "out_of_range", "expected": "1-20", "received": 50}]},
    "state": {"chapters": {"first": 1, "last": 20}},
    "trace_id": "example-0000000000"
  }
}
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `code` | 是 | 错误类别，只能取下文的固定集合 |
| `reason` | 是 | 具体原因，`snake_case`，最长 64 字符。由产生错误的一方定义并保持稳定，用于统计和针对性处理 |
| `message` | 是 | 给模型看的一句话 |
| `retry` | 是 | 下一步怎么做，取值见下文 |
| `fix` | 否 | 机器可读的修正提示 |
| `state` | 否 | 对下一步有用的当前事实 |
| `trace_id` | 否 | 排查用追溯码；模型不主动转述 |

失败外壳也可以带顶层 `context`，含义与成功外壳相同。

## 错误类别

| `code` | 何时使用 | 默认 `retry` |
|---|---|---|
| `invalid_argument` | 参数缺失、类型错误、取值非法、参数组合不成立 | `fix_arguments` |
| `not_found` | 参数指向的对象不存在 | `fix_arguments` |
| `already_exists` | 要创建的对象已存在 | `refresh_first` |
| `failed_precondition` | 当前状态不满足执行条件：缺少必要上下文、前置步骤未完成、对象状态不允许 | 按原因选择 `fix_arguments` 或 `ask_user` |
| `aborted` | 并发冲突：版本已变化、同类任务正在运行、价格或范围已变化 | `refresh_first` |
| `permission_denied` | 当前用户或会话无权执行 | `stop` |
| `resource_exhausted` | 额度、余额、频率或轮次上限 | 余额与上限用 `stop`，频率限制用 `retry_later` |
| `deadline_exceeded` | 执行超时 | 只读用 `retry_later`；可能已产生效果的操作用 `refresh_first` |
| `unavailable` | 依赖服务暂时不可用 | `retry_later` |
| `cancelled` | 被用户或系统停止，未完成 | `stop` |
| `internal` | 未预期的内部错误 | `stop` |

同时适用多个类别时，选最具体的一个。状态不对用 `failed_precondition`；对象不存在用 `not_found`；并发导致的冲突用 `aborted`。

## `retry` 取值

| 取值 | 含义 |
|---|---|
| `fix_arguments` | 按 `fix` 和 `message` 修改参数后再调用；不得原样重试 |
| `refresh_first` | 先重新读取当前状态，再决定是否重做 |
| `retry_later` | 同样的参数可以稍后再试一次；再次失败就停止 |
| `ask_user` | 需要用户提供信息或做决定，先向用户说明 |
| `stop` | 本轮不要再尝试，向用户说明结果和原因 |

同一轮里同一个 `reason` 连续出现两次，模型应停止尝试并说明卡在哪里。原样重复未通过校验的调用会被 Core 直接拦截。

## 字段内容规则

**`message`**

- 一句话，写清"哪里不对"和"现在是什么情况"。
- 使用会话语言，当前默认简体中文；使用业务名称。
- 不超过 200 字。
- 不出现 HTTP 状态码、异常类名、堆栈、凭据、内部协议词，也不复制大段用户内容。

**`fix`**

```json
{"fields": [{"name": "start_line", "problem": "invalid_type", "expected": "整数，从 1 开始", "received": "first"}],
 "example": {"file_id": "f_1", "version": "v3", "start_line": 1}}
```

- `fields[].name`：工具参数路径，嵌套用点号，如 `content.title`。
- `fields[].problem`：`missing`、`invalid_type`、`invalid_value`、`out_of_range`、`not_allowed`、`conflict` 之一。
- `fields[].expected`：期望的类型、格式或范围，简短文字。
- `fields[].allowed`：可选值列表，最多 20 项。
- `fields[].received`：只回显简单值，字符串截断到 80 字符；长文本不回显。
- `example`：可选，一组最小的合法参数。

**`state`**

只放帮助下一步的事实，例如可用范围、最新版本、正在运行的任务、缺少的前置步骤、少量候选对象。列表最多 20 项。键名由产品定义。

**大小**

整个 `error` 对象序列化后不超过 4 KB。超出时截断列表，并在 `message` 或 `notices` 中说明。

## 何时报错

报错表示这次调用没有按请求完成，模型需要换做法或告诉用户。能完成的调用不报错。

| 情况 | 结果 |
|---|---|
| 查询完成，但结果为空或对象内容尚未生成 | 成功，在 `data` 中写明状态 |
| 输入能无歧义理解（见"输入宽容"） | 成功，按理解执行 |
| 提供了对所选动作不起作用的已定义参数 | 成功，忽略该参数并写入 `notices` |
| 参数缺失、类型错误、取值非法且无法推断 | `invalid_argument` |
| 参数指向的对象不存在 | `not_found`，在 `state` 给出可用范围或候选 |
| 缺少必要上下文、前置步骤未完成 | `failed_precondition`，在 `state` 给出候选或缺少的步骤 |
| 版本已变化、同类任务正在运行 | `aborted`，在 `state` 给出最新版本或运行中的任务 |
| 无权限、余额不足 | `permission_denied`、`resource_exhausted` |
| 依赖服务暂时不可用、超时 | `unavailable`、`deadline_exceeded` |
| 用户拒绝、要求修改、确认过期 | 不是失败，用成功外壳的 `status` 表示 |

"空"与"不存在"的区分：对象类型存在、只是还没有内容，算成功；所给标识本身指向不存在的对象，才算 `not_found`。

工具应把可预期的失败作为外壳返回，而不是抛出异常。工具抛出的异常仍按现有执行与恢复语义处理：本轮失败，进入恢复流程。

## Core 的判定规则

- `ok` 为 `false` 时，工具消息的原生状态为 `error`。支持原生失败标志的模型供应商（如 `is_error`）据此获得标志；不支持的供应商通过结果中的 `ok` 识别。
- 工具状态（`tool_status`）：
  - `ok: false` 且 `code` 为 `cancelled`：`cancelled`；
  - 其他 `ok: false`：`failed`；
  - `status` 为 `declined`、`revision_requested` 或 `expired`：`cancelled`，不计为失败；
  - 其余：`completed`。
- 结果不是带 `ok` 字段的 JSON 对象时（正文结果，或尚未纳入本契约的工具）：带 `error` 对象的记为 `failed`，其余按工具消息的原生状态判定。

## Core 自身产生的错误

| 场景 | `code` | `reason` | `retry` |
|---|---|---|---|
| 参数未通过校验 | `invalid_argument` | `arguments_invalid` | `fix_arguments` |
| 原样重复本轮未通过校验的调用 | `invalid_argument` | `repeated_invalid_call` | `stop` |
| 整批调用都被重复拦截，后续调用不再执行 | `cancelled` | `recovery_stopped` | `stop` |
| 本轮工具调用次数已达上限 | `resource_exhausted` | `tool_round_limit` | `stop` |
| 工具不适用于当前会话 | `failed_precondition` | `tool_scope_mismatch` | `stop` |
| 本轮被用户停止或中断时尚未返回的调用 | `cancelled` | `interrupted` | `stop` |
| 本轮异常结束时尚未返回结果的调用 | `internal` | `tool_call_incomplete` | `stop` |
| 其他工具守卫拒绝执行 | `permission_denied` | `tool_guard_rejected` | `stop` |

参数校验失败时，Core 把校验器给出的每个出错字段写入 `fix.fields`，不回显参数原文。

## 工具图片原因

插件工具用 `tool_image_result()` 返回图片。成功时 `data` 只有 `text` 和 `tool_image_ref`（`sha256`、`content_type`、`width`、`height`、`size`），不含图片数据。`text` 按 JSON 编码后的长度最多 1500 个字符，超出部分截掉并以“…”结尾：`tool_end` 事件只带结果的前 2000 个字符，整个结果须放得下，引用才能解析。失败时按下表填写：

| `reason` | `code` | `retry` | 情况 |
|---|---|---|---|
| `workspace_image_unsupported_model` | `failed_precondition` | `ask_user` | 当前模型的配置写明不支持图片输入 |
| `workspace_image_unsupported` | `failed_precondition` | `ask_user` | 不是支持的图片格式 |
| `workspace_image_too_large` | `failed_precondition` | `ask_user` | 图片或本轮图片总量超过限制 |
| `workspace_image_corrupt` | `failed_precondition` | `ask_user` | 图片损坏或与引用不一致 |
| `tool_image_session_missing` | `failed_precondition` | `stop` | 调用时没有可用的会话 |
| `tool_image_unsupported_runtime` | `failed_precondition` | `ask_user` | CLI 会话的运行时没有声明 `tools.images` |
| `tool_image_storage_failed` | `unavailable` | `retry_later` | 图片保存失败 |
| `tool_image_missing` | `not_found` | `refresh_first` | 送给模型时图片已不在或已损坏 |

一轮里的图片超过上限时，Core 保留最新的。较早的结果在发给模型的副本里改为成功外壳，`data.image` 写明已被更新的截图取代。

聊天记录按引用取图：`GET /api/sessions/{session_id}/tool-images/{sha256}`。权限与读取会话详情相同，只返回该会话自己的图片，响应可在浏览器里私有长缓存。摘要不合格式、图片不存在、会话已归档或删除时返回 404。

## 技能读取原因

| `reason` | `code` | `retry` | 情况 |
|---|---|---|---|
| `skill_not_found` | `not_found` | `fix_arguments` | 技能不存在或对当前会话不可见，两者不区分 |
| `skill_resource_not_found` | `not_found` | `fix_arguments` | 资源文件不存在；`state.resources` 列出可读资源 |
| `skills_access_denied` | `permission_denied` | `stop` | 会话没有可识别的调用身份 |
| `skills_read_failed` | `internal` | `stop` | 读取时出现未预期的错误 |

## 输入宽容

Core 在参数校验前统一做一项转换：参数在 Schema 中声明为整数（含可为空的整数）、而模型传入的是纯整数字符串时，转换为整数。纯整数字符串指去掉首尾空白后，只由可选正负号和数字组成。

其他类型不做自动转换。产品可以在自己的校验层增加更多宽容规则，但必须是无歧义的。

## 正文结果

以正文为主的成功结果，例如技能说明，可以直接返回正文文本，避免 JSON 转义增加长度、降低可读性。Core 把它记为成功。失败仍须使用失败外壳。

## 适用范围

| 工具 | 状态 |
|---|---|
| Core 自身产生的错误（见上表） | 使用外壳 |
| 技能读取工具 | 失败使用外壳；成功返回技能正文 |
| 其他 Core 内置工具（会话管理、执行类等） | 尚未纳入，按"Core 的判定规则"最后一条判定 |

## 插件扩展点

| 内容 | 由谁定义 |
|---|---|
| `reason` 取值目录 | 产生错误的产品或插件 |
| `state` 与 `context` 的键 | 产品 |
| 用户可见文案 | 产品前端，依据 `code` 与 `reason` 映射 |

产品文档应引用本文，只补充产品专有内容，不重复字段定义。
