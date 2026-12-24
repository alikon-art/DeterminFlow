# DeterminFlow Core 文档索引

产品定位见 [`../PRODUCT.md`](../PRODUCT.md)，插件页面与设置的设计说明见 [`../DESIGN.md`](../DESIGN.md)，
许可说明见 [`../LICENSING.md`](../LICENSING.md)。

这些文档说明 Core 的行为和插件开发约定。文中提到的 HTTP 路径、事件和数据结构是界面、插件与 Core 之间的内部约定，
可能随版本变化，不是对外集成接口的文档。

## 架构与 Workflow

| 文档 | 内容 |
|---|---|
| [architecture.md](architecture.md) | Core 与插件的边界、启动流程、资源分层合并、节点失败恢复 |
| [workflow-validation-retry.md](workflow-validation-retry.md) | 输出校验、原会话修复、打回上游与自动重试 |
| [workflow-output-artifacts.md](workflow-output-artifacts.md) | Agent 节点输出文件在每次尝试前的清理 |
| [process-cleanup.md](process-cleanup.md) | 脚本节点与 `execute_command` 的进程停止边界 |
| [moderation-recovery.md](moderation-recovery.md) | 内容审核失败后的一次恢复 |
| [storage-retention.md](storage-retention.md) | 会话与 Workflow Task 的自动归档和删除 |

## 会话与检查点

| 文档 | 内容 |
|---|---|
| [session-checkpoints-storage.md](session-checkpoints-storage.md) | 检查点的配置、SQLite 要求和清理 |
| [session-checkpoint-control.md](session-checkpoint-control.md) | 停止、状态查询、同步工具超时和恢复 |
| [session-checkpoint-branches.md](session-checkpoint-branches.md) | 会话历史的回退、编辑与分叉 |
| [session-checkpoint-recipient-rules.md](session-checkpoint-recipient-rules.md) | 每轮结果由谁接收、何时清理检查点 |
| [session-input-receipts.md](session-input-receipts.md) | 输入是否已被接收的状态 |
| [session-index-database.md](session-index-database.md) | 本机数据库、会话索引与维护命令 |
| [chat-resource-mentions.md](chat-resource-mentions.md) | 输入框用 `@` 引用资源 |

## 工具、模型与用量

| 文档 | 内容 |
|---|---|
| [tool-results.md](tool-results.md) | 工具结果的统一格式和成败判定 |
| [provider-reasoning.md](provider-reasoning.md) | 各模型供应商的思考与推理参数 |
| [llm-pricing.md](llm-pricing.md) | 调用级用量与计价配置 |
| [token-calibration.md](token-calibration.md) | Token 计数与按模型校准 |

## 插件与设置

| 文档 | 内容 |
|---|---|
| [extension-development.md](extension-development.md) | 插件开发：路由、工具、模型供应商、会话运行时 |
| [plugin-packages.md](plugin-packages.md) | 插件包格式、安装、版本锁定和签名分发 |
| [settings-extension-contract.md](settings-extension-contract.md) | 插件设置分类 |

## 账号、资源广场与版本

| 文档 | 内容 |
|---|---|
| [core-account-profile.md](core-account-profile.md) | 统一账户的公开资料 |
| [resource-marketplace.md](resource-marketplace.md) | 资源广场、Skill 安装更新与投稿 |
| [community-updates.md](community-updates.md) | 社区版各版本更新 |
