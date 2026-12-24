---
name: skill-rule-authoring-guide
description: >-
  创建、更新、修补、删除、分组或排查 DeterminFlow Skill 与 Rule 时必须加载此技能；也适用于判断知识应进入 Skill、强制约束应进入 Rule、运行时 Skill 来源目录与版本化 Core Skills 的边界、Plugin 只读资源以及幽灵配置清理。
metadata:
  version: 1.1.1
  author: DeterminFlow
  language: zh-CN
---

# Skill 与 Rule 编写指南

## 先做存储判断

| 内容 | 目标 |
|---|---|
| 可复用的操作步骤、领域方法、检查清单 | Skill |
| 每次都必须遵守的简短行为约束 | Rule |
| Agent 的身份、工具和模型边界 | Agent Definition |
| 通用 system prompt 结构 | Prompt Template |
| 一次性事实或项目临时说明 | 不创建 Skill/Rule |

不要把同一要求同时复制到 Skill、Rule 和 Prompt。Rule 说明“必须/禁止什么”，Skill 说明
“在某类任务中怎样做”。

## 来源与存储边界

1. `src/core/defaults/skills/` 是随 Core 源码和发行版发布的通用版本化 Skills。
2. `data/skills/builtin/` 是由 Core 自动同步的只读运行时副本。
3. `data/skills/local/` 是用户可通过管理工具修改的本地 Skills。
4. `data/skills/marketplace/` 是资源广场负责安装、校验和卸载的只读内容。
5. Plugin bundle 提供的 Skills/Rules 是带 owner 的只读资源；修改它们要回到 Plugin 源码。

Core 启动会把版本化 Skill 镜像到 `data/skills/builtin/`，并修复其中的内容漂移。
需要修改内置或广场 Skill 时，先复制为新的本地 Skill ID，再写入 `data/skills/local/`；
不允许用同 ID 遮蔽其他来源。`skill_manage` 只修改本地 Skills，不会把内容自动回写到
版本化源或受管目录。

因此：

- 普通用户或实例级资源使用管理工具，内容写入 `data/skills/local/`。
- 随 Core 发版的 Skill 必须修改版本化源、增加测试，再执行 provisioning（供应同步）。
- 资源广场 Skill 只能通过广场生命周期更新或卸载，溯源继续保存在
  `data/resource-provenance.json`。
- Rule 当前只有运行时与 Plugin 层，不要虚构 `src/core/defaults/rules/`。

## Skill 格式

每个 Skill 是目录中的 `SKILL.md`：

```text
skill-name/
├── SKILL.md
├── scripts/
├── references/
└── assets/
```

目录名和 frontmatter `name` 使用相同 kebab-case（短横线命名），只能包含小写字母、数字和
单个连字符。最小 frontmatter：

```yaml
---
name: example-guide
description: 在什么任务、操作和故障场景下必须加载，以及它解决什么问题。
---
```

Description 是发现入口，必须包含触发条件；不要把“何时使用”只写在 body。Body 使用
祈使句，给出必要顺序、决策点、验证和常见失败。SKILL.md 保持聚焦，详细资料放
`references/`，确定性重复操作放 `scripts/`。

可选内容元数据放在 `metadata`，它们会随 Skill 复制：

| 字段 | 用途 |
|---|---|
| `display_name` | 面向人的显示名称；缺省时使用 `name` |
| `version` | SemVer 版本；本地可缺省，资源广场投稿必填 |
| `author` | 作者或组织；本地可缺省 |
| `language` | 主要语言，如 `zh-CN` |
| `tags` | 搜索与筛选标签 |
| `determinflow.scope` | 可选；仅工作流专属时写 `workflow` |
| `determinflow.requires_plugins` | 依赖的 Plugin 标识列表 |
| `determinflow.requires_apps` | 依赖的 App 标识列表 |

Core 版本约束使用顶层 `compatibility`，工具权限使用顶层 `allowed-tools`。`enabled`、
`auto_inject`、`priority`、`agent_types`、`scope_override` 和分组属于本地运行设置，不写进
`SKILL.md`。旧 `category`、`metadata.marketplace.*` 与 `determinflow.requires_core/tools`
仍可读取，但再次保存时会迁移到上述标准字段；未知 metadata 与扩展 frontmatter 原样保留。
不要为了通过本地加载而伪造作者或版本。

## Rule 格式

Rule 位于 `data/rules/{rule-id}/RULE.md`，最小 frontmatter 包含 `name` 与
`description`，body 只写可判断、可执行的约束。规则应满足：

- 能明确判断是否违反；
- 适用范围与例外清楚；
- 不重复上层系统约束；
- 不把长流程或教学说明塞入 Rule。

## 使用管理工具

读取使用 `get_skills`、`get_rules`。修改使用专用工具，不直接编辑运行时目录。
`get_skills` 按调用方 Agent 的服务端会话身份过滤：`enabled`、`agent_types`、
`visible_skill_group_ids`、`workflow_only`。分组 `null` 不限制，`[]` 全部不可见。
`include_skills` 只控制 prompt 注入。不可见与不存在返回同一错误。管理 API 与
`skill_manage` 仍走原路径；`get_rules` 本轮不改。

| 资源 | CRUD | 分组 |
|---|---|---|
| Skill | `skill_manage` | `skill_group_manage` |
| Rule | `rule_manage` | `rule_group_manage` |

Skill actions：`create`、`edit`、`patch`、`delete`、`write_file`、`remove_file`。
Rule actions：`create`、`edit`、`patch`、`delete`。优先用 `patch` 做唯一的精确替换；找不到
或匹配多处时先重新读取，不要盲目改用整文件覆盖。

创建和删除是结构变化，先确认目标与影响。Plugin 资源标记为只读时停止，定位它的 owner
和源仓库。

## 配置一致性

`config/skills_config.json` 与 `config/rules_config.json` 只应引用真实存在的资源 ID。
Skills 配置使用 `skill_configs` 保存启用、优先级、自动注入和范围覆盖，使用 `skills` 保存分组；
同一运行设置只允许一个事实源。旧配置在加载时会迁移，不再向两处重复写入。

删除资源后清理两处配置和 Prompt 中的显式引用。目录不存在但配置仍存在是幽灵配置，
不会恢复内容，还会误导 UI 与 Prompt。

新增 Skill 默认开启自动注入，资源广场下载的 Skill 仍默认禁用，首次启用后才会进入上下文。
自动注入有固定 token 成本；不需要每轮加载的 Skill 应在 Skills 管理页关闭，并依赖 description
发现后按需用 `get_skills` 加载。

## 安全与质量检查

1. frontmatter 可解析，name 与目录一致，description 不超过系统限制。
2. 不包含 Secret、私钥、凭据、用户数据或危险的隐式执行指令。
3. 引用的工具名、API、路径与当前代码一致。
4. 示例命令限定目标，不使用宽泛破坏性操作。
5. Skill 支撑文件只放在 `scripts/`、`references/`、`assets/`。
6. 运行 Skill validator，并让运行时 loader 实际加载。
7. 对版本化 Core Skills，验证 provisioning 后 API 列表与白名单完全一致。

## 验收清单

- `get_skills` 或 `get_rules` 能读取新内容。
- 启用状态、自动注入、Workflow 范围和分组符合预期。
- Plugin 资源没有被运行时副本遮蔽或产生同 ID 冲突。
- 配置中没有不存在的 ID，Prompt 中没有旧 Skill 引用。
- 版本化 Core Skill 已同步到全新临时 `data/skills/builtin` 并通过 loader。
- 删除操作后 API、配置、目录和调用方引用均已清理。
