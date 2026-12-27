# Plugin Package 规范

本文定义 DeterminFlow Plugin Package v1。Extension 仍是运行时扩展契约，Plugin
Package 是它的 Git 分发、安装、版本锁定和管理层。

## 边界

- Plugin 从本地或互联网 Git 仓库安装。任意来源都可以把签名静态 HTTPS 分发
  作为加速通道，但持久身份仍是 canonical Git URL。
- 每次安装、更新和回退都解析为精确 commit，并记录内容 SHA256。
- 安装、更新、回退、启用、停用、卸载和配置修改都只改变目标状态，重启主进程后生效。
- Plugin 与 Core 共享 Python 环境和操作系统权限，不提供进程或权限隔离。
- 官方来源按完整 canonical URL 精确匹配并视为可信。
- 非官方来源必须由用户显式确认风险；Plugin 代码、依赖和子进程均可能取得与
  DeterminFlow 相同的权限。
- Git URL 不得携带 userinfo 凭据、query token 或 fragment；私有仓库应使用
  SSH agent、Git credential helper 或宿主机已有的安全凭据机制。
- 卸载只移除目标启用状态，不删除 Plugin 配置、数据和当前进程仍在使用的 checkout。

## 仓库布局

单 Plugin 仓库可以把 `extension.toml` 放在仓库根目录。一个仓库包含多个 Plugin
时，使用 subdirectory 指向 Plugin 根目录：

```text
plugin-repository.toml
plugins/
  example-plugin/
    extension.toml
    requirements.txt
    settings.schema.json
    backend/
    resources/
    ui/
```

`plugin-repository.toml` 是可选的目录索引：

```toml
schema_version = "1"
name = "Example Plugins"

[[plugins]]
id = "example-plugin"
subdirectory = "plugins/example-plugin"
```

安装时仍以 Plugin 根目录中的 `extension.toml` 为最终契约。
Core 通过 `config/plugin-sources.json` 中的仓库地址按需读取该索引，并在插件
页面提供快捷安装入口；索引只负责发现，安装仍会重新预检清单并锁定精确 commit。
`official_sources` 是内置官方来源。`community_sources` 是内置社区目录，信任等级仍是
第三方，安装必须确认同机同权限风险。`custom_sources` 是用户自行添加的第三方仓库。
官方来源可以配置 `mirrors` 镜像地址数组。Core 会并行探测主地址与镜像：主地址可达时
只允许返回同一 commit 的镜像参与传输，并按 `mirrors` 配置顺序优先使用镜像，避免镜像
尚未同步时安装旧版本；首选镜像不可用时再回退其他镜像或主地址。Plugin 锁仍记录主地址，
镜像只作为传输通道。
任意来源还可以配置独立的签名静态 HTTPS 分发 v1。分发端点只负责传输，不改变
canonical Git 身份、精确 commit 锁、`restart_required` 或回退语义。清单使用独立
Ed25519 公钥验签；下载 ZIP 后校验包 SHA256，解压后再校验内容 SHA256。解压会拒绝
路径穿越、符号链接、加密条目和异常体积。所有端点不可用、签名失败或包校验失败时，
使用该来源已配置的 Git 主地址与镜像回退。配置分发端点不会把第三方来源变成官方来源；
第三方 Plugin 安装仍必须显式确认风险。
未提供索引的仓库仍可通过 Plugin ID、Git URL、ref 和 subdirectory 手工安装。
官方来源在主进程启动时完成 canonicalization（规范化）并冻结；运行中修改来源文件
不会改变信任判断或 Catalog 响应。Catalog 使用 TTL cache（有效期缓存）和
single-flight（单次并发刷新），避免一次页面刷新触发多个 Git clone。

## 签名 HTTPS 分发 v1

签名分发是一组可缓存的静态 HTTPS 对象，可以托管在对象存储、CDN（内容分发网络）、
静态网站或 Nginx 等普通 HTTPS 服务上。来源配置示例：

```json
{
  "id": "determinflow-official",
  "name": "DeterminFlow 官方插件",
  "url": "https://github.com/alikon-art/DeterminFlow-Plugins.git",
  "ref": "main",
  "mirrors": [
    "https://gitee.com/alikon/DeterminFlow-Plugins.git"
  ],
  "registry": {
    "endpoints": [
      "https://plugins.example.invalid/v1",
      "https://plugins-backup.example.invalid/v1"
    ],
    "public_key": "<base64-ed25519-public-key>"
  }
}
```

`url` 仍是锁里的持久身份，必须能规范化为 Git 地址。`registry.public_key` 是独立的
32 字节 Ed25519 公钥，不复用 Git 托管凭据。`registry.endpoints` 按顺序尝试，每个端点
必须是无凭据、query 和 fragment 的 HTTPS 根地址。旧版单个 `registry.url` 配置仍兼容。
每个分发根路径提供：

```text
manifest.json
manifest.json.sig
```

`manifest.json.sig` 是对 `manifest.json` 原始字节的 Ed25519 签名，可以是 64 字节
原始值或 Base64/Hex 文本。清单最小字段：

```json
{
  "schema_version": 1,
  "source": "https://github.com/alikon-art/DeterminFlow-Plugins.git",
  "ref": "main",
  "resolved_commit": "0123456789abcdef0123456789abcdef01234567",
  "plugins": [
    {
      "id": "example-plugin",
      "name": "Example Plugin",
      "version": "1.0.0",
      "description": "Example package.",
      "subdirectory": "plugins/example-plugin",
      "ref": "main",
      "commit": "0123456789abcdef0123456789abcdef01234567",
      "content_sha256": "<64-hex>",
      "package": {
        "path": "packages/example-plugin/0123456789abcdef0123456789abcdef01234567.zip",
        "sha256": "<64-hex>"
      }
    }
  ]
}
```

`source` 规范化后必须与配置的 Git 身份一致。ZIP 只包含 Plugin 根目录内容，
`extension.toml` 位于压缩包根；`subdirectory` 写入锁，供 Git 回退时定位同一包。
`package.path` 必须是安全相对路径，同一份签名清单因而可以原样复制到多个端点。
旧版绝对或相对 `package.url` 清单仍兼容。安装和更新在签名分发命中后仍锁定清单中的精确 commit 与解压后
内容 SHA256；请求的 ref 为 `HEAD`、清单 ref 或该 Plugin 的 ref 时使用当前快照，
请求完整 commit 时只有清单提供同一 commit 的包才会走签名分发。

Core 提供 `registry_release` 构建/发布工具。构建只读取 Git 中的精确 commit，拒绝
符号链接、非普通文件、Python bytecode 和超限包；ZIP 时间戳与权限固定，因此相同
commit 会得到相同包摘要。签名私钥只从环境变量读取，不写入仓库或命令参数：

```bash
PLUGIN_REGISTRY_SIGNING_KEY='<base64-32-byte-seed>' \
python -m src.plugin_system.registry_release build \
  --repository /path/to/DeterminFlow-Plugins \
  --source-url https://github.com/alikon-art/DeterminFlow-Plugins.git \
  --ref main \
  --output /tmp/determinflow-plugin-registry
```

构建结果不绑定托管商或域名。作者可以把输出目录原样同步到任何静态 HTTPS 服务；必须
保持字节不变，并确保 `manifest.json.sig` 与 `manifest.json` 来自同一次构建。私钥只放在
作者自己的 CI（持续集成）secret 中，用户侧只配置公钥。公钥变更应视为显式信任变更。

对 S3-compatible（兼容 S3）对象存储，内置发布适配器会先上传并公开校验
`packages/` 和 `snapshots/<commit>/` 不可变对象，再更新 `manifest.json.sig`，最后更新
`manifest.json`。R2、MinIO 和其他兼容服务都使用同一命令；不可变 Key 已存在但内容不同会失败关闭：

```bash
python -m src.plugin_system.registry_release publish-s3 \
  --registry-dir /tmp/determinflow-plugin-registry \
  --prefix plugins/v1 \
  --bucket "$PLUGIN_DISTRIBUTION_BUCKET" \
  --endpoint-url "$PLUGIN_DISTRIBUTION_S3_ENDPOINT" \
  --public-base-url https://cdn.example.com
```

非 S3 服务不需要专用 SDK（软件开发工具包）：使用服务商自带同步工具上传同一目录即可。

## extension.toml

```toml
[extension]
id = "example-plugin"
name = "Example Plugin"
version = "1.0.0"
api_version = "1"
description = "Example package."
backend = "example_plugin.extension:create_extension"
dependencies = []
capabilities = ["api.routes", "resources.workflows"]

[resource_namespace]
prefix = "example"

[resources]
agents = "resources/agents.json"
prompts = "resources/prompts.json"
skills = "resources/skills.json"
skill_bundles = "resources/skill-bundles"
rules = "resources/rules.json"
rule_bundles = "resources/rule-bundles"
workflows = "resources/workflows"
script_libraries = "resources/script-library"

[installation]
requirements = "requirements.txt"

[settings]
schema = "settings.schema.json"

[lifecycle]
migrate_command = [
  "${PYTHON}",
  "-m",
  "example_plugin.migrations",
  "migrate",
  "--revision",
  "${PLUGIN_REVISION}",
]
verify_command = [
  "${PYTHON}",
  "-m",
  "example_plugin.migrations",
  "verify",
  "--revision",
  "${PLUGIN_REVISION}",
]
timeout_seconds = 300

[page]
label = "Example 配置"
static_dir = "ui"
entrypoint = "index.html"
```

### `[extension]`

| 字段 | 必填 | 说明 |
|---|---:|---|
| `id` | 是 | 全局唯一，使用小写 kebab-case |
| `name` | 是 | 显示名称 |
| `version` | 是 | Plugin 自报版本；安装版本仍以锁定 commit 为准 |
| `api_version` | 是 | Core Extension API 版本，当前为 `1` |
| `backend` | 否 | `python.module:attribute`，attribute 返回 Extension 实例 |
| `dependencies` | 否 | 其他 Plugin ID |
| `capabilities` | 否 | 用于展示和审计的能力声明，不是权限系统 |

Python package 名必须全局唯一。禁止使用 `backend`、`plugin` 等通用顶层 package
名，也不得依赖 Plugin checkout 在 DeterminFlow 仓库中的相对位置。

### `[resource_namespace]`

`prefix` 由 Plugin 开发者声明，使用小写 kebab-case。普通用户不需要理解或填写它；
Core 在资源列表中保留有效 ID，让用户能弱感知资源来自哪个 Plugin。安装页面只在
高级选项中允许覆盖 Prefix，用于解决多个 Plugin 的命名冲突。

Core 把 `(plugin_id, resource kind, local_id)` 作为真实身份，在冷启动时生成显式
local-to-effective mapping（本地 ID 到有效 ID 映射）和只读运行快照。Plugin 源码
继续使用本地 ID，结构化的内部引用由 Core 重写；不会通过拆字符串反推 owner，也
不会改写 Prompt 正文、脚本正文、Workflow node ID、配置键、数据库表或公开 API
路径。Backend 通过以下接口解析本 Plugin 或依赖 Plugin 的资源：

```python
own_prompt = runtime.resolve_resource("prompt", "writer")
build_workflow = runtime.resolve_resource(
    "workflow",
    "build",
    plugin_id="shared-writing-resources",
)
```

跨 Plugin owner 必须先列入调用方 Manifest 的 `dependencies`，未声明依赖会失败
关闭。Plugin 不应自行拼接 Prefix，也不应通过裁剪 Prefix 反推 owner。

最终 Prefix 和来源写入 `plugins.lock.json`。使用开发者默认值时，更新或回退会采用
目标版本 Manifest 的 Prefix；安装时手动覆盖后，该覆盖值在更新和回退时保持不变。
若要修改覆盖值，应卸载后重新安装并迁移外部持久引用。

修改 local ID 或首次把历史全局 ID 迁入命名空间会产生新的资源身份，不做静默
alias（别名）。旧 Workflow 目录、Task 和 Run 历史会保留并标记为 inactive
（非活动），可继续读取审计，但不会以新 ID 恢复执行；发布这类升级前应先完成或
停止在途 Task，并在 release note 中列出 ID mapping。

### `[resources]`

沿用 Extension API v1，支持：

- `agents`
- `prompts`
- `skills`
- `skill_bundles`
- `rules`
- `rule_bundles`
- `preset_phrases`
- `workflows`
- `script_libraries`

值可以是相对 Plugin 根目录的单一路径或路径数组。路径和符号链接解析后都不得逃出
Plugin 根目录；预检会拒绝资源树中的符号链接。`skills`、`rules` 是结构化配置
JSON，`skill_bundles`、`rule_bundles` 分别是带 `SKILL.md`、`RULE.md` 的完整目录
资源。Plugin Bundle 在运行时只读，编辑、删除或覆盖请求会被拒绝。

Plugin Script Library 必须在脱离 Core 源码和 Plugin Backend Python 包后仍可运行。
业务 helper 放在对应 `{group}/{script}` 目录内并随该脚本一起交付；第三方包通过
`[installation].requirements` 声明。脚本和 helper 都不得导入 `src`、Manifest backend
package、组级 helper 或兄弟脚本目录。预检只做 AST 静态检查，不 import 或
执行脚本；Plugin 自身测试仍须从隔离的安装布局实际启动每个入口，覆盖动态导入和路径假设。

Workflow Node 类型不属于 Plugin 扩展面。Plugin 可以捆绑 Workflow 模板并使用
Core 已提供的 Node，但不能注册新的 Node 类型。

### `[installation]`

`requirements` 可声明一个 Plugin 根目录内的 pip requirements 文件。依赖安装到
DeterminFlow 当前 Python 环境，不创建独立虚拟环境；版本冲突会影响 Core 和其他
Plugin。依赖变更后必须重启。

### `[settings]`

`schema` 指向本地 JSON Schema。v1 只支持：

- `object` 和嵌套对象
- `string`
- `number`
- `integer`
- `boolean`
- `enum`
- `array<string>`
- `required`、`default`、`description`
- `minimum`、`maximum`
- `format: password | uri | multiline`

不支持远程 `$ref`、`oneOf`、条件 Schema 和自定义 React 组件。Core 是最终校验方。
配置写入 `data/plugins/config/<plugin-id>.json`，卸载时保留。该文件只保存用户
显式提交的字段，不展开 Schema 默认值；每次冷启动会生成独立 applied snapshot，
Backend 和脚本在当前进程存活期间始终读取该快照。
Core 另存不含配置值的历史敏感字段路径；字段在新版 Schema 中移除、改名或取消
`password` 标记后，旧值仍不会通过管理状态接口回显。

Backend Extension 可通过 `runtime.get_service("plugin_config")` 读取本次启动时
已应用的配置。Plugin 自带的 Script Library 脚本会收到符合环境变量命名规则的
顶层配置；生命周期命令通过 `${CONFIG_FILE}` 读取同一配置文件。运行中保存的新配置不会
热应用。对顶层大写配置项，优先级为“已显式保存的 Plugin 配置 > 同名进程环境变量
> Schema 默认值”；这样环境变量不会被未保存的 UI 默认值覆盖。

### `[lifecycle]`

可选的 forward-only（只向前）生命周期用于数据库等外部状态升级。`migrate_command`
先执行，成功后再执行 `verify_command`；任一失败或超时都会让 Plugin 进入
`degraded` 并阻断依赖它的 Plugin。命令使用 argv，不经过 Shell，Host 不提供
自动 down migration（向下迁移）。

支持 `working_directory`、`timeout_seconds` 和以下占位符：

| 占位符 | 值 |
|---|---|
| `${PYTHON}` | Core 当前 Python executable |
| `${PLUGIN_DIR}` | 当前锁定 Plugin 根目录 |
| `${CONFIG_FILE}` | Plugin 配置 JSON |
| `${DATA_DIR}` | Plugin 持久数据目录 |
| `${BASE_DIR}` | DeterminFlow Core 根目录 |
| `${PLUGIN_REVISION}` | 当前应用的精确 revision |

生命周期命令会收到当前 applied Plugin settings 对应的显式
环境变量，不会继承宿主的任意环境或把 stdout/stderr 写入错误响应。命令必须幂等，
因为每次主进程冷启动都会执行。

### `[page]`

可选页面只承担轻量可视化配置。`static_dir` 和 `entrypoint` 必须位于 Plugin 根目录
内，构建产物必须使用相对资源 URL。Core 在 Plugin 管理详情中通过 iframe 加载，
不把页面加入顶层导航，也不把 iframe 作为安全隔离。

顶部状态入口的页面动作把同一页面放进设置窗口大小（960×660）的弹窗里，页面铺满弹窗、
自带标题与栏目，右上角约 60px 留给 Core 的关闭按钮。Core 以 `?theme=dark` 或
`?theme=light` 传入当前主题；页面在框架里按 Esc 也会关闭弹窗。

### `[right_pane]`

让 `[page]` 的页面在会话右栏多一个页签，排在「改动」「文件」「终端」之后，每个 Plugin 最多一个。
声明本节时必须同时有 `[page]`；Plugin 没在运行时不显示页签。

```toml
[right_pane]
label = "浏览器"
icon = "globe"
```

| 字段 | 必填 | 说明 |
|---|---:|---|
| `label` | 是 | 页签名称，最多 20 个字符 |
| `icon` | 否 | `globe`、`monitor`、`image`、`table`；其他值或不填时使用默认图标 |

页面占满页签区域。Core 以 `?theme=` 传入当前主题，以 `&session=` 传入当前会话 ID。新对话还没有
会话，地址不带 `session`；发出第一条消息后，页面带着新会话 ID 重新加载。切换主题或会话也会重新加载，
切到其他页签、关闭页签或收起右栏会卸载页面，需要保留的状态应放在 Plugin 后端。

旧版 Core 会忽略本节，Plugin 仍可安装，只是没有页签。

## 安装锁与状态

Core 把 checkout 存入 `data/plugins/checkouts/<plugin-id>/<revision>`，把锁写入
`data/plugins/plugins.lock.json`。锁至少记录：

- source URL、requested ref、subdirectory、trust
- resolved commit、内容 SHA256、Plugin version
- 当前目标 revision、历史 revision、pending action
- 当前生效的 `resource_prefix` 及其来源；开发者默认随目标版本变化，安装覆盖值固定

安装内容不得包含已提交的 `__pycache__`、`.pyc` 或 `.pyo`。运行时生成的
`__pycache__` 不计入内容摘要，其余 checkout 内容发生变化时，下一次冷启动会拒绝
加载。

管理请求只获取并完整预检包，不执行 pip，也不 import Backend 或执行脚本。预检覆盖
Manifest、JSON、Workflow、Skill/Rule Bundle、Script Library、资源 ID、路径逃逸和
符号链接。共享依赖只在主进程冷启动应用目标 revision
时安装；失败时 non-strict 模式仅降级该 Plugin，并阻断依赖它的 Plugin。

Script Library 在 Task 创建时冻结 owner、Plugin revision、entrypoint 和相关文件
摘要，执行前重新核验；缺失、重复或漂移时 fail-closed（失败即拒绝执行）。

运行中的 applied state（已应用状态）在主进程启动时固定；磁盘上的 desired state
（目标状态）可由管理 API 修改。两者任一不同即返回 `restart_required=true`。
更新或卸载不得覆盖、删除当前进程仍在使用的 checkout。

## 管理规则

安装、更新、回退、启用、停用、卸载和配置可在桌面版插件页完成，从源码运行时也可通过本地接口完成，见根目录 [README](../README.md#从源码运行时安装插件)。所有写操作都不得在当前进程中加载、卸载或
替换 Plugin，重启后才生效。写操作默认只接受本机回环连接。

旧版 `AI_COMPANY_*` 环境变量仍作为兼容别名读取；新旧名称同时存在时，
`DETERMINFLOW_*` 优先。
