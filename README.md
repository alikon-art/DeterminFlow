<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="web/public/brand/determinflow-lockup-dark.svg">
    <img src="web/public/brand/determinflow-lockup.svg" alt="DeterminFlow" width="720">
  </picture>
</h1>

<p><strong>让不确定的模型，运行在确定的流程里。</strong></p>

<p>免费给个人使用的 agent 框架：把复杂 AI 流程快速开发、验证、恢复，并反复稳定运行。</p>

<p>
  <a href="https://github.com/alikon-art/DeterminFlow/releases"><img src="https://img.shields.io/github/v/release/alikon-art/DeterminFlow?display_name=tag&sort=semver" alt="Release"></a>
  <a href="https://github.com/alikon-art/DeterminFlow/actions/workflows/ci.yml"><img src="https://github.com/alikon-art/DeterminFlow/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/alikon-art/DeterminFlow/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Sustainable_Use_1.0-blue" alt="许可证：Sustainable Use License 1.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
</p>

<p>
  <a href="#why-determinflow"><u>为什么是 DeterminFlow</u></a> ·
  <a href="#production-proof"><u>案例</u></a> ·
  <a href="#features"><u>主要能力</u></a> ·
  <a href="#quick-start"><u>快速开始</u></a> ·
  <a href="#plugins"><u>插件</u></a> ·
  <a href="#upgrade-from-v1"><u>从 v1 升级</u></a> ·
  <a href="#community"><u>社区与合作</u></a>
</p>

<p><a href="README.en.md">English</a> · <strong>简体中文</strong></p>

</div>

<p align="center">
  <a href="https://bishuxiezuo.cn/">
    <img src="docs/assets/screenshots/bishu-writing-workflow.png" alt="运行在 DeterminFlow 上的笔枢写作正文生产 Workflow" width="100%">
  </a>
</p>

<p align="center"><sub>真实正文生产流程：导演、上下文、专业写手、整合、校验、渲染与落库。</sub></p>

DeterminFlow 社区版是免费给个人使用的 agent 框架。它把 LLM、脚本、外部 API 调用、数据库操作
和人工审批组织成有版本、可校验、可重试、可恢复、可审计的工作流，在你自己的电脑上运行。

每个 Agent 只负责一个边界清楚的节点：读取这一步需要的上下文，使用被授权的工具，
交付可校验的结果。DeterminFlow 负责控制流、数据流、重试与恢复，让整条流程稳定跑完。

> DeterminFlow 已经在 [笔枢写作](https://bishuxiezuo.cn/) 的真实 AI 小说生产链路中
> 完成生产验证。

> [!IMPORTANT]
> 个人使用和公司内部自用免费。社区版不提供 API 集成能力，也不提供、不支持服务器部署形态。
> 把 DeterminFlow 当作产品的运行引擎（做进对外的产品或服务），需要自己二次开发并取得商业授权，
> 或者购买商业授权。详见 [LICENSING.md](LICENSING.md)。

<a id="why-determinflow"></a>

## 为什么不直接用 Codex、Claude 这类单智能体框架？

Codex、Claude 等单智能体框架很适合探索未知问题。但流程已经明确时，让一个 Agent
反复阅读全部上下文、自己记住每一步，还要负责调用所有工具，通常更慢、更贵，也更难维护。

| 要解决的问题 | Codex、Claude 等单智能体框架 | DeterminFlow |
|---|---|---|
| 改流程 | 修改 Prompt、Skill 和自然语言约束 | 调整版本化节点、变量、分支和子流程 |
| 上下文隔离 | 长链执行通常持续携带越来越长的历史 | 每个 Agent Node 只看自己的局部上下文 |
| 结构化输出 | 依赖模型持续遵守自然语言约定 | 结构化输出、脚本校验、自动修复和定向重试 |
| 失败处理 | 人工判断从哪里重来 | 从失败节点继续，已经完成的部分不用重跑 |
| 控制权限 | 单个 Agent 通常拿到整条流程所需的工具 | 每个节点只拿自己需要的工具 |
| 成本审计 | 消耗通常汇总在整次任务中 | 每个节点、尝试和模型调用单独记账 |
| 重复使用 | 每次重新描述任务，或自己写定时脚本 | 保存成 Workflow，手动运行、用 Automation 定时运行，或打包成 Plugin |

带来的变化很直接：

- **开发更快：** 把可靠节点组合起来，验证通过就能反复运行。
- **维护更轻松：** 流程、参数和输出都有固定结构，不靠一大段 Prompt 维持秩序。
- **运行更稳定：** 模型只处理需要判断的部分，控制流和数据流交给 Runtime。
- **失败不重来：** 任意节点都能审计、重试和恢复，长流程不必从头再跑。
- **Token 更省：** 每个模型只读取自己需要的上下文，不重复背完整历史。
- **权限更小：** 工具可以按节点收窄，更强的 LLM 工作区沙箱也在 Roadmap 中。

<a id="production-proof"></a>

## 案例：在 AI 小说正文生产环节中节省 70%–89% Token

[笔枢写作](https://bishuxiezuo.cn/) 使用 DeterminFlow 串起导演、世界状态、角色维护、多个
专业写手、整合、校验、渲染和落库，形成一条可以断点恢复的正文生产流程。

一次真实完成的生产任务包含 **11 个独立模型会话**，在 DeterminFlow 中运行一次共消耗
**176,584 Token**。如果把同一套流程交给一个长链 Agent，让它反复携带上下文、工具
结果和返工记录，估算 Token 消耗最高可达到 DeterminFlow 的 9.1 倍：

| 单智能体场景 | 估算总 Token | 相对 DeterminFlow | DeterminFlow 节省 | Terra API 等价成本 | Sol API 等价成本 |
|---|---:|---:|---:|---:|---:|
| 极度优化、几乎没有额外工具循环 | 约 59.5 万 | 3.4× | 约 70% | $0.90 | $2.26 |
| 正常工具调用与上下文增长 | 约 97.0 万 | 5.5× | 约 82% | $1.47 | $3.68 |
| 出现校验修复、重试或长上下文 | 约 161.0 万 | 9.1× | 约 89% | $2.43 | $6.08 |

> 以上基于真实 Workflow Token 账本，以及长链 Agent 重复携带上下文、工具结果和返工
> 的典型开销估算；成本按估算时的 API 输入 Token 单价换算。

在这条真正的生产流程中，使用节点级上下文隔离预计可以减少约 **70%–89%** 的 Token 消耗。

<a id="features"></a>

## DeterminFlow 的主要能力

### Workflow 编排

- 可视化 Workflow Editor，支持变量、条件、并行、循环、人工审批和子流程
- Agent、Script、Approval、Subprocess 四类 Core Node
- 每个节点独立配置输入、输出、模型和失败处理
- 通用 Core Node 抽象，需要新节点类型时可以自己修改源码

### 可靠执行

- Task 启动时冻结 Workflow 定义和输入
- 自动重试、人工重试、跳过，以及从失败节点恢复
- 跨进程重启保存执行检查点
- 并行、循环和子流程拥有独立的尝试历史

### LLM 运行边界

- 每个 Agent Node 都有独立会话和 Token 账本
- 工具白名单、黑名单、Workspace 和最大轮次可以按节点配置
- JSON 输出检测、解析、修复和模型重试
- 下游节点可以拒绝结果，让上游定向返工

### 观察与复用

- 按 Workflow、Task、Node、尝试和模型调用查看状态与用量
- 桌面界面、Cron Automation、实时事件和健康检查
- MCP、Agent/Prompt 模板、Skill 和 Rule 都可以成为 Workflow 的可复用资产
- Core 可以独立运行，不依赖任何业务 Plugin

### 资源广场与统一账号

- 浏览、搜索、安装和投稿社区 Skill，首期只分发 Skill
- 从 Skills 页面查看更新并定位资源详情，安装和更新校验版本、来源与内容摘要
- 使用统一账号登录资源广场和公益模型，支持浏览器授权与返回桌面客户端

### 围绕 Workflow 的统一工作区

对话、Workflow、Cron、Skills、Rules 和 Plugins 都在同一个桌面界面中。

![DeterminFlow 桌面版的对话页](docs/assets/screenshots/console-home.png)

## 它怎么工作

```mermaid
flowchart LR
    I["Manual / Schedule / Agent Input"] --> W["Versioned Workflow"]
    W --> A["Agent Node<br/>local context + minimum tools"]
    A --> V["Output validation"]
    V -->|"invalid"| A
    V -->|"valid"| S["Script / API / Database"]
    S --> C["Checkpoint + audit trail"]
    C --> O["Files / Data / Plugin Output"]
```

1. Task 启动时冻结 Workflow、参数和节点输入。
2. Agent Node 在独立会话中运行，只装配自己需要的工具。
3. 输出不合格时修复、重试、跳过，或者请求人工处理。
4. Script Node 负责文件转换、API 调用和数据库落库等确定性工作。
5. 每次尝试、错误、Token、产物和检查点都会保存，进程重启后仍可继续。

<a id="plugins"></a>

## 扩展：用 Plugin 打包完整流程

DeterminFlow 解决流程怎么执行，Plugin 则把它和运行所需的能力一起打包。常见场景
包括：

| 使用场景 | 可以随 Plugin 一起交付 |
|---|---|
| 把成熟流程分享给别人安装 | Workflow、Agent、Prompt、Skill、Rule 和预设短语 |
| 接入新的模型供应商、会话运行时或配置页面 | 插件路由、配置、健康检查和轻量页面 |
| 流程需要保存自己的数据 | Script Library、数据库迁移、落库与恢复逻辑 |

### 官方插件与公开案例

官方插件统一发布在
[`DeterminFlow-Plugins`](https://github.com/alikon-art/DeterminFlow-Plugins)。其中
[`bishu-novel`](https://github.com/alikon-art/DeterminFlow-Plugins/tree/main/plugins/bishu-novel)
是从笔枢写作真实生产链路整理出的、源码公开的 AI 小说 Workflow 案例。当前公开版包含：

| 生产 Workflow | 编排节点 | Agent / Prompt 组合 | 可复用脚本模块 |
|---:|---:|---:|---:|
| 7 | 84 | 33 | 15 |

它覆盖世界观、角色、故事规划、卷纲与近纲、正文生产、章节后验和润色。公开插件是纯本地文件
工作流，小说资料与检查点保存在用户工作区，不需要数据库、独立 API 服务或迁移。

同仓库还提供可选的
[`public-api`](https://github.com/alikon-art/DeterminFlow-Plugins/tree/main/plugins/public-api)
公益模型 Plugin。Windows 和 macOS 桌面版可在首次引导或 Plugin 页面安装；未安装或未启用时，
Core 不加载公益模型服务逻辑。

### CLI 供应商

官方插件
[`cli-agents`](https://github.com/alikon-art/DeterminFlow-Plugins/tree/main/plugins/cli-agents)
让 DeterminFlow 用你本机已安装的 Claude Code、Codex、Antigravity、Cursor、Grok 运行会话：

- 各家 CLI 需要你自己安装和登录，桌面安装包不带各家 CLI 程序。
- 在 CLI 供应商的配置里可以填 CLI 程序的完整路径（`cli_path`）。没有填时，DeterminFlow 先在 `PATH` 里找，
  再找 `~/.local/bin`、`/opt/homebrew/bin` 和 `/usr/local/bin`。
- 从 macOS 的图形界面启动应用时，`PATH` 通常不含终端里设置的目录。CLI 装在别处（例如由 Node 版本管理工具安装）时，请填完整路径。
- 登录要用检测供应商时给出的命令完成。DeterminFlow 给每个 CLI 供应商使用单独的账号目录，平时在终端里的登录不会沿用；
  macOS 上的 Cursor 例外，它的登录存在系统钥匙串里，会沿用。
- Windows 上的 Claude Code 只支持官方安装器安装的 `claude.exe`，不支持 npm 安装的版本。
- DeterminFlow 只调用官方 CLI 本体，不读取登录凭据。
- 是否符合各家的使用条款，由使用者自己负责。
- 从源码运行时，先[安装插件](#从源码运行时安装插件)，再在 `.env` 中设置 `CLI_AGENT_SESSIONS_ENABLED=true` 并重启。

### 社区插件

社区投稿发布在独立仓库
[`DeterminFlow-Community-Plugins`](https://github.com/alikon-art/DeterminFlow-Community-Plugins)，
与官方插件仓库分开。Core 内置该社区源，可在插件页浏览并安装。进入目录只表示结构与既定检查通过，不是官方安全背书或持续维护承诺。社区插件与 DeterminFlow 主进程以相同权限运行，没有沙箱；安装前需要确认风险。也可以自行添加 Git 仓库。

> [!NOTE]
> Plugin 使用现有 Core Node 组合 Workflow。需要新节点类型时，可以自己修改 Core 源码，扩展
> 通用 Node 抽象。

> **安全提示：** Plugin 目前作为本机可信代码运行，没有沙箱隔离，请只安装可信来源。
> 更强的节点级 LLM 与工作区沙箱仍在 Roadmap 中。

<a id="quick-start"></a>

## 快速开始

### 桌面安装包

从 [GitHub Releases](https://github.com/alikon-art/DeterminFlow/releases/latest) 下载，或使用
[官网加速下载](https://determinflow.com/download)。桌面版自带运行环境和界面，无需安装 Python、Node.js 或 Git。

| 平台 | Core | Full |
|---|---|---|
| Windows x64 | `DeterminFlow_<版本号>_x64-setup.exe` | `DeterminFlow_<版本号>_x64-full-setup.exe` |
| macOS Apple Silicon（M 系列芯片） | `DeterminFlow_<版本号>_aarch64.dmg` | `DeterminFlow_<版本号>_aarch64-full.dmg` |

v2 只提供以上两种平台的安装包。Core 不捆绑插件；Full 预装 `bishu-novel`、`public-api` 和 `cli-agents`。
首次启动按引导配置自有模型 API，或选择公益模型体验。

v2 的界面只随这两种官方安装包提供，源码不公开，使用条款见 [INTERFACE-TERMS.md](INTERFACE-TERMS.md)。
官方安装包由非公开的流程构建，用本仓库的源码不能构建出来。从 v2 起，桌面外壳的源码也不在本仓库里；
v1.x 的外壳源码仍在 Git 历史中。

macOS 包采用 ad-hoc 签名，尚未经过 Apple 公证。将应用拖入“应用程序”后，若系统阻止打开，
在“系统设置 → 隐私与安全性”中选择“仍要打开”，再确认。macOS 当前通过下载安装包手动更新。

从 v1 升级前请先看[从 v1 升级](#upgrade-from-v1)。v2 各版本之间升级时，安装包不改动数据目录，
用户数据、模型配置和已安装插件都在里面。
**已有插件不会被 Full 快照覆盖**；请到插件页检查更新，更新后重启应用。官方插件支持签名 HTTPS 加速下载，
Git 是回退途径。

### 从源码运行

从源码运行只启动本机接口，**没有界面**，适合想阅读、修改 Core 或开发 Plugin 的人。日常使用请装桌面版。

DeterminFlow 要求 Python 3.11 及以上，并且 Python 自带的 SQLite 满足下面任一条件，否则拒绝打开数据库：

- 3.51.3 及以上；
- 3.50 系列中的 3.50.7 及以上；
- 3.44 系列中的 3.44.6 及以上。

很多系统自带的 Python 不满足这个条件。建议用 [uv](https://docs.astral.sh/uv/) 安装
Python 3.11.16，它自带的 SQLite 是 3.53.1。旧版 uv 安装的 3.11.15 自带 3.50.4，不能用。

先用 `uv --version` 看版本，本仓库的流水线用的是 uv 0.14.0。旧版 uv 的下载列表里没有 3.11.16，
安装时会报 `No download found`，需要先升级 uv：用官方脚本安装的运行 `uv self update`，其他方式安装的用原来的包管理器升级。

#### macOS / Linux

```bash
git clone https://github.com/alikon-art/DeterminFlow.git
cd DeterminFlow
uv python install 3.11.16
uv venv --managed-python --python 3.11.16
uv pip install -r requirements.lock
.venv/bin/python -c "import sqlite3; print(sqlite3.sqlite_version)"
cp .env.example .env
cp config/models_config.example.json config/models_config.json
.venv/bin/python run.py
```

#### Windows PowerShell

```powershell
git clone https://github.com/alikon-art/DeterminFlow.git
Set-Location DeterminFlow
uv python install 3.11.16
uv venv --managed-python --python 3.11.16
uv pip install -r requirements.lock
.\.venv\Scripts\python.exe -c "import sqlite3; print(sqlite3.sqlite_version)"
Copy-Item .env.example .env
Copy-Item config\models_config.example.json config\models_config.json
.\.venv\Scripts\python.exe run.py
```

示例配置里没有模型供应商。启动前在 `.env` 中填写 `DEEPSEEK_API_KEY`，再把 `config/models_config.json` 里的
`"providers": {}` 换成下面的内容，模型配置通过 `${DEEPSEEK_API_KEY}` 读取密钥。没有配置供应商时服务也能启动，但不能发送消息。

```json
"providers": {
  "deepseek": {
    "name": "DeepSeek",
    "provider_type": "deepseek",
    "base_url": "https://api.deepseek.com",
    "api_key": "${DEEPSEEK_API_KEY}",
    "models": ["deepseek-v4-flash"]
  }
}
```

服务默认只监听本机的 `127.0.0.1:8020`。后端接口只供随安装包提供的界面和本机插件使用，
不作为对外集成的稳定契约；不提供集成文档，也不保证版本之间兼容。

新配置统一使用 `DETERMINFLOW_*` 前缀；已有的 `AI_COMPANY_*` 环境变量和
`ai_company.extensions` Entry Point 继续作为兼容别名使用，新旧配置同时存在时以新名称为准。
v2 只支持单进程执行器，会话检查点默认打开，数据只保存在本机的 SQLite 中。

#### 从源码运行时安装插件

没有界面时，用本机接口安装和启用插件。下面以 `cli-agents` 为例，服务要先启动：

```bash
curl -X POST http://127.0.0.1:8020/api/plugins/install \
  -H 'Content-Type: application/json' \
  -d '{"plugin_id": "cli-agents", "source": "https://github.com/alikon-art/DeterminFlow-Plugins.git", "subdirectory": "plugins/cli-agents"}'
curl -X PUT http://127.0.0.1:8020/api/plugins/cli-agents/enabled \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true}'
```

- 插件装好后默认停用，要用第二个请求启用。
- 两步都做完后重启服务才生效。插件的 Python 依赖在重启时安装，需要联网。
- 安装第三方插件时，请求里还要加 `"acknowledge_risk": true`，表示你已了解风险。

<a id="upgrade-from-v1"></a>

## 从 v1 升级

> [!WARNING]
> 从 v1 升级到 v2 可能破坏原有工作区。建议先备份，再完整卸载 v1，然后重新安装 v2。
> 我们不提供 v1 数据的兼容处理。

v1.x 不再维护：不再发布新版本，也不再修复其中的问题，包括安全问题。需要修复请升级到 v2。
v1.1.1 及以前的版本仍按 AGPL-3.0-only 提供，已发布的安装包、标签和签名保持不变。

v2 使用新的数据目录，不读取 v1 的数据，会从空白状态开始。桌面版 v1 的数据在：

- Windows：`%LOCALAPPDATA%\io.determinflow.desktop`
- macOS：`~/Library/Application Support/io.determinflow.desktop`

从源码运行时，请把 v2 克隆到新目录，不要沿用 v1 的 `data/`、`config/` 和 `.env`。v1 的 `.env` 默认写着
多进程执行器，与 v2 默认打开的检查点冲突，启动时会被拒绝。

v2 相对 v1 的变化：

| 项目 | v2 |
|---|---|
| 许可证 | 改为 Sustainable Use License 1.0；v1.1.1 及以前的版本仍按 AGPL-3.0-only |
| 界面 | 源码不再公开，只随 Windows x64 和 Apple 芯片 Mac 的桌面安装包提供 |
| 启动方式 | 不再提供 Docker 启动方式，不提供、不支持服务器部署形态 |
| 监听地址 | 默认只监听本机 |
| 执行器 | 只支持单进程，v1 的多执行器不再提供 |
| 会话检查点 | 默认打开，一轮中途中断后可以从断点继续 |
| 数据库 | 只用 SQLite，版本要求见[从源码运行](#从源码运行) |
| CLI 供应商 | 新增，见上文 [CLI 供应商](#cli-供应商) |
| 去掉的功能 | 插件中间件、插件后台进程、记忆、持久工作区、任务级模型配置、产品助手会话 |
| 插件 | 路由、工具、模型供应商、页面、会话运行时仍然可用；用到上一行功能的插件不能在 v2 上使用 |

## 文档

- [文档索引](docs/README.md)
- [资源广场与 Skill 安装、更新](docs/resource-marketplace.md)
- [统一账户资料](docs/core-account-profile.md)
- [社区版更新](docs/community-updates.md)
- [架构说明](docs/architecture.md)
- [Plugin Package 规范](docs/plugin-packages.md)
- [Extension 开发指南](docs/extension-development.md)

## 开发与验证

```bash
uv pip install -r requirements-dev.lock
.venv/bin/python -m pytest -q -n 3 --dist=loadfile
```

这与本仓库流水线的分组方式相同：三个进程，同一个文件的用例在同一个进程里运行。
测试要在 Git 仓库里运行，请用 `git clone` 取得源码；从 GitHub 下载的 ZIP 不含 `.git`，部分用例会失败。

<a id="community"></a>

## 社区与合作

目前暂不接受外部代码贡献，只收问题反馈，见 [CONTRIBUTING.md](CONTRIBUTING.md)。

| 如果你想…… | 可以从这里开始 |
|---|---|
| 报告问题或提出建议 | [GitHub Issues](https://github.com/alikon-art/DeterminFlow/issues) |
| 交流使用经验，讨论 Workflow 和 Plugin 开发 | QQ 群或微信群（下方扫码） |
| 取得商业授权（把 DeterminFlow 做进对外的产品或服务） | [alikon.art@qq.com](mailto:alikon.art@qq.com?subject=DeterminFlow%20cooperation) |
| 定制 Workflow 或 Plugin | 微信 `Reactive404` · [邮箱](mailto:alikon.art@qq.com?subject=DeterminFlow%20cooperation) |

### 加入群聊

<table>
  <tr>
    <th align="center">QQ 群</th>
    <th align="center">微信群</th>
  </tr>
  <tr>
    <td align="center" valign="top"><a href="http://qm.qq.com/cgi-bin/qm/qr?_wv=1027&amp;k=kRVWN5s7xlG8nc_f5fjdrpmd6mucbZoj&amp;authKey=1Xv1LWqUNiW5YgKYPvO8v%2F52s7JxRANMJ17wKrJCQSROw3%2BKf0%2B3BEIxstgEkg%2FM&amp;noverify=0&amp;group_code=945515407"><img src="https://images.determinflow.com/community/qq-group.jpg" alt="笔枢写作与 DeterminFlow QQ 交流群：945515407" width="260"></a></td>
    <td align="center" valign="top"><img src="https://images.determinflow.com/community/wechat-group.jpg" alt="笔枢 DeterminFlow 微信交流群" width="260"></td>
  </tr>
  <tr>
    <td align="center"><a href="http://qm.qq.com/cgi-bin/qm/qr?_wv=1027&amp;k=kRVWN5s7xlG8nc_f5fjdrpmd6mucbZoj&amp;authKey=1Xv1LWqUNiW5YgKYPvO8v%2F52s7JxRANMJ17wKrJCQSROw3%2BKf0%2B3BEIxstgEkg%2FM&amp;noverify=0&amp;group_code=945515407">群号：<code>945515407</code></a></td>
    <td align="center">二维码失效时会在固定地址更新</td>
  </tr>
</table>

### 社区贡献者

感谢通过代码、审查、设计与建议帮助改进 DeterminFlow 的社区成员。

<table>
  <tr>
    <td align="center" width="180">
      <a href="https://github.com/Deitykiki1208">
        <img src="https://github.com/Deitykiki1208.png?size=128" width="64" height="64" alt="@Deitykiki1208"><br>
        <code>@Deitykiki1208</code>
      </a>
    </td>
    <td>浅色主题设计与实现参考（<a href="https://github.com/alikon-art/DeterminFlow/pull/8">PR #8</a>）</td>
  </tr>
  <tr>
    <td align="center" width="180">
      <a href="https://github.com/ZLaoliu">
        <img src="https://github.com/ZLaoliu.png?size=128" width="64" height="64" alt="@ZLaoliu"><br>
        <code>@ZLaoliu</code>
      </a>
    </td>
    <td>会话恢复、上下文压缩与 Agent 输出重试的问题定位和实现建议（<a href="https://github.com/alikon-art/DeterminFlow/pull/9">PR #9</a>、<a href="https://github.com/alikon-art/DeterminFlow/pull/10">#10</a>、<a href="https://github.com/alikon-art/DeterminFlow/pull/12">#12</a>）</td>
  </tr>
</table>

## Roadmap

- 完成内部兼容标识的 DeterminFlow 命名迁移
- 为每个 Agent Node 提供更强的 Workspace 与 LLM 执行沙箱
- 增加更多可复现的生产级 Workflow 案例

## License

DeterminFlow 源码公开。从 v2.0.0 起使用 [Sustainable Use License 1.0](LICENSE)：个人使用和公司内部自用免费；
做进对外的产品或服务需要商业授权，请联系
[alikon.art@qq.com](mailto:alikon.art@qq.com?subject=DeterminFlow%20cooperation)。
v1.1.1 及以前的版本仍按 AGPL-3.0-only 提供，不再维护，见[从 v1 升级](#upgrade-from-v1)。

哪些用法免费、哪些需要授权，见 [LICENSING.md](LICENSING.md)。第三方组件见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

<p align="center">
  由 alikon-art 创建并维护。<br>
  来自 <a href="https://bishuxiezuo.cn/">笔枢写作</a> 真实 AI 小说生产流程的实践。
</p>
